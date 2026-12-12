//! Agent turn engine: prompt-stable sessions, streaming completions, guarded tool
//! execution, `/steer` injection, context compression, and learning-loop nudges.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use chrono::Utc;
use hermes_core::{
    AgentEvent, ApprovalChoice, ApprovalMode, HermesConfig, HermesError, HermesHome, HermesResult,
    Message, Role, SessionId, SessionMetadata, TokenUsage, ToolCall, truncate_head_tail,
};
use hermes_providers::types::{
    ChatRequest, ChatResponse, LlmProvider, StreamChunk, ToolDefinition,
};
use hermes_security::{ApprovalDecision, ApprovalEngine, PathPolicy, Redactor};
use hermes_skills::{
    LearningCurator, LearningNudgeConfig, SkillManager, build_user_message_injection,
    parse_slash_skill,
};
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, TerminalBackend};
use hermes_tools::registry::ToolRegistry;
use hermes_tools::trait_def::{ToolContext, ToolResult};
use tokio::sync::{broadcast, mpsc, watch};

use crate::compressor::ContextCompressor;
use crate::interceptor::{ApprovalHandler, ApprovalRequest, ToolInterceptor};
use crate::prompt;
use crate::trajectory::TrajectoryWriter;

/// Default broadcast capacity for live [`AgentEvent`] subscribers.
const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Default maximum delegation nesting depth exposed to tool contexts.
const DEFAULT_MAX_DELEGATION_DEPTH: usize = 3;

/// Static dependencies and environment for one [`AIAgent`].
#[derive(Debug, Clone)]
pub struct AgentConfig {
    /// Typed profile configuration loaded from `config.yaml`.
    pub config: HermesConfig,
    /// Provider model context window in tokens.
    pub context_window: usize,
    /// Canonical workspace root used for all tool execution.
    pub workspace_root: PathBuf,
    /// Profile-scoped Hermes home directory.
    pub home: HermesHome,
}

/// Result of a completed user turn.
#[derive(Debug, Clone)]
pub struct TurnOutcome {
    /// Session that produced the turn.
    pub session_id: SessionId,
    /// Final assistant response text.
    pub final_response: String,
    /// Number of model calls, including an optional grace turn.
    pub iterations: usize,
    /// Token usage accrued during this turn only.
    pub usage: TokenUsage,
    /// Whether context compression ran during the turn.
    pub compressed: bool,
}

/// Orchestrates prompt-stable agent turns over a provider, tools, and state store.
pub struct AIAgent {
    /// Static configuration and environment.
    config: AgentConfig,
    /// Language-model backend.
    provider: Arc<dyn LlmProvider>,
    /// Tool catalog exposed to the model.
    tools: Arc<ToolRegistry>,
    /// Persistent session, transcript, and usage storage.
    store: Arc<StateStore>,
    /// Skill registry used for slash invocations and catalog injection.
    skills: Arc<SkillManager>,
    /// Profile-scoped secret store used for redaction.
    secrets: Arc<hermes_core::SecretScope>,
    /// Human approval callback used when the policy requires a decision.
    approval_handler: Arc<dyn ApprovalHandler>,
    /// Foreground command backend handed to tools.
    terminal: Arc<dyn TerminalBackend>,
    /// Background process registry handed to tools.
    bg_processes: Arc<BackgroundProcessRegistry>,
    /// Mutable approval policy retaining session-wide approvals.
    approval: Mutex<ApprovalEngine>,
    /// Tool names approved for the remainder of the session.
    session_approved_tools: Mutex<Vec<String>>,
    /// Learning-loop cadence tracker.
    curator: Mutex<LearningCurator>,
    /// Ordered tool interceptors run before and after tool execution.
    interceptors: Vec<Arc<dyn ToolInterceptor>>,
    /// Live event broadcaster for CLI, TUI, and gateway subscribers.
    events: broadcast::Sender<AgentEvent>,
    /// Pending `/steer` instructions for the active turn.
    steer_queue: Mutex<Vec<String>>,
    /// Optional redacted trajectory writer.
    trajectory: Option<TrajectoryWriter>,
}

impl AIAgent {
    /// Build a new agent from already-constructed shared dependencies.
    ///
    /// The approval engine is compiled from `config.config.approval`, the
    /// learning curator cadence from `config.config.memory`, and a trajectory
    /// writer is created when `save_trajectories` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: AgentConfig,
        provider: Arc<dyn LlmProvider>,
        tools: Arc<ToolRegistry>,
        store: Arc<StateStore>,
        skills: Arc<SkillManager>,
        secrets: Arc<hermes_core::SecretScope>,
        approval_handler: Arc<dyn ApprovalHandler>,
        terminal: Arc<dyn TerminalBackend>,
        bg_processes: Arc<BackgroundProcessRegistry>,
        interceptors: Vec<Arc<dyn ToolInterceptor>>,
    ) -> HermesResult<Self> {
        config.config.validate()?;
        if config.context_window == 0 {
            return Err(HermesError::Config(
                "context_window must be greater than zero".to_owned(),
            ));
        }

        let approval = ApprovalEngine::new(config.config.approval.clone())?;
        let nudge_turns = if config.config.memory.enabled {
            config.config.memory.nudge_every_turns.max(1)
        } else {
            usize::MAX
        };
        let curator = LearningCurator::new(LearningNudgeConfig {
            min_tool_calls: 6,
            min_turns_between_nudges: nudge_turns,
        });
        let trajectory = config
            .config
            .save_trajectories
            .then(|| TrajectoryWriter::new(config.home.trajectories_dir()));
        let (events, _receiver) = broadcast::channel(EVENT_CHANNEL_CAPACITY);

        Ok(Self {
            config,
            provider,
            tools,
            store,
            skills,
            secrets,
            approval_handler,
            terminal,
            bg_processes,
            approval: Mutex::new(approval),
            session_approved_tools: Mutex::new(Vec::new()),
            curator: Mutex::new(curator),
            interceptors,
            events,
            steer_queue: Mutex::new(Vec::new()),
            trajectory,
        })
    }

    /// Borrow the active typed [`HermesConfig`].
    pub fn config(&self) -> &HermesConfig {
        &self.config.config
    }

    /// Borrow the full agent environment configuration.
    pub fn agent_config(&self) -> &AgentConfig {
        &self.config
    }

    /// Replace (or disable) the trajectory writer.
    pub fn set_trajectory_writer(&mut self, writer: Option<TrajectoryWriter>) {
        self.trajectory = writer;
    }

    /// Create a new root session and persist its byte-stable system prompt at
    /// message index `0`.
    pub fn new_session(&self, title: &str, platform: &str) -> HermesResult<SessionMetadata> {
        self.create_session_with_parent(title, platform, None)
    }

    /// Queue a `/steer` instruction to be delivered as a standalone user message
    /// immediately after all tool results of the current iteration.
    pub fn queue_steer(&self, instruction: impl Into<String>) {
        let instruction = instruction.into();
        if instruction.trim().is_empty() {
            return;
        }
        match self.steer_queue.lock() {
            Ok(mut queue) => queue.push(instruction),
            Err(poisoned) => poisoned.into_inner().push(instruction),
        }
    }

    /// Subscribe to live [`AgentEvent`] updates for this agent.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Run one complete user turn for `session_id`.
    ///
    /// The message at transcript index `0` is never rebuilt or mutated: it is the
    /// exact system prompt persisted by [`AIAgent::new_session`]. Slash-skill
    /// injection, `/steer` redirection, learning nudges, and compression all
    /// operate on later messages only.
    pub async fn run_turn(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<TurnOutcome> {
        let limit = self.config.config.max_iterations;
        self.run_turn_with_limit(session_id, user_input, cancel, limit)
            .await
    }

    /// Create a child session linked to `parent_session_id`.
    pub(crate) fn create_child_session(
        &self,
        title: &str,
        platform: &str,
        parent_session_id: &SessionId,
    ) -> HermesResult<SessionMetadata> {
        self.create_session_with_parent(title, platform, Some(parent_session_id.clone()))
    }

    /// Borrow the shared state store.
    pub(crate) fn store_handle(&self) -> &Arc<StateStore> {
        &self.store
    }

    /// Emit a live agent event, ignoring the absence of subscribers.
    pub(crate) fn emit_event(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    /// Load session messages, ensuring index 0 holds the byte-stable system prompt.
    fn load_or_init_messages(&self, session_id: &SessionId) -> HermesResult<Vec<Message>> {
        let mut messages = self.store.load_messages(session_id)?;
        if messages.is_empty() {
            let system = Message::system(self.render_system_prompt()?);
            self.store.append_message(session_id, &system)?;
            messages.push(system);
        } else if messages[0].role != Role::System {
            let system = Message::system(self.render_system_prompt()?);
            let mut repaired = Vec::with_capacity(messages.len() + 1);
            repaired.push(system);
            repaired.extend(messages.iter().cloned());
            self.store.replace_messages_compressed(
                session_id,
                &repaired,
                "inserted missing index-0 system prompt",
            )?;
            messages = repaired;
        }
        Ok(messages)
    }

    /// Run a turn with an explicit model-call limit, used by delegation.
    pub(crate) async fn run_turn_with_limit(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
        max_iterations: usize,
    ) -> HermesResult<TurnOutcome> {
        Self::ensure_not_cancelled(&cancel)?;
        let max_iterations = max_iterations.max(1);
        let session = self
            .store
            .get_session(session_id)?
            .ok_or_else(|| HermesError::NotFound(format!("session {session_id}")))?;
        let mut messages = self.load_or_init_messages(session_id)?;

        let turn_number = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .count()
            .saturating_add(1);

        let rendered_user = self.render_user_input(user_input)?;
        self.append_user_message(session_id, &mut messages, rendered_user)?;
        self.emit_event(AgentEvent::TurnStarted {
            session_id: session_id.clone(),
            turn: turn_number,
        });

        let mut usage = TokenUsage::default();
        let mut iterations = 0_usize;
        let mut compressed = false;
        let mut completed = false;
        let mut final_response = String::new();
        let mut total_tool_calls = 0_usize;
        let mut had_error_recovery = false;
        let mut nudge_evaluated = false;

        while iterations < max_iterations {
            Self::ensure_not_cancelled(&cancel)?;
            iterations = iterations.saturating_add(1);
            self.maybe_compress(session_id, &mut messages, &mut compressed)?;

            let response = self
                .complete(messages.clone(), self.tool_definitions())
                .await?;
            usage.add_assign(response.usage);
            let assistant = Self::assistant_message(&response.message);
            let calls = assistant.tool_calls.clone();
            self.store.append_message(session_id, &assistant)?;
            messages.push(assistant.clone());

            if calls.is_empty() {
                let steer = self.drain_steers();
                if !steer.is_empty() {
                    self.append_user_message(session_id, &mut messages, steer.join("\n\n"))?;
                    continue;
                }
                final_response = assistant.content;
                completed = true;
                break;
            }

            total_tool_calls = total_tool_calls.saturating_add(calls.len());
            for call in &calls {
                Self::ensure_not_cancelled(&cancel)?;
                let (tool_message, ok) = self.execute_tool_call(session_id, call).await;
                if !ok {
                    had_error_recovery = true;
                }
                self.store.append_message(session_id, &tool_message)?;
                messages.push(tool_message);
            }

            let mut injections = self.drain_steers();
            if let Some(nudge) = self.maybe_learning_nudge(
                total_tool_calls,
                had_error_recovery,
                &mut nudge_evaluated,
            ) {
                injections.push(nudge);
            }
            if !injections.is_empty() {
                self.append_user_message(session_id, &mut messages, injections.join("\n\n"))?;
            }
        }

        if !completed {
            Self::ensure_not_cancelled(&cancel)?;
            self.maybe_compress(session_id, &mut messages, &mut compressed)?;
            let response = self.complete(messages.clone(), Vec::new()).await?;
            iterations = iterations.saturating_add(1);
            usage.add_assign(response.usage);

            let content = response.message.content.trim();
            final_response = if content.is_empty() {
                "Reached the maximum number of iterations; no final response was produced."
                    .to_owned()
            } else {
                response.message.content.clone()
            };
            let assistant = Message::assistant(
                final_response.clone(),
                response.message.reasoning.clone(),
                Vec::new(),
            );
            self.store.append_message(session_id, &assistant)?;
            messages.push(assistant);
            self.emit_event(AgentEvent::Status {
                level: "warn".to_owned(),
                message: format!(
                    "maximum iterations ({max_iterations}) reached; completed one tools-disabled grace turn"
                ),
            });
        }

        let message_count = self.store.load_messages(session_id)?.len();
        let mut cumulative = session.usage;
        cumulative.add_assign(usage);
        self.store
            .update_session_usage(session_id, cumulative, message_count)?;

        if let Some(writer) = &self.trajectory {
            writer.write_turn(
                session_id,
                turn_number,
                &messages,
                usage,
                &final_response,
                compressed,
                self.secrets.as_ref(),
            )?;
        }

        self.emit_event(AgentEvent::TurnCompleted {
            session_id: session_id.clone(),
            final_response: final_response.clone(),
            usage,
        });

        Ok(TurnOutcome {
            session_id: session_id.clone(),
            final_response,
            iterations,
            usage,
            compressed,
        })
    }

    /// Build and persist a session, optionally linked to a parent.
    fn create_session_with_parent(
        &self,
        title: &str,
        platform: &str,
        parent_session_id: Option<SessionId>,
    ) -> HermesResult<SessionMetadata> {
        let now = Utc::now();
        let system = Message::system(self.render_system_prompt()?);
        let metadata = SessionMetadata {
            id: SessionId::generate(),
            title: title.to_owned(),
            platform: platform.to_owned(),
            provider: self.provider.name().to_owned(),
            model: self.config.config.model.clone(),
            cwd: self.config.workspace_root.display().to_string(),
            parent_session_id,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        self.store.create_session(&metadata)?;
        if let Err(error) = self.store.append_message(&metadata.id, &system) {
            let _ = self.store.delete_session(&metadata.id);
            return Err(error);
        }
        self.store
            .get_session(&metadata.id)?
            .ok_or_else(|| HermesError::NotFound(format!("session {}", metadata.id)))
    }

    /// Render the canonical system prompt for a new session.
    fn render_system_prompt(&self) -> HermesResult<String> {
        prompt::build_system_prompt(
            &self.config.config,
            &self.config.home,
            &self.config.workspace_root,
            self.skills.as_ref(),
            self.store.as_ref(),
        )
    }

    /// Render slash-skill invocation into the user channel, never the system prompt.
    fn render_user_input(&self, user_input: &str) -> HermesResult<String> {
        let Some((name, task)) = parse_slash_skill(user_input) else {
            return Ok(user_input.to_owned());
        };
        let Some((record, body)) = self.skills.get(name)? else {
            self.emit_event(AgentEvent::Status {
                level: "warn".to_owned(),
                message: format!("skill '{name}' was not found; forwarding raw user input"),
            });
            return Ok(user_input.to_owned());
        };
        Ok(build_user_message_injection(&record, &body, task).rendered_user_message)
    }

    /// Append a user message, merging with a trailing user message to preserve
    /// strict role alternation after learning nudges or interrupted turns.
    fn append_user_message(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<Message>,
        content: String,
    ) -> HermesResult<()> {
        if content.trim().is_empty() {
            return Ok(());
        }
        if messages
            .last()
            .is_some_and(|message| message.role == Role::User)
        {
            if let Some(last) = messages.last_mut() {
                if !last.content.is_empty() {
                    last.content.push_str("\n\n");
                }
                last.content.push_str(&content);
                self.store.replace_messages_compressed(
                    session_id,
                    messages,
                    "merged consecutive user message to preserve alternation",
                )?;
            }
            return Ok(());
        }
        let message = Message::user(content);
        self.store.append_message(session_id, &message)?;
        messages.push(message);
        Ok(())
    }

    /// Drain queued `/steer` instructions in FIFO order.
    fn drain_steers(&self) -> Vec<String> {
        match self.steer_queue.lock() {
            Ok(mut queue) => std::mem::take(&mut *queue),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }

    /// Return whether a non-terminal tool was approved for this session.
    fn tool_is_session_approved(&self, tool_name: &str) -> bool {
        match self.session_approved_tools.lock() {
            Ok(names) => names.iter().any(|name| name == tool_name),
            Err(poisoned) => poisoned.into_inner().iter().any(|name| name == tool_name),
        }
    }

    /// Remember a non-terminal tool approval for the remainder of the session.
    fn approve_tool_for_session(&self, tool_name: &str) {
        match self.session_approved_tools.lock() {
            Ok(mut names) => {
                if !names.iter().any(|name| name == tool_name) {
                    names.push(tool_name.to_owned());
                }
            }
            Err(poisoned) => {
                let mut names = poisoned.into_inner();
                if !names.iter().any(|name| name == tool_name) {
                    names.push(tool_name.to_owned());
                }
            }
        }
    }

    /// Ask the curator whether this turn warrants a learning nudge.
    fn maybe_learning_nudge(
        &self,
        tool_calls: usize,
        had_error_recovery: bool,
        evaluated: &mut bool,
    ) -> Option<String> {
        if *evaluated {
            return None;
        }
        *evaluated = true;
        let mut curator = match self.curator.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if curator.should_nudge(tool_calls, had_error_recovery) {
            let hint = curator.render_nudge_hint().to_owned();
            curator.record_nudge();
            Some(hint)
        } else {
            None
        }
    }

    /// Compress the transcript when configured thresholds are exceeded.
    fn maybe_compress(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<Message>,
        compressed: &mut bool,
    ) -> HermesResult<()> {
        let compressor = ContextCompressor::new(self.config.config.compression.clone());
        let outcome = compressor.compress(messages, self.config.context_window);
        if !outcome.compressed {
            return Ok(());
        }
        let before_messages = outcome.before_messages;
        let after_messages = outcome.after_messages;
        let note = outcome.note;
        self.store
            .replace_messages_compressed(session_id, &outcome.messages, &note)?;
        *messages = outcome.messages;
        *compressed = true;
        self.emit_event(AgentEvent::ContextCompressed {
            before_messages,
            after_messages,
        });
        Ok(())
    }

    /// Convert the registry catalog into deterministic provider definitions.
    fn tool_definitions(&self) -> Vec<ToolDefinition> {
        self.tools
            .definitions()
            .into_iter()
            .map(|(name, description, parameters)| ToolDefinition {
                name,
                description,
                parameters,
            })
            .collect()
    }

    /// Execute one streaming completion while translating chunks into events.
    async fn complete(
        &self,
        messages: Vec<Message>,
        tools: Vec<ToolDefinition>,
    ) -> HermesResult<ChatResponse> {
        let request = ChatRequest {
            model: self.config.config.model.clone(),
            messages,
            tools,
            max_tokens: None,
            temperature: None,
            stream: self.config.config.display.streaming,
        };
        let (sender, mut receiver) = mpsc::channel::<StreamChunk>(128);
        let events = self.events.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(chunk) = receiver.recv().await {
                match chunk {
                    StreamChunk::TextDelta(delta) => {
                        let _ = events.send(AgentEvent::TextDelta { delta });
                    }
                    StreamChunk::ReasoningDelta(delta) => {
                        let _ = events.send(AgentEvent::ReasoningDelta { delta });
                    }
                    StreamChunk::ToolCallDelta { .. }
                    | StreamChunk::Usage(_)
                    | StreamChunk::Done { .. } => {}
                }
            }
        });

        let result = self.provider.complete(&request, Some(sender)).await;
        if let Err(error) = forwarder.await {
            tracing::warn!(%error, "stream forwarding task failed");
        }
        result
    }

    /// Normalize provider output into an assistant transcript message.
    fn assistant_message(source: &Message) -> Message {
        let mut message = source.clone();
        message.role = Role::Assistant;
        message.tool_call_id = None;
        message.name = None;
        message
    }

    /// Evaluate approval, invoke interceptors, and execute one tool call.
    async fn execute_tool_call(&self, session_id: &SessionId, call: &ToolCall) -> (Message, bool) {
        let started = Instant::now();
        self.emit_event(AgentEvent::ToolStarted {
            call_id: call.id.clone(),
            name: call.name.clone(),
            summary: self.redacted_preview(&call.arguments.to_string(), 240),
        });

        let mut outcome: HermesResult<ToolResult> = Ok(ToolResult::ok(String::new()));
        let mut blocked_by_interceptor = false;
        for interceptor in &self.interceptors {
            if let Err(error) = interceptor.before_tool_call(call, session_id).await {
                outcome = Err(error);
                blocked_by_interceptor = true;
                break;
            }
        }
        if !blocked_by_interceptor {
            outcome = self.execute_with_approval(session_id, call).await;
        }

        let result = match outcome {
            Ok(result) => result,
            Err(error) => ToolResult::err(error.to_string()),
        };
        for interceptor in &self.interceptors {
            interceptor.after_tool_call(call, &result, session_id).await;
        }

        let ok = !result.is_error;
        let output = Redactor::redact_text(&result.output, Some(self.secrets.as_ref()));
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.emit_event(AgentEvent::ToolCompleted {
            call_id: call.id.clone(),
            name: call.name.clone(),
            ok,
            duration_ms,
            preview: truncate_head_tail(&output, 240),
        });
        let message = Message::tool_result(call.id.clone(), call.name.clone(), output);
        (message, ok)
    }

    /// Apply approval policy and then run the registry tool.
    async fn execute_with_approval(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
    ) -> HermesResult<ToolResult> {
        if call.name != "terminal" && self.tool_is_session_approved(&call.name) {
            return self.run_registered_tool(session_id, call).await;
        }

        let decision = match self.approval.lock() {
            Ok(engine) => engine.evaluate_tool(&call.name, &call.arguments),
            Err(poisoned) => poisoned
                .into_inner()
                .evaluate_tool(&call.name, &call.arguments),
        };

        match decision {
            ApprovalDecision::Allow => self.run_registered_tool(session_id, call).await,
            ApprovalDecision::Deny { reason, risk } => Ok(ToolResult::err(format!(
                "Tool '{}' denied at {risk:?} risk: {reason}",
                call.name
            ))),
            ApprovalDecision::RequireApproval { reason, risk } => {
                let request = ApprovalRequest::new(
                    session_id.clone(),
                    call.name.clone(),
                    call.arguments.clone(),
                    reason.clone(),
                    risk,
                );
                match self.approval_handler.request_approval(request).await {
                    Ok(ApprovalChoice::ApproveOnce) => {
                        self.run_registered_tool(session_id, call).await
                    }
                    Ok(ApprovalChoice::ApproveSession) => {
                        let pattern = approval_pattern_for_call(call);
                        let update = match self.approval.lock() {
                            Ok(mut engine) => engine.approve_pattern_for_session(pattern),
                            Err(poisoned) => {
                                poisoned.into_inner().approve_pattern_for_session(pattern)
                            }
                        };
                        if let Err(error) = update {
                            tracing::warn!(%error, "failed to persist session approval pattern");
                        }
                        self.approve_tool_for_session(&call.name);
                        self.run_registered_tool(session_id, call).await
                    }
                    Ok(ApprovalChoice::Deny) => Ok(ToolResult::err(format!(
                        "Tool '{}' denied by operator at {risk:?} risk: {reason}",
                        call.name
                    ))),
                    Err(error) => Ok(ToolResult::err(format!(
                        "Approval handler failed for tool '{}': {error}",
                        call.name
                    ))),
                }
            }
        }
    }

    /// Execute a tool with a fresh `Yolo` registry guard: the agent-level
    /// approval engine is the sole interactive gate, while configured deny
    /// patterns still fail closed inside the registry.
    async fn run_registered_tool(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
    ) -> HermesResult<ToolResult> {
        let mut approval_config = self.config.config.approval.clone();
        approval_config.mode = ApprovalMode::Yolo;
        let approval = ApprovalEngine::new(approval_config)?;
        let path_policy = PathPolicy::new(&self.config.workspace_root)?;
        let context = ToolContext {
            workspace_root: self.config.workspace_root.clone(),
            path_policy,
            approval,
            store: Arc::clone(&self.store),
            skills: Arc::clone(&self.skills),
            terminal: Arc::clone(&self.terminal),
            bg_processes: Arc::clone(&self.bg_processes),
            session_id: session_id.clone(),
            secrets: Arc::clone(&self.secrets),
            delegation_depth: 0,
            max_delegation_depth: DEFAULT_MAX_DELEGATION_DEPTH,
            subagent_runner: None,
        };
        self.tools
            .execute(&call.name, call.arguments.clone(), &context)
            .await
    }

    /// Redact and bound arbitrary text for event previews.
    fn redacted_preview(&self, text: &str, max_chars: usize) -> String {
        let redacted = Redactor::redact_text(text, Some(self.secrets.as_ref()));
        truncate_head_tail(&redacted, max_chars)
    }

    /// Return an error when the user has requested cancellation.
    fn ensure_not_cancelled(cancel: &watch::Receiver<bool>) -> HermesResult<()> {
        if *cancel.borrow() {
            Err(HermesError::Cancelled(
                "agent turn cancelled by user".to_owned(),
            ))
        } else {
            Ok(())
        }
    }
}

/// Build a session approval regex for a call.
fn approval_pattern_for_call(call: &ToolCall) -> String {
    if call.name == "terminal"
        && let Some(command) = call.arguments.get("command").and_then(|v| v.as_str())
    {
        return format!("^{}$", escape_regex_literal(command));
    }
    format!("^{}\\b", escape_regex_literal(&call.name))
}

/// Escape regex metacharacters without adding a direct `regex` dependency.
fn escape_regex_literal(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for character in input.chars() {
        if matches!(
            character,
            '\\' | '.' | '^' | '$' | '|' | '?' | '*' | '+' | '(' | ')' | '[' | ']' | '{' | '}'
        ) {
            escaped.push('\\');
        }
        escaped.push(character);
    }
    escaped
}
