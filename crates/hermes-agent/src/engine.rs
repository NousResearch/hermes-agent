//! Agent turn engine: prompt-stable sessions, streaming completions, guarded tool
//! execution, `/steer` injection, context compression, and learning-loop nudges.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use hermes_core::{
    AgentEvent, ApprovalChoice, ApprovalMode, HermesConfig, HermesError, HermesHome, HermesResult,
    Message, Role, SecretScope, SessionId, SessionMetadata, TerminalBackendKind, TokenUsage,
    ToolCall, truncate_head_tail,
};
use hermes_providers::MAX_PENDING_TOOL_CALLS;
use hermes_providers::diagnostics::{
    ProviderFailureClass, ProviderTurnTracker, TurnTrace, TurnTraceGuard, current_provider_turn,
    current_turn_trace, is_refusal_finish, scope_provider_turn, scope_turn_trace,
    scope_without_turn_trace,
};
use hermes_providers::router::ProviderRoute;
use hermes_providers::types::{
    ChatRequest, ChatResponse, LlmProvider, MockProvider, StreamChunk, ToolDefinition,
};
use hermes_security::{ApprovalDecision, ApprovalEngine, PathPolicy, Redactor, RiskLevel};
use hermes_skills::{
    LearningCurator, LearningNudgeConfig, SkillManager, build_user_message_injection,
    parse_slash_skill,
};
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
use hermes_tools::deferred::TOOL_CALL_NAME;
use hermes_tools::registry::ToolRegistry;
use hermes_tools::trait_def::{SubagentCallback, ToolContext, ToolResult};
use time::OffsetDateTime;
use tokio::sync::{broadcast, mpsc, watch};

use crate::checkpoints::{CheckpointInfo, CheckpointManager};
use crate::compressor::{
    COMPRESSION_TASK_ID, CompressionOutcome, ContextCompressor, prune_old_tool_results,
    tag_compression_task_note,
};
use crate::delegate::{DelegateRegistry, DelegationStop, DeliveryGate, SubagentSpec};
use crate::interceptor::{
    AllowAllApprovalHandler, ApprovalHandler, ApprovalRequest, ToolInterceptor,
};
use crate::observer::{ActiveTurnObservation, TurnExit, TurnObserver};
use crate::plan::{PlanMode, PlanModeInterceptor};
use crate::prompt;
use crate::trajectory::TrajectoryWriter;

/// Default broadcast capacity for live [`AgentEvent`] subscribers.
const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Maximum number of skills returned by [`AIAgent::skills_catalog`].
const MAX_SKILLS_CATALOG: usize = 500;

/// Maximum number of distinct sessions permitted to hold queued steering instructions.
pub const MAX_STEERING_SESSIONS: usize = 1_024;

/// Maximum number of queued steering instructions retained per session (and globally).
pub const MAX_STEERING_PER_SESSION: usize = 32;

/// Maximum byte length accepted for a single queued steering instruction (64 KiB).
pub const MAX_STEERING_BYTES: usize = 64 * 1024;

/// Maximum concurrent per-session event subscribers retained for one session.
pub const MAX_SESSION_SUBSCRIBERS_PER_SESSION: usize = 64;

/// Maximum total concurrent per-session event subscribers across all sessions.
pub const MAX_SESSION_SUBSCRIBERS_TOTAL: usize = 1_024;

/// Maximum number of distinct sessions retained in each in-memory approval cache.
pub const MAX_TRACKED_APPROVAL_SESSIONS: usize = 1_024;

/// Maximum number of blanket tool approvals retained for a single session.
pub const MAX_APPROVED_TOOLS_PER_SESSION: usize = 64;

/// Maximum tool-call entries accepted from a single provider assistant response.
pub const MAX_TOOL_CALLS_PER_RESPONSE: usize = MAX_PENDING_TOOL_CALLS;

/// Default maximum delegation nesting depth exposed to tool contexts.
const DEFAULT_MAX_DELEGATION_DEPTH: usize = 3;

/// Maximum older tool-result size retained verbatim during proactive pruning.
const MAX_PRUNABLE_TOOL_RESULT_BYTES: usize = 16 * 1024;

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
    /// Snapshot captured before the first approved mutating tool, when configured.
    pub checkpoint: Option<CheckpointInfo>,
}

/// Per-turn checkpoint state threaded through approval and tool execution.
struct TurnCheckpointState<'a> {
    turn: u64,
    attempted: &'a mut bool,
    checkpoint: &'a mut Option<CheckpointInfo>,
}

/// Tracks active turns and in-flight checkpoint rollbacks keyed by session ID.
#[derive(Default)]
struct SessionActivity {
    active_turns: HashMap<SessionId, usize>,
    completed_histories: HashMap<SessionId, Vec<Option<Vec<Message>>>>,
    rolling_back: HashSet<SessionId>,
}

struct SessionTurnGuard {
    activity: Arc<Mutex<SessionActivity>>,
    sessions: Vec<SessionId>,
    history_session: Option<SessionId>,
}

impl SessionTurnGuard {
    fn acquire(
        activity: &Arc<Mutex<SessionActivity>>,
        sessions: Vec<SessionId>,
    ) -> HermesResult<Self> {
        let mut state = match activity.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if sessions.iter().any(|id| state.rolling_back.contains(id)) {
            return Err(HermesError::Conflict(
                "cannot start turn while a checkpoint rollback is active for this session"
                    .to_owned(),
            ));
        }
        for id in &sessions {
            let count = state.active_turns.entry(id.clone()).or_insert(0);
            *count = count.saturating_add(1);
        }
        drop(state);
        Ok(Self {
            activity: Arc::clone(activity),
            sessions,
            history_session: None,
        })
    }

    fn record_completed_history(&mut self, session_id: &SessionId, history: Option<Vec<Message>>) {
        self.history_session = Some(session_id.clone());
        let mut state = match self.activity.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        state
            .completed_histories
            .entry(session_id.clone())
            .or_default()
            .push(history);
    }
}

impl Drop for SessionTurnGuard {
    fn drop(&mut self) {
        let mut state = match self.activity.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(session_id) = &self.history_session
            && let Some(histories) = state.completed_histories.get_mut(session_id)
        {
            let _ = histories.pop();
            if histories.is_empty() {
                state.completed_histories.remove(session_id);
            }
        }
        for id in &self.sessions {
            if let Some(count) = state.active_turns.get_mut(id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    state.active_turns.remove(id);
                }
            }
        }
    }
}

struct SessionRollbackGuard {
    activity: Arc<Mutex<SessionActivity>>,
    session_id: SessionId,
}

impl SessionRollbackGuard {
    fn acquire(
        activity: &Arc<Mutex<SessionActivity>>,
        session_id: &SessionId,
    ) -> HermesResult<Self> {
        Self::acquire_with_reason(
            activity,
            session_id,
            "cannot roll back checkpoint while a turn or delegated subagent is active for this session",
        )
    }

    fn acquire_with_reason(
        activity: &Arc<Mutex<SessionActivity>>,
        session_id: &SessionId,
        conflict_reason: &'static str,
    ) -> HermesResult<Self> {
        let mut state = match activity.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let active = state.active_turns.get(session_id).copied().unwrap_or(0);
        if active > 0 || state.rolling_back.contains(session_id) {
            return Err(HermesError::Conflict(conflict_reason.to_owned()));
        }
        state.rolling_back.insert(session_id.clone());
        drop(state);
        Ok(Self {
            activity: Arc::clone(activity),
            session_id: session_id.clone(),
        })
    }
}

impl Drop for SessionRollbackGuard {
    fn drop(&mut self) {
        let mut state = match self.activity.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        state.rolling_back.remove(&self.session_id);
    }
}

/// Bounded in-memory per-session map evicting the least-recently-used entry when full.
///
/// Eviction is fail-closed for approval caches: an evicted session simply
/// prompts again on its next approval-gated tool call.
struct BoundedSessionMap<V> {
    entries: HashMap<SessionId, V>,
    order: VecDeque<SessionId>,
    capacity: usize,
}

impl<V> BoundedSessionMap<V> {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity,
        }
    }

    fn touch(&mut self, session_id: &SessionId) {
        if self.order.back() == Some(session_id) {
            return;
        }
        if let Some(pos) = self.order.iter().position(|id| id == session_id) {
            self.order.remove(pos);
        }
        self.order.push_back(session_id.clone());
    }

    fn get_mut(&mut self, session_id: &SessionId) -> Option<&mut V> {
        if !self.entries.contains_key(session_id) {
            return None;
        }
        self.touch(session_id);
        self.entries.get_mut(session_id)
    }

    fn insert(&mut self, session_id: SessionId, value: V) {
        if self.capacity == 0 {
            return;
        }
        if let Some(existing) = self.entries.get_mut(&session_id) {
            *existing = value;
            self.touch(&session_id);
            return;
        }
        while self.entries.len() >= self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.order.push_back(session_id.clone());
        self.entries.insert(session_id, value);
    }

    fn remove(&mut self, session_id: &SessionId) {
        if self.entries.remove(session_id).is_some() {
            self.order.retain(|id| id != session_id);
        }
    }
}

/// Mutable state shared by every clone of an [`AIAgent`].
///
/// This type is public only to satisfy the public [`Deref`] implementation;
/// all state is private and must be accessed through [`AIAgent`] methods.
pub struct AgentInner {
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
    secrets: Arc<SecretScope>,
    /// Human approval callback used when the policy requires a decision.
    approval_handler: Arc<dyn ApprovalHandler>,
    /// Foreground command backend handed to tools.
    terminal: Arc<dyn TerminalBackend>,
    /// Background process registry handed to tools.
    bg_processes: Arc<BackgroundProcessRegistry>,
    /// Pre-compiled approval engine cloned for per-session overrides without recompiling regexes.
    base_approval: ApprovalEngine,
    /// Pre-compiled `Yolo` registry guard cloned per tool execution (retains deny patterns).
    yolo_approval: ApprovalEngine,
    /// Per-session approval engines retaining session-wide approvals (bounded, LRU-evicted).
    session_approvals: Mutex<BoundedSessionMap<ApprovalEngine>>,
    /// Tool names approved for the remainder of each session (bounded, LRU-evicted).
    session_approved_tools: Mutex<BoundedSessionMap<HashSet<String>>>,
    /// Learning-loop cadence tracker.
    curator: Mutex<LearningCurator>,
    /// Ordered tool interceptors run before and after tool execution.
    interceptors: Vec<Arc<dyn ToolInterceptor>>,
    /// Turn observers snapshotted at the start of each balanced lifecycle.
    turn_observers: RwLock<Vec<Arc<dyn TurnObserver>>>,
    /// Live event broadcaster for CLI, TUI, and gateway subscribers.
    events: broadcast::Sender<AgentEvent>,
    /// Per-session live event subscribers for multi-session transports.
    session_events: Mutex<HashMap<SessionId, Vec<mpsc::Sender<AgentEvent>>>>,
    /// Live delegated-child lineage and parent-delivery synchronization.
    delegations: Arc<DelegateRegistry>,
    /// Active turn counts and in-flight checkpoint rollbacks keyed by session ID.
    session_activity: Arc<Mutex<SessionActivity>>,
    /// Pending session-scoped `/steer` instructions for the active turn.
    steer_queue: Mutex<HashMap<SessionId, Vec<String>>>,
    /// Backward-compatible global fallback steering queue.
    global_steers: Mutex<Vec<String>>,
    /// Optional redacted trajectory writer.
    trajectory: Mutex<Option<TrajectoryWriter>>,
    /// Runtime-switchable provider model identifier.
    model: RwLock<String>,
}

struct TurnEntryGate {
    gate: Arc<DeliveryGate>,
    stop_epoch: u64,
}

/// Live-toggleable read-only plan-mode gate shared across cloned [`AIAgent`] handles.
#[derive(Clone)]
struct PlanModeGate {
    mode: Arc<PlanMode>,
    enabled: Arc<AtomicBool>,
    interceptor: Arc<PlanModeInterceptor>,
}

impl PlanModeGate {
    fn new(mode: Arc<PlanMode>) -> Self {
        let initially_enabled = mode.enabled;
        let mut enforced = (*mode).clone();
        enforced.enabled = true;
        Self {
            mode,
            enabled: Arc::new(AtomicBool::new(initially_enabled)),
            interceptor: Arc::new(PlanModeInterceptor::new(enforced)),
        }
    }
}

/// Orchestrates prompt-stable agent turns over a provider, tools, and state store.
///
/// Cloning an agent is cheap: all mutable runtime state lives behind an internal
/// [`Arc`], which also allows delegation callbacks to run child turns without
/// creating reference cycles or unbounded task recursion.
#[derive(Clone)]
pub struct AIAgent {
    /// Shared runtime state.
    inner: Arc<AgentInner>,
    /// Optional auxiliary provider and model used only for transcript summaries.
    compression_provider: Option<(Arc<dyn LlmProvider>, String)>,
    /// Optional shadow-git checkpoint manager for mutating turns.
    checkpoints: Option<Arc<CheckpointManager>>,
    /// Optional read-only plan-mode gate enforced ahead of custom interceptors.
    plan_mode: Option<PlanModeGate>,
}

impl Deref for AIAgent {
    type Target = AgentInner;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl AsRef<AIAgent> for AIAgent {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl AIAgent {
    /// Build a new agent from already-constructed shared dependencies.
    ///
    /// The approval engine is validated against `config.config.approval`, the
    /// learning curator cadence from `config.config.memory`, and a trajectory
    /// writer is created when `save_trajectories` is enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: AgentConfig,
        provider: Arc<dyn LlmProvider>,
        tools: Arc<ToolRegistry>,
        store: Arc<StateStore>,
        skills: Arc<SkillManager>,
        secrets: Arc<SecretScope>,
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

        // Validate and compile the configured approval patterns once; per-session
        // engines and per-call `Yolo` guards clone this handle without recompiling
        // regexes so one session cannot widen another's policy.
        let base_approval = ApprovalEngine::new(config.config.approval.clone())?;
        let yolo_approval = base_approval.with_mode(ApprovalMode::Yolo);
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
        let model = config.config.model.clone();
        let (events, _receiver) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        store.set_memory_policy(
            config.config.memory.enabled,
            config.config.memory.max_entries,
        );

        Ok(Self {
            inner: Arc::new(AgentInner {
                config,
                provider,
                tools,
                store,
                skills,
                secrets,
                approval_handler,
                terminal,
                bg_processes,
                base_approval,
                yolo_approval,
                session_approvals: Mutex::new(BoundedSessionMap::new(
                    MAX_TRACKED_APPROVAL_SESSIONS,
                )),
                session_approved_tools: Mutex::new(BoundedSessionMap::new(
                    MAX_TRACKED_APPROVAL_SESSIONS,
                )),
                curator: Mutex::new(curator),
                interceptors,
                turn_observers: RwLock::new(Vec::new()),
                events,
                session_events: Mutex::new(HashMap::new()),
                delegations: Arc::new(DelegateRegistry::default()),
                session_activity: Arc::new(Mutex::new(SessionActivity::default())),
                steer_queue: Mutex::new(HashMap::new()),
                global_steers: Mutex::new(Vec::new()),
                trajectory: Mutex::new(trajectory),
                model: RwLock::new(model),
            }),
            compression_provider: None,
            checkpoints: None,
            plan_mode: None,
        })
    }

    /// Build an agent with a deterministic scripted provider and no tools.
    ///
    /// Each response string becomes one final assistant turn consumed in order.
    /// This constructor is intended for gateway and transport integration tests
    /// that need a real [`AIAgent`] without constructing every dependency.
    pub fn new_scripted(
        config: AgentConfig,
        store: Arc<StateStore>,
        responses: Vec<String>,
    ) -> HermesResult<Self> {
        config.home.ensure_layout()?;
        let workspace_root = config.workspace_root.clone();
        let home = config.home.clone();
        let responses: Vec<ChatResponse> = responses
            .into_iter()
            .map(|text| ChatResponse {
                message: Message::assistant(text, None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: "mock-model".to_owned(),
            })
            .collect();
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(responses));
        let tools = Arc::new(ToolRegistry::new());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let secrets = Arc::new(SecretScope::in_memory());
        let approval_handler: Arc<dyn ApprovalHandler> = Arc::new(AllowAllApprovalHandler);
        let terminal: Arc<dyn TerminalBackend> = Arc::new(NullTerminal);
        let background = Arc::new(BackgroundProcessRegistry::new(&workspace_root));
        Self::new(
            config,
            provider,
            tools,
            store,
            skills,
            secrets,
            approval_handler,
            terminal,
            background,
            Vec::new(),
        )
    }

    /// Borrow the active typed [`HermesConfig`].
    pub fn config(&self) -> &HermesConfig {
        &self.config.config
    }

    /// Borrow the full agent environment configuration.
    pub fn agent_config(&self) -> &AgentConfig {
        &self.config
    }

    /// Use an auxiliary provider and model for LLM-assisted context summaries.
    ///
    /// A blank model disables the auxiliary provider. Provider failures fall back to
    /// deterministic compression, while cancellation is always propagated.
    #[must_use]
    pub fn with_compression_provider(
        mut self,
        provider: Arc<dyn LlmProvider>,
        model: impl Into<String>,
    ) -> Self {
        let model = model.into();
        let model = model.trim();
        self.compression_provider = if model.is_empty() {
            None
        } else {
            Some((provider, model.to_owned()))
        };
        self
    }

    /// Enable best-effort shadow-git snapshots before approved mutating tools.
    #[must_use]
    pub fn with_checkpoints(mut self, checkpoints: Arc<CheckpointManager>) -> Self {
        self.checkpoints = Some(checkpoints);
        self
    }

    /// Borrow the configured checkpoint manager, if snapshots are enabled.
    #[must_use]
    pub fn checkpoints(&self) -> Option<&Arc<CheckpointManager>> {
        self.checkpoints.as_ref()
    }

    /// Attach or replace the agent's read-only [`PlanMode`] gate.
    ///
    /// Calling this method repeatedly replaces the previous gate so duplicate
    /// [`PlanModeInterceptor`] instances are never installed. The gate runs
    /// before custom interceptors, shares its live toggle state across cloned
    /// [`AIAgent`] handles (including delegated subagents), and can be toggled
    /// at runtime via [`AIAgent::set_plan_mode_enabled`].
    #[must_use]
    pub fn with_plan_mode(mut self, mode: Arc<PlanMode>) -> Self {
        self.plan_mode = Some(PlanModeGate::new(mode));
        self
    }

    /// Borrow the initial [`PlanMode`] configuration attached to this agent.
    ///
    /// Because [`PlanMode::enabled`] is an immutable `bool`, this reflects the
    /// configuration passed to [`AIAgent::with_plan_mode`]; call
    /// [`AIAgent::plan_mode_enabled`] for the live runtime toggle state.
    #[must_use]
    pub fn plan_mode(&self) -> Option<&Arc<PlanMode>> {
        self.plan_mode.as_ref().map(|gate| &gate.mode)
    }

    /// Return whether read-only plan mode is currently enforced on tool calls.
    #[must_use]
    pub fn plan_mode_enabled(&self) -> bool {
        self.plan_mode
            .as_ref()
            .is_some_and(|gate| gate.enabled.load(Ordering::Acquire))
    }

    /// Toggle live enforcement of the attached [`PlanMode`] gate.
    ///
    /// Fails closed when no [`PlanMode`] was attached via
    /// [`AIAgent::with_plan_mode`].
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] if no [`PlanMode`] is attached.
    pub fn set_plan_mode_enabled(&self, enabled: bool) -> HermesResult<()> {
        let Some(gate) = self.plan_mode.as_ref() else {
            return Err(HermesError::Validation(
                "plan mode is not configured on this agent".to_owned(),
            ));
        };
        gate.enabled.store(enabled, Ordering::Release);
        Ok(())
    }

    /// Return the total number of installed tool interceptors, including an
    /// attached [`PlanMode`] gate when configured.
    #[must_use]
    pub fn interceptor_count(&self) -> usize {
        self.interceptors.len() + usize::from(self.plan_mode.is_some())
    }

    /// Return sorted `(toolset, sorted tool names)` entries for registered tools
    /// currently enabled by the agent's `ToolsetsConfig`.
    #[must_use]
    pub fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
        self.tools
            .filtered(&self.config.config.toolsets)
            .toolset_catalog()
    }

    /// Discover and return sorted `(name, description, category)` skill metadata
    /// without exposing filesystem paths or `SKILL.md` bodies.
    ///
    /// Fields are redacted against the agent's [`SecretScope`], sorted
    /// deterministically by `name` ascending, and capped at 500 entries.
    ///
    /// # Errors
    ///
    /// Returns any [`HermesError`] reported while scanning the skill roots.
    pub fn skills_catalog(&self) -> HermesResult<Vec<(String, String, Option<String>)>> {
        let mut records = self.skills.discover()?;
        records.sort_by(|left, right| left.name.cmp(&right.name));
        let secrets = Some(self.secrets.as_ref());
        Ok(records
            .into_iter()
            .take(MAX_SKILLS_CATALOG)
            .map(|record| {
                let name = Redactor::redact_text(&record.name, secrets);
                let description = Redactor::redact_text(&record.description, secrets);
                let category = record
                    .category
                    .as_deref()
                    .map(|value| Redactor::redact_text(value, secrets));
                (name, description, category)
            })
            .collect())
    }

    /// Compact `session_id`'s transcript on demand, bypassing automatic token
    /// thresholds while preserving index-0 system prompts and active-turn
    /// exclusivity.
    ///
    /// Reuses the optional auxiliary compression provider (with deterministic
    /// fallback) and the configured `keep_recent_turns`. When the transcript
    /// has no older turns to compact, returns `compressed == false` without
    /// rewriting storage or emitting [`AgentEvent::ContextCompressed`].
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Conflict`] while a turn, delegated subagent,
    /// rollback, or another compaction is active for `session_id`, or if the
    /// transcript changes before the compare-and-swap commit;
    /// [`HermesError::Cancelled`] when `cancel` is signalled;
    /// [`HermesError::NotFound`] when `session_id` does not exist; or storage
    /// and pruning errors.
    pub async fn compact_session(
        &self,
        session_id: &SessionId,
        mut cancel: watch::Receiver<bool>,
    ) -> HermesResult<CompressionOutcome> {
        let _guard = SessionRollbackGuard::acquire_with_reason(
            &self.session_activity,
            session_id,
            "cannot compact session while a turn, delegated subagent, rollback, or compaction is active for this session",
        )?;
        if *cancel.borrow() {
            return Err(HermesError::Cancelled(
                "compaction cancelled before start".to_owned(),
            ));
        }
        if self.store.get_session(session_id)?.is_none() {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        let snapshot = self.store.load_messages(session_id)?;
        let mut forced = self.config.config.compression.clone();
        forced.enabled = true;
        forced.threshold_pct = 0;
        let compressor = ContextCompressor::new(forced);
        let keep_recent_messages = compressor
            .config()
            .keep_recent_turns
            .max(1)
            .saturating_mul(2);
        let candidate = prune_old_tool_results(
            &snapshot,
            keep_recent_messages,
            MAX_PRUNABLE_TOOL_RESULT_BYTES,
            None,
        )?
        .messages;
        Self::ensure_not_cancelled(&cancel)?;
        let outcome = if candidate.len() <= 2 {
            compressor.compress_deterministic(&candidate, compressor.config().keep_recent_turns)
        } else {
            Self::await_with_cancel(
                &mut cancel,
                self.compression_outcome(&compressor, &candidate),
            )
            .await??
        };
        let mut outcome = tag_compression_task_note(outcome);
        if !outcome.compressed {
            outcome.messages = snapshot;
            return Ok(outcome);
        }
        Self::ensure_not_cancelled(&cancel)?;
        if !self.store.replace_messages_compressed_if_unchanged(
            session_id,
            &snapshot,
            &outcome.messages,
            &outcome.note,
        )? {
            return Err(HermesError::Conflict(
                "session transcript changed during compaction".to_owned(),
            ));
        }
        self.emit_for_session(
            session_id,
            AgentEvent::ContextCompressed {
                before_messages: outcome.before_messages,
                after_messages: outcome.after_messages,
            },
        );
        Ok(outcome)
    }

    /// Copy a session into a new root session.
    ///
    /// An active turn does not prevent forking. Its completed-history boundary is captured before
    /// the new prompt is persisted, so later appends and compression cannot widen the child. A
    /// concurrent workspace rollback is rejected.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Conflict`] during a checkpoint rollback, while an active turn is
    /// initializing without a completed history, or before any turn has completed; also returns the
    /// store's [`HermesError::NotFound`] and storage errors.
    pub fn fork_session(
        &self,
        source_id: &SessionId,
        title: Option<&str>,
    ) -> HermesResult<SessionMetadata> {
        let history = {
            let state = match self.session_activity.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if state.rolling_back.contains(source_id) {
                return Err(HermesError::Conflict(
                    "cannot fork session while a checkpoint rollback is active for this session"
                        .to_owned(),
                ));
            }
            if state.active_turns.contains_key(source_id) {
                Some(
                    state
                        .completed_histories
                        .get(source_id)
                        .and_then(|histories| histories.last())
                        .cloned()
                        .flatten()
                        .ok_or_else(|| {
                            HermesError::Conflict(
                                "cannot fork session until its latest completed history is available"
                                    .to_owned(),
                            )
                        })?,
                )
            } else {
                None
            }
        };
        if let Some(history) = history {
            self.store
                .fork_session_from_history(source_id, title, &history)
        } else {
            self.store.fork_session(source_id, title)
        }
    }

    /// Restore an optional checkpoint and delete transcript messages after a sequence number.
    ///
    /// Transcript sequences are one-based: `keep_through_seq = 0` clears every message.
    /// Checkpoint restoration completes before transcript truncation, so checkpoint failure
    /// leaves every message untouched.
    ///
    /// # Caller Invariant
    ///
    /// Callers **must not** invoke this method from a read-only RPC reader path
    /// (upstream invariant `0b3996702cf`).
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] for a negative sequence or missing checkpoint manager,
    /// [`HermesError::NotFound`] for an unknown session, [`HermesError::Conflict`] while a turn,
    /// delegated subagent, or another rollback is active, or checkpoint/storage errors.
    pub async fn rewind_to_turn(
        &self,
        session_id: &SessionId,
        keep_through_seq: i64,
        checkpoint_id: Option<&str>,
    ) -> HermesResult<usize> {
        let _rollback_guard = SessionRollbackGuard::acquire(&self.session_activity, session_id)?;
        if keep_through_seq < 0 {
            return Err(HermesError::Validation(
                "keep_through_seq must be non-negative; use 0 to clear the transcript".to_owned(),
            ));
        }
        if self.store.get_session(session_id)?.is_none() {
            return Err(HermesError::NotFound(format!("session {session_id}")));
        }
        if let Some(checkpoint_id) = checkpoint_id {
            let checkpoints = self.checkpoints.as_ref().ok_or_else(|| {
                HermesError::Validation("checkpoint manager is not configured".to_owned())
            })?;
            checkpoints
                .rollback(
                    &self.config.workspace_root,
                    session_id.as_str(),
                    checkpoint_id,
                )
                .await?;
        }
        self.store
            .delete_messages_after(session_id, keep_through_seq)
    }

    /// Restore the agent workspace to a checkpoint owned by `session_id`.
    ///
    /// This changes workspace files without deleting or rewriting session turns.
    /// Calling this on a *stopped* session (with no active turn or delegated
    /// subagent) is supported so callers can stop a session and then restore it.
    ///
    /// # Caller Invariant
    ///
    /// Callers **must not** invoke rollback from a read-only RPC reader path
    /// (upstream invariant `0b3996702cf`).
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when no checkpoint manager is configured,
    /// [`HermesError::Conflict`] while a turn, delegated subagent, or another
    /// rollback is active for `session_id`, or the manager's validation, storage,
    /// or shadow-git errors.
    pub async fn rollback_checkpoint(
        &self,
        session_id: &SessionId,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        let checkpoints = self.checkpoints.as_ref().ok_or_else(|| {
            HermesError::Validation("checkpoint manager is not configured".to_owned())
        })?;
        let _rollback_guard = SessionRollbackGuard::acquire(&self.session_activity, session_id)?;
        checkpoints
            .rollback(
                &self.config.workspace_root,
                session_id.as_str(),
                checkpoint_id,
            )
            .await
    }

    /// Replace (or disable) the trajectory writer.
    pub fn set_trajectory_writer(&self, writer: Option<TrajectoryWriter>) {
        match self.trajectory.lock() {
            Ok(mut trajectory) => *trajectory = writer,
            Err(poisoned) => *poisoned.into_inner() = writer,
        }
    }

    /// Switch the provider model used by subsequent chat requests.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when `model` is empty or contains
    /// control characters.
    pub fn set_model(&self, model: impl Into<String>) -> HermesResult<()> {
        let model = model.into();
        if model.trim().is_empty() {
            return Err(HermesError::Validation(
                "model identifier must not be empty".to_owned(),
            ));
        }
        if model.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "model identifier must not contain control characters".to_owned(),
            ));
        }
        match self.model.write() {
            Ok(mut current) => {
                *current = model;
                Ok(())
            }
            Err(poisoned) => {
                *poisoned.into_inner() = model;
                Ok(())
            }
        }
    }

    /// Return the provider model currently used by chat requests.
    pub fn current_model(&self) -> String {
        match self.model.read() {
            Ok(model) => model.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Create a new root session and persist its byte-stable system prompt at
    /// message index `0`.
    pub fn new_session(&self, title: &str, platform: &str) -> HermesResult<SessionMetadata> {
        self.create_session_with_parent(title, platform, None)
    }

    /// Ensure a caller-supplied session exists with the real rendered system
    /// prompt, creating it when absent.
    ///
    /// This is used by transports such as ACP and WebSocket that generate session
    /// identifiers before the first prompt arrives.
    pub fn ensure_session(
        &self,
        session_id: &SessionId,
        platform: &str,
    ) -> HermesResult<SessionMetadata> {
        let now = OffsetDateTime::now_utc();
        let metadata = SessionMetadata {
            id: session_id.clone(),
            title: format!("{platform} session"),
            platform: platform.to_owned(),
            provider: self.provider.name().to_owned(),
            model: self.current_model(),
            cwd: self.config.workspace_root.display().to_string(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        let system_message = Some(Message::system(self.render_system_prompt()?));
        let (metadata, created) = self
            .store
            .ensure_session_atomic(&metadata, system_message.as_ref())?;
        if created {
            return Ok(metadata);
        }
        self.ensure_system_prompt(session_id)?;
        self.store
            .get_session(session_id)?
            .ok_or_else(|| HermesError::NotFound(format!("session {session_id}")))
    }

    /// Queue a global fallback `/steer` instruction drained by the next turn of
    /// any session. Prefer [`AIAgent::steer_session`] for multi-session callers.
    pub fn queue_steer(&self, instruction: impl Into<String>) {
        self.steer(instruction);
    }

    /// Queue a global fallback `/steer` instruction.
    ///
    /// Existing single-session callers can keep using this method; it is drained
    /// alongside the per-session queue selected by [`AIAgent::steer_session`].
    /// Instructions that are empty, exceed [`MAX_STEERING_BYTES`], or exceed
    /// [`MAX_STEERING_PER_SESSION`] are dropped with a warning.
    pub fn steer(&self, instruction: impl Into<String>) {
        let instruction = instruction.into();
        if instruction.trim().is_empty() {
            return;
        }
        if instruction.len() > MAX_STEERING_BYTES {
            tracing::warn!(
                bytes = instruction.len(),
                limit = MAX_STEERING_BYTES,
                "dropping oversized global steering instruction"
            );
            return;
        }
        let mut queue = match self.global_steers.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        if queue.len() >= MAX_STEERING_PER_SESSION {
            tracing::warn!(
                limit = MAX_STEERING_PER_SESSION,
                "dropping global steering instruction because queue is full"
            );
            return;
        }
        queue.push(instruction);
    }

    /// Queue a `/steer` instruction scoped to exactly one session, returning an
    /// error if the instruction is empty, exceeds [`MAX_STEERING_BYTES`], or
    /// would exceed [`MAX_STEERING_PER_SESSION`] / [`MAX_STEERING_SESSIONS`].
    pub fn try_steer_session(
        &self,
        session_id: &SessionId,
        instruction: impl Into<String>,
    ) -> HermesResult<()> {
        let instruction = instruction.into();
        if instruction.trim().is_empty() {
            return Err(HermesError::Validation(
                "steering instruction must not be empty".to_owned(),
            ));
        }
        if instruction.len() > MAX_STEERING_BYTES {
            return Err(HermesError::Validation(format!(
                "steering instruction exceeds maximum length of {MAX_STEERING_BYTES} bytes"
            )));
        }
        let mut queues = match self.steer_queue.lock() {
            Ok(queues) => queues,
            Err(poisoned) => poisoned.into_inner(),
        };
        queues.retain(|_, queue| !queue.is_empty());
        if !queues.contains_key(session_id) && queues.len() >= MAX_STEERING_SESSIONS {
            return Err(HermesError::Validation(
                "too many sessions with queued steering instructions".to_owned(),
            ));
        }
        let queue = queues.entry(session_id.clone()).or_default();
        if queue.len() >= MAX_STEERING_PER_SESSION {
            return Err(HermesError::Validation(format!(
                "session already has {MAX_STEERING_PER_SESSION} queued steering instructions"
            )));
        }
        queue.push(instruction);
        Ok(())
    }

    /// Queue a `/steer` instruction scoped to exactly one session.
    ///
    /// Prefer [`AIAgent::try_steer_session`] when callers need explicit backpressure
    /// or cap-exceeded errors.
    pub fn steer_session(&self, session_id: &SessionId, instruction: impl Into<String>) {
        if let Err(error) = self.try_steer_session(session_id, instruction) {
            tracing::warn!(session_id = %session_id, %error, "dropping rejected steering instruction");
        }
    }

    /// Backward-compatible alias for [`AIAgent::steer_session`].
    pub fn steer_for(&self, session_id: &SessionId, instruction: impl Into<String>) {
        self.steer_session(session_id, instruction);
    }

    /// Register an observer for balanced start/end notifications on subsequent turns.
    pub fn add_turn_observer(&self, observer: Arc<dyn TurnObserver>) {
        match self.turn_observers.write() {
            Ok(mut observers) => observers.push(observer),
            Err(poisoned) => poisoned.into_inner().push(observer),
        }
    }

    /// Builder-style variant of [`AIAgent::add_turn_observer`].
    #[must_use]
    pub fn with_turn_observer(self, observer: Arc<dyn TurnObserver>) -> Self {
        self.add_turn_observer(observer);
        self
    }

    fn turn_observer_snapshot(&self) -> Vec<Arc<dyn TurnObserver>> {
        match self.turn_observers.read() {
            Ok(observers) => observers.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Subscribe to live [`AgentEvent`] updates for this agent.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Subscribe to live [`AgentEvent`] updates scoped exclusively to `session_id`
    /// over a bounded channel, failing if subscriber cardinality caps are reached.
    ///
    /// Closed subscribers are pruned before enforcing [`MAX_SESSION_SUBSCRIBERS_TOTAL`]
    /// and [`MAX_SESSION_SUBSCRIBERS_PER_SESSION`].
    pub fn try_subscribe_session(
        &self,
        session_id: SessionId,
    ) -> HermesResult<mpsc::Receiver<AgentEvent>> {
        let mut map = match self.session_events.lock() {
            Ok(map) => map,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.retain(|_, senders| {
            senders.retain(|sender| !sender.is_closed());
            !senders.is_empty()
        });
        let total: usize = map.values().map(Vec::len).sum();
        if total >= MAX_SESSION_SUBSCRIBERS_TOTAL {
            return Err(HermesError::Validation(
                "too many active session event subscribers".to_owned(),
            ));
        }
        if map
            .get(&session_id)
            .is_some_and(|senders| senders.len() >= MAX_SESSION_SUBSCRIBERS_PER_SESSION)
        {
            return Err(HermesError::Validation(format!(
                "session already has {MAX_SESSION_SUBSCRIBERS_PER_SESSION} active event subscribers"
            )));
        }
        let (sender, receiver) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        map.entry(session_id).or_default().push(sender);
        Ok(receiver)
    }

    /// Subscribe to live [`AgentEvent`] updates scoped exclusively to `session_id`.
    ///
    /// Multi-session transports (HTTP SSE, WebSocket, ACP) should use this
    /// instead of [`AIAgent::subscribe`] so concurrent turns on other sessions
    /// never leak tokens, statuses, or tool events across clients. Returns a
    /// closed receiver if subscriber cardinality caps are reached.
    pub fn subscribe_session(&self, session_id: SessionId) -> mpsc::Receiver<AgentEvent> {
        match self.try_subscribe_session(session_id) {
            Ok(receiver) => receiver,
            Err(error) => {
                tracing::warn!(
                    %error,
                    "rejecting session event subscriber; returning closed channel"
                );
                let (sender, receiver) = mpsc::channel(1);
                drop(sender);
                receiver
            }
        }
    }

    /// Evict all cached in-memory per-session state (approvals, steering queue,
    /// and live event subscribers) for `session_id`.
    pub fn evict_session_state(&self, session_id: &SessionId) {
        match self.session_approvals.lock() {
            Ok(mut map) => {
                map.remove(session_id);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(session_id);
            }
        }
        match self.session_approved_tools.lock() {
            Ok(mut map) => {
                map.remove(session_id);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(session_id);
            }
        }
        match self.steer_queue.lock() {
            Ok(mut map) => {
                map.remove(session_id);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(session_id);
            }
        }
        match self.session_events.lock() {
            Ok(mut map) => {
                map.remove(session_id);
            }
            Err(poisoned) => {
                poisoned.into_inner().remove(session_id);
            }
        }
    }

    /// Delete a session from persistent storage and evict its in-memory state.
    pub fn delete_session(&self, session_id: &SessionId) -> HermesResult<bool> {
        let deleted = self.store.delete_session(session_id)?;
        self.evict_session_state(session_id);
        Ok(deleted)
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
        self.run_turn_with_limit(session_id, user_input, cancel, limit, 0)
            .await
    }

    /// Collect `session_id` and, when requested, its ancestor parent-session chain.
    fn session_lineage(
        &self,
        session_id: &SessionId,
        include_ancestors: bool,
    ) -> HermesResult<Vec<SessionId>> {
        let mut lineage = vec![session_id.clone()];
        if !include_ancestors {
            return Ok(lineage);
        }
        let mut visited = HashSet::new();
        visited.insert(session_id.clone());
        let mut current = self
            .store
            .get_session(session_id)?
            .and_then(|session| session.parent_session_id);
        while let Some(id) = current {
            if !visited.insert(id.clone()) {
                break;
            }
            lineage.push(id.clone());
            current = self
                .store
                .get_session(&id)?
                .and_then(|session| session.parent_session_id);
        }
        Ok(lineage)
    }

    /// Create a child session linked to `parent_session_id`.
    pub(crate) fn create_child_session(
        &self,
        title: &str,
        platform: &str,
        parent_session_id: &SessionId,
    ) -> HermesResult<SessionMetadata> {
        let lineage = self.session_lineage(parent_session_id, true)?;
        let rolling_back = {
            let state = match self.session_activity.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            lineage.iter().any(|id| state.rolling_back.contains(id))
        };
        if rolling_back {
            return Err(HermesError::Conflict(
                "cannot start delegated subagent while a checkpoint rollback is active for this session"
                    .to_owned(),
            ));
        }
        self.create_session_with_parent(title, platform, Some(parent_session_id.clone()))
    }

    /// Borrow the shared state store.
    pub(crate) fn store_handle(&self) -> &Arc<StateStore> {
        &self.store
    }

    /// Stop new delegation admission for a parent and interrupt its live descendants.
    ///
    /// The durable stop commits and advances the parent's stop epoch before
    /// descendant interruption while holding the parent's delivery gate.
    /// Repeated calls preserve the first stop reason; descendant tokens
    /// independently retain their own first cancellation.
    pub fn stop_session(
        &self,
        parent_session_id: &SessionId,
        reason: &str,
    ) -> HermesResult<DelegationStop> {
        let delivery_gate = self.delegations.delivery_gate(parent_session_id);
        let _delivery = delivery_gate.lock();
        let stop = self.store.stop_session(parent_session_id, reason)?;
        delivery_gate.bump_stop_epoch();
        let interrupted_children = self
            .delegations
            .cancel_for_parent(parent_session_id, &stop.reason);
        Ok(DelegationStop {
            stop,
            interrupted_children,
        })
    }

    /// Borrow the live delegation registry used by child admission and delivery.
    pub(crate) fn delegations(&self) -> &Arc<DelegateRegistry> {
        &self.delegations
    }

    /// Emit a live agent event to global subscribers and exclusively to
    /// per-session subscribers registered for `session_id`.
    pub(crate) fn emit_for_session(&self, session_id: &SessionId, event: AgentEvent) {
        {
            let mut map = match self.session_events.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(senders) = map.get_mut(session_id) {
                senders.retain(|sender| match sender.try_send(event.clone()) {
                    Ok(()) => true,
                    Err(mpsc::error::TrySendError::Full(_)) => {
                        tracing::warn!(
                            session_id = %session_id,
                            "dropping live agent event for slow session subscriber"
                        );
                        true
                    }
                    Err(mpsc::error::TrySendError::Closed(_)) => false,
                });
                if senders.is_empty() {
                    map.remove(session_id);
                }
            }
        }
        let _ = self.events.send(event);
    }

    /// Run a turn with an explicit model-call limit and delegation depth.
    pub(crate) async fn run_turn_with_limit(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
        max_iterations: usize,
        delegation_depth: usize,
    ) -> HermesResult<TurnOutcome> {
        self.run_turn_with_delegation_limit(
            session_id,
            user_input,
            cancel,
            max_iterations,
            delegation_depth,
            DEFAULT_MAX_DELEGATION_DEPTH,
        )
        .await
    }

    /// Run a turn with an explicit model-call limit and delegation budget.
    pub(crate) fn run_turn_with_delegation_limit<'a>(
        &'a self,
        session_id: &'a SessionId,
        user_input: &'a str,
        cancel: watch::Receiver<bool>,
        max_iterations: usize,
        delegation_depth: usize,
        max_delegation_depth: usize,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = HermesResult<TurnOutcome>> + Send + 'a>>
    {
        let entry_gate = (delegation_depth == 0).then(|| {
            let gate = self.delegations.delivery_gate(session_id);
            let stop_epoch = gate.stop_epoch();
            TurnEntryGate { gate, stop_epoch }
        });
        Box::pin(async move {
            if delegation_depth == 0 {
                match current_turn_trace() {
                    Some(existing) if existing.matches_active_session(session_id.as_str()) => {
                        self.run_turn_scoped(
                            session_id,
                            user_input,
                            cancel,
                            max_iterations,
                            delegation_depth,
                            max_delegation_depth,
                            Some(existing),
                            entry_gate,
                        )
                        .await
                    }
                    Some(existing) if existing.is_active() => {
                        scope_without_turn_trace(self.run_turn_scoped(
                            session_id,
                            user_input,
                            cancel,
                            max_iterations,
                            delegation_depth,
                            max_delegation_depth,
                            None,
                            entry_gate,
                        ))
                        .await
                    }
                    _ => {
                        let guard = TurnTraceGuard::new(session_id.to_string());
                        let trace = guard.trace();
                        scope_turn_trace(
                            trace.clone(),
                            self.run_turn_scoped(
                                session_id,
                                user_input,
                                cancel,
                                max_iterations,
                                delegation_depth,
                                max_delegation_depth,
                                Some(trace),
                                entry_gate,
                            ),
                        )
                        .await
                    }
                }
            } else {
                scope_without_turn_trace(self.run_turn_scoped(
                    session_id,
                    user_input,
                    cancel,
                    max_iterations,
                    delegation_depth,
                    max_delegation_depth,
                    None,
                    entry_gate,
                ))
                .await
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn_scoped(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
        max_iterations: usize,
        delegation_depth: usize,
        max_delegation_depth: usize,
        trace: Option<TurnTrace>,
        entry_gate: Option<TurnEntryGate>,
    ) -> HermesResult<TurnOutcome> {
        let provider_turn = ProviderTurnTracker::new();
        scope_provider_turn(
            provider_turn.clone(),
            Box::pin(self.run_turn_observed(
                session_id,
                user_input,
                cancel,
                max_iterations,
                delegation_depth,
                max_delegation_depth,
                trace,
                provider_turn,
                entry_gate,
            )),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn_observed(
        &self,
        session_id: &SessionId,
        user_input: &str,
        cancel: watch::Receiver<bool>,
        max_iterations: usize,
        delegation_depth: usize,
        max_delegation_depth: usize,
        trace: Option<TurnTrace>,
        provider_turn: ProviderTurnTracker,
        entry_gate: Option<TurnEntryGate>,
    ) -> HermesResult<TurnOutcome> {
        let turn_observers = self.turn_observer_snapshot();
        let turn_number = if turn_observers.is_empty() {
            1
        } else {
            self.store.load_messages(session_id).map_or(1, |messages| {
                messages
                    .iter()
                    .filter(|message| message.role == Role::User)
                    .count()
                    .saturating_add(1)
            })
        };
        let mut observation =
            ActiveTurnObservation::start(session_id.clone(), turn_number, turn_observers);
        if let Some(trace) = &trace {
            trace.worker_start();
            trace.agent_ready();
        }
        let result = self
            .run_turn_inner(
                session_id,
                user_input,
                cancel,
                max_iterations,
                delegation_depth,
                max_delegation_depth,
                trace,
                entry_gate,
            )
            .await;
        if let Err(error) = &result {
            let message = Redactor::redact_text(&error.to_string(), Some(self.secrets.as_ref()));
            self.emit_for_session(
                session_id,
                AgentEvent::TurnFailed {
                    session_id: session_id.clone(),
                    error: message,
                },
            );
        }
        match &result {
            Ok(_) => observation.finish(TurnExit::Completed),
            Err(HermesError::Cancelled(_)) => observation.finish(TurnExit::Interrupted),
            Err(_) => observation.finish(TurnExit::Failed(provider_turn.terminal_failure())),
        }
        result
    }

    /// Execute the body of one turn, emitting failure events from the wrapper.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    async fn run_turn_inner(
        &self,
        session_id: &SessionId,
        user_input: &str,
        mut cancel: watch::Receiver<bool>,
        max_iterations: usize,
        delegation_depth: usize,
        max_delegation_depth: usize,
        trace: Option<TurnTrace>,
        entry_gate: Option<TurnEntryGate>,
    ) -> HermesResult<TurnOutcome> {
        Self::ensure_not_cancelled(&cancel)?;
        let lineage = self.session_lineage(session_id, delegation_depth > 0)?;
        let mut turn_guard = SessionTurnGuard::acquire(&self.session_activity, lineage)?;
        if let Some(entry_gate) = entry_gate {
            // A new explicit turn opens fresh delegation admission only when no
            // stop raced between turn entry and initialization. Older tokens
            // stay cancelled and cannot deliver into this turn.
            let _delivery = entry_gate.gate.lock();
            Self::ensure_not_cancelled(&cancel)?;
            if entry_gate.gate.stop_epoch() != entry_gate.stop_epoch {
                return Err(HermesError::Cancelled(
                    "session stopped before turn initialized".to_owned(),
                ));
            }
            self.store.clear_session_stop(session_id)?;
        }
        let max_iterations = max_iterations.max(1);
        let session_load_started = Instant::now();
        let session = self
            .store
            .get_session(session_id)?
            .ok_or_else(|| HermesError::NotFound(format!("session {session_id}")))?;
        let mut messages = self.load_or_init_messages(session_id)?;
        let completed_history = messages
            .iter()
            .rposition(|message| message.role == Role::Assistant && message.tool_calls.is_empty())
            .map(|completed_through| messages[..=completed_through].to_vec());
        turn_guard.record_completed_history(session_id, completed_history);
        if let Some(trace) = &trace {
            trace.session_loaded(session_load_started, messages.len());
        }

        let turn_number = messages
            .iter()
            .filter(|message| message.role == Role::User)
            .count()
            .saturating_add(1);

        let prompt_started = Instant::now();
        if let Some(trace) = &trace {
            trace.prompt_start();
        }
        let rendered_user = self.render_user_input(session_id, user_input)?;
        self.append_user_message(session_id, &mut messages, rendered_user)?;
        if let Some(trace) = &trace {
            trace.prompt_built(prompt_started);
        }
        self.emit_for_session(
            session_id,
            AgentEvent::TurnStarted {
                session_id: session_id.clone(),
                turn: turn_number,
            },
        );

        let mut usage = TokenUsage::default();
        let mut iterations = 0_usize;
        let mut compressed = false;
        let mut completed = false;
        let mut final_response = String::new();
        let mut total_tool_calls = 0_usize;
        let mut had_error_recovery = false;
        let mut nudge_evaluated = false;
        let mut next_reply_segment = 2_u64;
        let mut turn_checkpoint: Option<CheckpointInfo> = None;
        let mut checkpoint_attempted = false;

        while iterations < max_iterations {
            Self::ensure_not_cancelled(&cancel)?;
            iterations = iterations.saturating_add(1);
            self.maybe_compress(session_id, &mut messages, &mut compressed, &mut cancel)
                .await?;

            let completion_cancel = cancel.clone();
            let response = Self::await_with_cancel(
                &mut cancel,
                self.complete(
                    session_id,
                    messages.clone(),
                    self.tool_definitions(),
                    completion_cancel,
                ),
            )
            .await??;
            usage.add_assign(response.usage);
            validate_tool_call_count(response.message.tool_calls.len())?;
            let mut assistant = Self::assistant_message(&response.message);
            let mut rejected_tool_results = assistant
                .tool_calls
                .iter_mut()
                .map(reject_oversized_delegate_schema)
                .collect::<Vec<_>>();
            let calls = assistant.tool_calls.clone();
            self.store.append_message(session_id, &assistant)?;
            messages.push(assistant.clone());

            if calls.is_empty() {
                let steer = self.drain_steers(session_id);
                if !steer.is_empty() {
                    self.emit_for_session(
                        session_id,
                        AgentEvent::ReplySegmentSealed {
                            session_id: session_id.clone(),
                            next_segment: next_reply_segment,
                        },
                    );
                    next_reply_segment = next_reply_segment.saturating_add(1);
                    self.append_user_message(session_id, &mut messages, steer.join("\n\n"))?;
                    continue;
                }
                final_response = assistant.content;
                completed = true;
                break;
            }

            total_tool_calls = total_tool_calls.saturating_add(calls.len());
            for (index, call) in calls.iter().enumerate() {
                if let Err(error) = Self::ensure_not_cancelled(&cancel) {
                    self.persist_cancelled_tool_calls(session_id, &mut messages, &calls[index..])?;
                    return Err(error);
                }
                if let Some(tool_message) =
                    rejected_tool_results.get_mut(index).and_then(Option::take)
                {
                    had_error_recovery = true;
                    self.store.append_message(session_id, &tool_message)?;
                    messages.push(tool_message);
                    continue;
                }
                let call_cancel = cancel.clone();
                let mut checkpoint_state = TurnCheckpointState {
                    turn: u64::try_from(turn_number).unwrap_or(u64::MAX),
                    attempted: &mut checkpoint_attempted,
                    checkpoint: &mut turn_checkpoint,
                };
                let executed = Self::await_with_cancel(
                    &mut cancel,
                    self.execute_tool_call(
                        session_id,
                        call,
                        delegation_depth,
                        max_delegation_depth,
                        call_cancel,
                        &mut checkpoint_state,
                    ),
                )
                .await;
                let (tool_message, ok) = match executed {
                    Ok(Ok(pair)) => pair,
                    Ok(Err(error)) | Err(error) => {
                        self.persist_cancelled_tool_calls(
                            session_id,
                            &mut messages,
                            &calls[index..],
                        )?;
                        return Err(error);
                    }
                };
                if !ok {
                    had_error_recovery = true;
                }
                self.store.append_message(session_id, &tool_message)?;
                messages.push(tool_message);
            }

            let mut injections = self.drain_steers(session_id);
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
            self.maybe_compress(session_id, &mut messages, &mut compressed, &mut cancel)
                .await?;
            let completion_cancel = cancel.clone();
            let response = Self::await_with_cancel(
                &mut cancel,
                self.complete(session_id, messages.clone(), Vec::new(), completion_cancel),
            )
            .await??;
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
            self.emit_for_session(
                session_id,
                AgentEvent::Status {
                    level: "warn".to_owned(),
                    message: format!(
                        "maximum iterations ({max_iterations}) reached; completed one tools-disabled grace turn"
                    ),
                },
            );
        }

        let message_count = self.store.load_messages(session_id)?.len();
        let mut cumulative = session.usage;
        cumulative.add_assign(usage);
        self.store
            .update_session_usage(session_id, cumulative, message_count)?;

        if let Some(writer) = match self.trajectory.lock() {
            Ok(trajectory) => trajectory.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        } && let Err(error) = writer.write_turn(
            session_id,
            turn_number,
            &messages,
            usage,
            &final_response,
            compressed,
            self.secrets.as_ref(),
        ) {
            let reason = Redactor::redact_text(&error.to_string(), Some(self.secrets.as_ref()));
            tracing::warn!(
                session_id = %session_id,
                turn_number,
                error = %reason,
                "failed to persist turn trajectory; preserving completed turn response"
            );
        }

        self.emit_for_session(
            session_id,
            AgentEvent::TurnCompleted {
                session_id: session_id.clone(),
                final_response: final_response.clone(),
                usage,
            },
        );

        Ok(TurnOutcome {
            session_id: session_id.clone(),
            final_response,
            iterations,
            usage,
            compressed,
            checkpoint: turn_checkpoint,
        })
    }

    /// Build and persist a session, optionally linked to a parent.
    fn create_session_with_parent(
        &self,
        title: &str,
        platform: &str,
        parent_session_id: Option<SessionId>,
    ) -> HermesResult<SessionMetadata> {
        let now = OffsetDateTime::now_utc();
        let system = Message::system(self.render_system_prompt()?);
        let metadata = SessionMetadata {
            id: SessionId::generate(),
            title: title.to_owned(),
            platform: platform.to_owned(),
            provider: self.provider.name().to_owned(),
            model: self.current_model(),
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
            self.evict_session_state(&metadata.id);
            return Err(error);
        }
        self.store
            .get_session(&metadata.id)?
            .ok_or_else(|| HermesError::NotFound(format!("session {}", metadata.id)))
    }

    /// Ensure an existing session has exactly one byte-stable index-0 system prompt.
    fn ensure_system_prompt(&self, session_id: &SessionId) -> HermesResult<()> {
        let mut messages = self.store.load_messages(session_id)?;
        if messages.is_empty() {
            let system = Message::system(self.render_system_prompt()?);
            self.store.append_message(session_id, &system)?;
        } else if messages[0].role != Role::System {
            let system = Message::system(self.render_system_prompt()?);
            let mut repaired = Vec::with_capacity(messages.len().saturating_add(1));
            repaired.push(system);
            repaired.append(&mut messages);
            self.store.replace_messages_compressed(
                session_id,
                &repaired,
                "inserted missing index-0 system prompt during session ensure",
            )?;
        }
        Ok(())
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
    fn render_user_input(&self, session_id: &SessionId, user_input: &str) -> HermesResult<String> {
        let Some((name, task)) = parse_slash_skill(user_input) else {
            return Ok(user_input.to_owned());
        };
        let Some((record, body)) = self.skills.get(name)? else {
            self.emit_for_session(
                session_id,
                AgentEvent::Status {
                    level: "warn".to_owned(),
                    message: format!("skill '{name}' was not found; forwarding raw user input"),
                },
            );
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

    /// Drain pending global and session-scoped `/steer` instructions for a
    /// session in FIFO order.
    pub fn drain_steers_for(&self, session_id: &SessionId) -> Vec<String> {
        self.drain_steers(session_id)
    }

    /// Drain queued `/steer` instructions for one session in FIFO order.
    fn drain_steers(&self, session_id: &SessionId) -> Vec<String> {
        let mut drained = match self.global_steers.lock() {
            Ok(mut queue) => std::mem::take(&mut *queue),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        match self.steer_queue.lock() {
            Ok(mut queues) => {
                if let Some(mut session_queue) = queues.remove(session_id) {
                    drained.append(&mut session_queue);
                }
            }
            Err(poisoned) => {
                if let Some(mut session_queue) = poisoned.into_inner().remove(session_id) {
                    drained.append(&mut session_queue);
                }
            }
        }
        drained
    }

    /// Return whether a tool name has a blanket approval recorded for this session.
    ///
    /// Upstream aliases resolve via [`ToolRegistry::policy_name`] so approving
    /// `patch` and calling `patch_file` share one entry unless `patch` is
    /// directly registered.
    fn tool_is_session_approved(&self, session_id: &SessionId, tool_name: &str) -> bool {
        let policy = self.tools.policy_name(tool_name);
        let mut sessions = match self.session_approved_tools.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        sessions
            .get_mut(session_id)
            .is_some_and(|names| names.contains(policy))
    }

    /// Remember a blanket tool approval for the remainder of one session.
    ///
    /// Fails closed when [`MAX_APPROVED_TOOLS_PER_SESSION`] is reached: the extra
    /// tool is skipped so future calls continue prompting. The name is stored
    /// under [`ToolRegistry::policy_name`] so aliases cannot duplicate entries
    /// without conflating a directly registered tool with a builtin.
    fn approve_tool_for_session(&self, session_id: &SessionId, tool_name: &str) {
        let policy = self.tools.policy_name(tool_name);
        let mut sessions = match self.session_approved_tools.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(names) = sessions.get_mut(session_id) {
            if !names.contains(policy) && names.len() >= MAX_APPROVED_TOOLS_PER_SESSION {
                tracing::warn!(
                    limit = MAX_APPROVED_TOOLS_PER_SESSION,
                    "session approved-tool cache reached capacity; skipping additional approval"
                );
                return;
            }
            names.insert(policy.to_owned());
            return;
        }
        let mut names = HashSet::new();
        names.insert(policy.to_owned());
        sessions.insert(session_id.clone(), names);
    }

    fn is_mcp_tool_name(&self, name: &str) -> bool {
        self.tools
            .get(name)
            .is_some_and(|tool| tool.toolset().eq_ignore_ascii_case("mcp"))
            || name.starts_with("mcp__")
    }

    /// Evaluate a tool against the approval engine scoped to one session.
    ///
    /// Non-MCP tools are evaluated under [`ToolRegistry::policy_name`] so a
    /// call made as `execute_code` is screened like `code_execution` when
    /// aliased, while directly registered tools keep their own policy name.
    fn evaluate_tool_for_session(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
    ) -> ApprovalDecision {
        let is_mcp_tool = self.is_mcp_tool_name(&call.name);
        let evaluation_name = if is_mcp_tool {
            format!("mcp::{}", call.name)
        } else {
            self.tools.policy_name(&call.name).to_owned()
        };
        let mut engines = match self.session_approvals.lock() {
            Ok(engines) => engines,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(engine) = engines.get_mut(session_id) {
            return engine.evaluate_tool(&evaluation_name, &call.arguments);
        }
        drop(engines);
        self.base_approval
            .evaluate_tool(&evaluation_name, &call.arguments)
    }

    /// Record a session approval pattern without widening any other session.
    fn approve_pattern_for_session(
        &self,
        session_id: &SessionId,
        pattern: String,
    ) -> HermesResult<()> {
        let mut engines = match self.session_approvals.lock() {
            Ok(engines) => engines,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(engine) = engines.get_mut(session_id) {
            return engine.approve_pattern_for_session(pattern);
        }
        // Compile before inserting so an invalid regex cannot evict another session.
        let mut engine = self.base_approval.clone();
        engine.approve_pattern_for_session(pattern)?;
        engines.insert(session_id.clone(), engine);
        Ok(())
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
        let mut curator = match self.curator.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if curator.should_nudge(tool_calls, had_error_recovery) {
            let hint = curator.render_nudge_hint().to_owned();
            curator.record_nudge();
            *evaluated = true;
            Some(hint)
        } else {
            None
        }
    }

    /// Prune and compress the transcript when configured thresholds are exceeded.
    pub(crate) async fn maybe_compress(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<Message>,
        compressed: &mut bool,
        cancel: &mut watch::Receiver<bool>,
    ) -> HermesResult<()> {
        Self::ensure_not_cancelled(cancel)?;
        let compressor = ContextCompressor::new(self.config.config.compression.clone());
        if !compressor.should_compress(messages, self.config.context_window) {
            return Ok(());
        }

        let snapshot = messages.clone();
        let keep_recent_messages = compressor
            .config()
            .keep_recent_turns
            .max(1)
            .saturating_mul(2);
        let prune_report = prune_old_tool_results(
            &snapshot,
            keep_recent_messages,
            MAX_PRUNABLE_TOOL_RESULT_BYTES,
            None,
        )?;
        let pruned_count = prune_report.pruned_count;
        let bytes_saved = prune_report.bytes_saved;
        let candidate = prune_report.messages;

        Self::ensure_not_cancelled(cancel)?;
        let mut outcome =
            Self::await_with_cancel(cancel, self.compression_outcome(&compressor, &candidate))
                .await??;
        outcome = tag_compression_task_note(outcome);
        if !outcome.compressed {
            if pruned_count == 0 {
                return Ok(());
            }
            outcome.note = format!(
                "proactive tool-result pruning; pruned={pruned_count}; bytes_saved={bytes_saved} [task=compression]"
            );
        }
        Self::ensure_not_cancelled(cancel)?;
        self.persist_compression_outcome(session_id, &snapshot, outcome, messages, compressed)
    }

    /// Summarize a threshold-crossing candidate with the optional auxiliary provider.
    async fn compression_outcome(
        &self,
        compressor: &ContextCompressor,
        candidate: &[Message],
    ) -> HermesResult<CompressionOutcome> {
        let Some((ref provider, ref model)) = self.compression_provider else {
            return Ok(compressor.compress(candidate, self.config.context_window));
        };
        match compressor
            .compress_with_provider(
                provider.as_ref(),
                model,
                candidate,
                self.config.context_window,
            )
            .await
        {
            Ok(outcome) => Ok(outcome),
            Err(error @ HermesError::Cancelled(_)) => Err(error),
            Err(_) => {
                tracing::warn!(
                    task = COMPRESSION_TASK_ID,
                    "auxiliary compression failed; using deterministic fallback"
                );
                Ok(compressor.compress(candidate, self.config.context_window))
            }
        }
    }

    /// Persist a compression or pruning outcome against its exact source snapshot.
    fn persist_compression_outcome(
        &self,
        session_id: &SessionId,
        snapshot: &[Message],
        outcome: CompressionOutcome,
        messages: &mut Vec<Message>,
        compressed: &mut bool,
    ) -> HermesResult<()> {
        let did_compress = outcome.compressed;
        let before_messages = outcome.before_messages;
        let after_messages = outcome.after_messages;
        let note = outcome.note;
        if !self.store.replace_messages_compressed_if_unchanged(
            session_id,
            snapshot,
            &outcome.messages,
            &note,
        )? {
            // A concurrent compactor committed from the same or a newer
            // snapshot. Never replace its summary with this held history.
            *messages = self.store.load_messages(session_id)?;
            return Ok(());
        }
        *messages = outcome.messages;
        if did_compress {
            *compressed = true;
            self.emit_for_session(
                session_id,
                AgentEvent::ContextCompressed {
                    before_messages,
                    after_messages,
                },
            );
        }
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
        session_id: &SessionId,
        messages: Vec<Message>,
        tools: Vec<ToolDefinition>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        let request = ChatRequest {
            model: self.current_model(),
            messages,
            tools,
            max_tokens: None,
            temperature: None,
            stream: self.config.config.display.streaming,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        };
        let (sender, mut receiver) = mpsc::channel::<StreamChunk>(128);
        let agent = self.clone();
        let target_session = session_id.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(chunk) = receiver.recv().await {
                match chunk {
                    StreamChunk::TextDelta(delta) => {
                        agent.emit_for_session(&target_session, AgentEvent::TextDelta { delta });
                    }
                    StreamChunk::ReasoningDelta(delta) => {
                        agent.emit_for_session(
                            &target_session,
                            AgentEvent::ReasoningDelta { delta },
                        );
                    }
                    StreamChunk::ToolCallDelta { .. }
                    | StreamChunk::Usage(_)
                    | StreamChunk::Done { .. } => {}
                }
            }
        });

        let provider_turn = current_provider_turn();
        let failure_revision = provider_turn
            .as_ref()
            .map_or(0, ProviderTurnTracker::failure_revision);
        if let Some(tracker) = &provider_turn {
            tracker.set_terminal_failure(None);
        }
        let result = self
            .provider
            .complete_with_cancellation(&request, Some(sender), cancel)
            .await;
        if let Err(error) = forwarder.await {
            tracing::warn!(%error, "stream forwarding task failed");
        }
        let result = result.and_then(|response| {
            validate_tool_call_count(response.message.tool_calls.len())?;
            Ok(response)
        });

        let route = ProviderRoute::new(self.provider.name(), request.model.clone());
        if matches!(&result, Ok(response) if is_refusal_finish(&response.finish_reason)) {
            if let Some(tracker) = &provider_turn {
                if tracker.failure_revision() == failure_revision
                    || tracker.latest_failure().is_none_or(|verdict| {
                        verdict.failure_class != ProviderFailureClass::ContentPolicy
                    })
                {
                    tracker.record_failure(&route, ProviderFailureClass::ContentPolicy, None);
                }
                let failure = tracker.latest_failure();
                tracker.set_terminal_failure(failure);
            }
            return Err(HermesError::Provider(
                "provider returned an HTTP 200 safety/content-policy refusal".to_owned(),
            ));
        }
        if let Err(error) = &result
            && let Some(failure_class) = ProviderFailureClass::from_agent_error(error)
            && let Some(tracker) = &provider_turn
        {
            if tracker.failure_revision() == failure_revision
                || tracker.latest_failure().is_none_or(|verdict| {
                    !recorded_class_matches_terminal_error(verdict.failure_class, failure_class)
                })
            {
                tracker.record_failure(&route, failure_class, None);
            }
            let failure = tracker.latest_failure();
            tracker.set_terminal_failure(failure);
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
    async fn execute_tool_call(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
        delegation_depth: usize,
        max_delegation_depth: usize,
        cancel: watch::Receiver<bool>,
        checkpoint_state: &mut TurnCheckpointState<'_>,
    ) -> HermesResult<(Message, bool)> {
        let started = Instant::now();
        let summary = self.redacted_preview(&call.arguments.to_string(), 240);
        self.emit_for_session(
            session_id,
            AgentEvent::ToolStarted {
                call_id: call.id.clone(),
                name: call.name.clone(),
                summary: summary.clone(),
            },
        );

        // Interceptors observe the registry policy name so allow/deny lists
        // (for example read-only plan mode) evaluate upstream aliases such as
        // `execute_code` under their canonical target while avoiding a clone
        // when no interceptors are installed or the name is unchanged.
        let policy = self.tools.policy_name(&call.name);
        let plan_gate = self
            .plan_mode
            .as_ref()
            .filter(|gate| gate.enabled.load(Ordering::Acquire));
        let has_pre_interceptors = !self.interceptors.is_empty() || plan_gate.is_some();
        let owned_interceptor_call =
            (has_pre_interceptors && policy != call.name).then(|| ToolCall {
                id: call.id.clone(),
                name: policy.to_owned(),
                arguments: call.arguments.clone(),
            });
        let interceptor_call = owned_interceptor_call.as_ref().unwrap_or(call);

        let mut outcome: HermesResult<ToolResult> = Ok(ToolResult::ok(String::new()));
        let mut blocked_by_interceptor = false;
        if let Some(gate) = plan_gate
            && let Err(error) = gate
                .interceptor
                .before_tool_call(interceptor_call, session_id)
                .await
        {
            outcome = Err(error);
            blocked_by_interceptor = true;
        }
        if !blocked_by_interceptor {
            for interceptor in &self.interceptors {
                if let Err(error) = interceptor
                    .before_tool_call(interceptor_call, session_id)
                    .await
                {
                    outcome = Err(error);
                    blocked_by_interceptor = true;
                    break;
                }
            }
        }
        if !blocked_by_interceptor {
            outcome = self
                .execute_with_approval(
                    session_id,
                    call,
                    delegation_depth,
                    max_delegation_depth,
                    &cancel,
                    checkpoint_state,
                )
                .await;
        }

        let result = match outcome {
            Ok(result) => result,
            Err(error @ HermesError::Cancelled(_)) => {
                // A stopped delegation must not turn its retained late outcome
                // into a successful parent tool result and another model call.
                return Err(error);
            }
            Err(error) => ToolResult::err(error.to_string()),
        };
        let ok = !result.is_error;
        let preserve_delegate_json = self.tools.policy_name(&call.name) == "delegate_task"
            && serde_json::from_str::<serde_json::Value>(&result.output)
                .is_ok_and(|output| output == result.metadata);
        let output = if preserve_delegate_json {
            result.output
        } else {
            Redactor::redact_text(&result.output, Some(self.secrets.as_ref()))
        };
        if !self.interceptors.is_empty() {
            let mut metadata = result.metadata;
            redact_json_value(&mut metadata, Some(self.secrets.as_ref()));
            let redacted_result = ToolResult {
                output: output.clone(),
                is_error: result.is_error,
                metadata,
            };
            for interceptor in &self.interceptors {
                interceptor
                    .after_tool_call(interceptor_call, &redacted_result, session_id)
                    .await;
            }
        }
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.emit_for_session(
            session_id,
            AgentEvent::ToolCompleted {
                call_id: call.id.clone(),
                name: call.name.clone(),
                ok,
                duration_ms,
                preview: truncate_head_tail(&output, 240),
            },
        );
        let message = Message::tool_result(call.id.clone(), call.name.clone(), output);
        Ok((message, ok))
    }

    /// Apply approval policy and then run the registry tool.
    async fn execute_with_approval(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
        delegation_depth: usize,
        max_delegation_depth: usize,
        cancel: &watch::Receiver<bool>,
        checkpoint_state: &mut TurnCheckpointState<'_>,
    ) -> HermesResult<ToolResult> {
        let policy = self.tools.policy_name(&call.name);
        let is_mcp_tool = self.is_mcp_tool_name(&call.name);
        let requires_per_call_approval = is_mcp_tool
            || tool_name_requires_per_call_approval(&call.name)
            || is_browser_evaluate_call(call);
        if !requires_per_call_approval && self.tool_is_session_approved(session_id, &call.name) {
            return self
                .run_registered_tool(
                    session_id,
                    call,
                    delegation_depth,
                    max_delegation_depth,
                    cancel,
                    checkpoint_state,
                )
                .await;
        }

        let decision = self.evaluate_tool_for_session(session_id, call);

        match decision {
            ApprovalDecision::Allow => {
                self.run_registered_tool(
                    session_id,
                    call,
                    delegation_depth,
                    max_delegation_depth,
                    cancel,
                    checkpoint_state,
                )
                .await
            }
            ApprovalDecision::Deny { reason, risk } => Ok(ToolResult::err(format!(
                "Tool '{}' denied at {risk:?} risk: {reason}",
                call.name
            ))),
            ApprovalDecision::RequireApproval { reason, risk } => {
                // The operator approves the resolved policy name so an upstream
                // alias like `skills_list` is presented as `skills`.
                let request = ApprovalRequest::new(
                    session_id.clone(),
                    policy.to_owned(),
                    call.arguments.clone(),
                    reason.clone(),
                    risk,
                );
                let preview_limit = if is_mcp_tool { 1024 } else { 240 };
                let summary = self.redacted_preview(&call.arguments.to_string(), preview_limit);
                self.emit_for_session(
                    session_id,
                    AgentEvent::ApprovalRequested {
                        call_id: call.id.clone(),
                        tool: policy.to_owned(),
                        command_preview: summary,
                        risk: match request.risk {
                            RiskLevel::Low => "low",
                            RiskLevel::Medium => "medium",
                            RiskLevel::High => "high",
                            RiskLevel::Critical => "critical",
                        }
                        .to_owned(),
                        reason: request.reason.clone(),
                    },
                );
                match self.approval_handler.request_approval(request).await {
                    Ok(ApprovalChoice::ApproveOnce) => {
                        self.run_registered_tool(
                            session_id,
                            call,
                            delegation_depth,
                            max_delegation_depth,
                            cancel,
                            checkpoint_state,
                        )
                        .await
                    }
                    Ok(ApprovalChoice::ApproveSession) => {
                        let downgrade_to_oneshot = is_mcp_tool
                            || is_browser_evaluate_call(call)
                            || is_commandless_terminal_call(call)
                            || matches!(
                                policy,
                                "code_execution"
                                    | "cronjob"
                                    | "memory"
                                    | "skills"
                                    | "delegate_task"
                                    | "process_manage"
                                    | TOOL_CALL_NAME
                            );
                        if downgrade_to_oneshot {
                            tracing::info!(
                                tool = %call.name,
                                "downgraded session approval to one-shot; per-call approval is enforced"
                            );
                        } else if call.name == "terminal" {
                            if let Some(pattern) = approval_pattern_for_call(call)
                                && let Err(error) =
                                    self.approve_pattern_for_session(session_id, pattern)
                            {
                                tracing::warn!(
                                    %error,
                                    "failed to persist per-session approval pattern"
                                );
                            }
                        } else if !tool_name_requires_per_call_approval(&call.name) {
                            self.approve_tool_for_session(session_id, &call.name);
                        }
                        self.run_registered_tool(
                            session_id,
                            call,
                            delegation_depth,
                            max_delegation_depth,
                            cancel,
                            checkpoint_state,
                        )
                        .await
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
        delegation_depth: usize,
        max_delegation_depth: usize,
        cancel: &watch::Receiver<bool>,
        checkpoint_state: &mut TurnCheckpointState<'_>,
    ) -> HermesResult<ToolResult> {
        let approval = self.yolo_approval.clone();
        let path_policy = PathPolicy::new(&self.config.workspace_root)?;
        let subagent_runner = if delegation_depth < max_delegation_depth {
            let agent = Arc::new(self.clone());
            let parent_session_id = session_id.clone();
            let cancel = cancel.clone();
            let secrets = Arc::clone(&self.secrets);
            let child_max_iterations = self.config.config.max_iterations;
            let callback: SubagentCallback = Arc::new(move |task, label, output_schema| {
                let agent = Arc::clone(&agent);
                let parent_session_id = parent_session_id.clone();
                let cancel = cancel.clone();
                let secrets = Arc::clone(&secrets);
                Box::pin(async move {
                    let structured_output_requested = output_schema.is_some();
                    let spec = SubagentSpec {
                        role: label,
                        prompt: task,
                        max_iterations: child_max_iterations,
                        output_schema: output_schema.as_deref().cloned(),
                    };
                    let outcome = crate::delegate::run_subagent_with_secrets(
                        agent,
                        parent_session_id,
                        spec,
                        delegation_depth,
                        max_delegation_depth,
                        cancel,
                        Some(secrets.as_ref()),
                    )
                    .await?;
                    finish_subagent_callback(outcome, structured_output_requested, secrets.as_ref())
                })
            });
            Some(callback)
        } else {
            None
        };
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
            delegation_depth,
            max_delegation_depth,
            subagent_runner,
        };
        self.maybe_capture_checkpoint(session_id, call, checkpoint_state)
            .await;
        Self::ensure_not_cancelled(cancel)?;
        self.tools
            .execute(&call.name, call.arguments.clone(), &context)
            .await
    }

    /// Capture at most one best-effort checkpoint before an approved mutation.
    async fn maybe_capture_checkpoint(
        &self,
        session_id: &SessionId,
        call: &ToolCall,
        state: &mut TurnCheckpointState<'_>,
    ) {
        if *state.attempted || !is_mutating_tool(&call.name) {
            return;
        }
        if self.tools.get(&call.name).is_none() {
            return;
        }
        // Screen under the registry's policy name (matching `ToolRegistry::execute`).
        let policy = self.tools.policy_name(&call.name);
        if matches!(
            self.yolo_approval.evaluate_tool(policy, &call.arguments),
            ApprovalDecision::Deny { .. }
        ) {
            return;
        }
        let Some(checkpoints) = self.checkpoints.as_ref() else {
            return;
        };
        *state.attempted = true;
        let next_turn = match checkpoints
            .list(&self.config.workspace_root, session_id.as_str())
            .await
        {
            Ok(entries) => entries
                .iter()
                .map(|entry| entry.turn)
                .max()
                .map_or(state.turn, |last| state.turn.max(last.saturating_add(1)))
                .max(1),
            Err(error) => {
                tracing::warn!(
                    session_id = %session_id,
                    error_kind = hermes_error_kind(&error),
                    "checkpoint list failed; skipping snapshot and continuing approved tool execution"
                );
                return;
            }
        };
        let summary = format!("before first mutating tool in turn {next_turn}");
        match checkpoints
            .snapshot(
                &self.config.workspace_root,
                session_id.as_str(),
                next_turn,
                &summary,
            )
            .await
        {
            Ok(info) => *state.checkpoint = info,
            Err(error) => {
                tracing::warn!(
                    session_id = %session_id,
                    turn = next_turn,
                    error_kind = hermes_error_kind(&error),
                    "checkpoint snapshot failed; continuing approved tool execution"
                );
            }
        }
    }

    /// Persist synthetic tool results for calls cancelled before completion.
    fn persist_cancelled_tool_calls(
        &self,
        session_id: &SessionId,
        messages: &mut Vec<Message>,
        calls: &[ToolCall],
    ) -> HermesResult<()> {
        validate_tool_call_count(calls.len())?;
        for call in calls {
            let message = Message::tool_result(
                call.id.clone(),
                call.name.clone(),
                "Turn cancelled before tool execution completed.",
            );
            self.store.append_message(session_id, &message)?;
            messages.push(message);
        }
        Ok(())
    }

    /// Redact and bound arbitrary text for event previews.
    fn redacted_preview(&self, text: &str, max_chars: usize) -> String {
        let redacted = Redactor::redact_text(text, Some(self.secrets.as_ref()));
        truncate_head_tail(&redacted, max_chars)
    }

    /// Return an error when the user has requested cancellation.
    fn ensure_not_cancelled(cancel: &watch::Receiver<bool>) -> HermesResult<()> {
        if *cancel.borrow() {
            Err(Self::cancelled_error())
        } else {
            Ok(())
        }
    }

    /// Build the stable cancellation error used by all turn phases.
    fn cancelled_error() -> HermesError {
        HermesError::Cancelled("agent turn cancelled by user".to_owned())
    }

    /// Await `future` while honoring a cancellation watch channel.
    ///
    /// A dropped sender that never signalled cancellation is treated as
    /// "cancellation unavailable" rather than as a cancellation request.
    async fn await_with_cancel<T>(
        cancel: &mut watch::Receiver<bool>,
        future: impl Future<Output = T>,
    ) -> HermesResult<T> {
        if *cancel.borrow() {
            return Err(Self::cancelled_error());
        }
        tokio::pin!(future);
        loop {
            if *cancel.borrow() {
                return Err(Self::cancelled_error());
            }
            tokio::select! {
                changed = cancel.changed() => {
                    if *cancel.borrow() {
                        return Err(Self::cancelled_error());
                    }
                    if changed.is_err() {
                        return Ok(future.await);
                    }
                }
                result = &mut future => return Ok(result),
            }
        }
    }
}

/// Minimal terminal backend used by deterministic scripted agents.
struct NullTerminal;

#[async_trait::async_trait]
impl TerminalBackend for NullTerminal {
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

/// Return a stable variant tag for [`HermesError`] without raw stderr or paths.
fn hermes_error_kind(error: &HermesError) -> &'static str {
    match error {
        HermesError::Config(_) => "config",
        HermesError::Io(_) => "io",
        HermesError::Serialization(_) => "serialization",
        HermesError::NotFound(_) => "not_found",
        HermesError::Security(_) => "security",
        HermesError::Provider(_) => "provider",
        HermesError::Tool(_) => "tool",
        HermesError::Storage(_) => "storage",
        HermesError::Conflict(_) => "conflict",
        HermesError::Protocol(_) => "protocol",
        HermesError::Validation(_) => "validation",
        HermesError::Cancelled(_) => "cancelled",
        HermesError::Timeout(_) => "timeout",
    }
}

/// Whether executing this tool can mutate the workspace or its running processes.
///
/// Upstream aliases are normalized first so `patch` counts as `patch_file`.
fn is_mutating_tool(name: &str) -> bool {
    matches!(
        hermes_tools::canonical_tool_name(name),
        "write_file"
            | "patch_file"
            | "terminal"
            | "process_manage"
            | "code_execution"
            | "skills"
            | "speak"
            | "image_generation"
            | "delegate_task"
            | TOOL_CALL_NAME
    )
}

/// Whether blanket session approval must never bypass a fresh policy evaluation.
///
/// Upstream aliases are normalized first so `execute_code`, `cronjob_manage`,
/// `skills_list`, and `skill_manage` all require per-call approval.
fn tool_name_requires_per_call_approval(tool_name: &str) -> bool {
    matches!(
        hermes_tools::canonical_tool_name(tool_name),
        "terminal"
            | "process_manage"
            | "code_execution"
            | "cronjob"
            | "memory"
            | "skills"
            | "delegate_task"
            | TOOL_CALL_NAME
    )
}

fn is_browser_evaluate_call(call: &ToolCall) -> bool {
    call.name == "browser"
        && call
            .arguments
            .get("action")
            .and_then(|value| value.as_str())
            .is_some_and(|action| action.trim().eq_ignore_ascii_case("evaluate"))
}

fn is_commandless_terminal_call(call: &ToolCall) -> bool {
    call.name == "terminal"
        && call
            .arguments
            .get("command")
            .and_then(|value| value.as_str())
            .is_none_or(|command| command.trim().is_empty())
}

/// Build a session approval regex for a `terminal` command call, returning `None`
/// for non-terminal tools and commandless/whitespace-only `terminal` calls so
/// `ApprovalEngine.session_allow` only ever matches exact `terminal` commands.
fn approval_pattern_for_call(call: &ToolCall) -> Option<String> {
    if call.name != "terminal" || is_commandless_terminal_call(call) {
        return None;
    }
    let command = call.arguments.get("command").and_then(|v| v.as_str())?;
    Some(format!("^{}$", escape_regex_literal(command)))
}

const MAX_STRUCTURED_OUTPUT_BYTES: usize = 65_536;

fn finish_subagent_callback(
    outcome: crate::delegate::SubagentOutcome,
    structured_output_requested: bool,
    secrets: &SecretScope,
) -> HermesResult<String> {
    if !outcome.ok {
        let summary = Redactor::redact_text(&outcome.summary, Some(secrets));
        return Err(HermesError::Tool(summary));
    }
    if structured_output_requested {
        let structured_output = outcome
            .structured_output
            .ok_or_else(|| HermesError::Tool("structured subagent output is missing".to_owned()))?;
        return serialize_structured_output(structured_output, secrets);
    }
    Ok(outcome.summary)
}

fn serialize_structured_output(
    mut output: serde_json::Value,
    secrets: &SecretScope,
) -> HermesResult<String> {
    redact_structured_strings(&mut output, secrets)?;
    let serialized = serde_json::to_string(&output).map_err(|_| {
        HermesError::Tool("structured subagent output could not be serialized".to_owned())
    })?;
    if serialized.len() > MAX_STRUCTURED_OUTPUT_BYTES {
        return Err(HermesError::Tool(format!(
            "structured subagent output exceeds the {MAX_STRUCTURED_OUTPUT_BYTES}-byte limit"
        )));
    }
    Ok(serialized)
}

fn redact_structured_strings(
    root: &mut serde_json::Value,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let mut stack = vec![(root, 0_usize)];
    let mut visited = 0_usize;
    while let Some((node, depth)) = stack.pop() {
        if depth > hermes_core::MAX_OUTPUT_SCHEMA_DEPTH {
            return Err(HermesError::Tool(
                "structured subagent output nesting bound exceeded".to_owned(),
            ));
        }
        visited = visited.saturating_add(1);
        if visited > hermes_core::MAX_OUTPUT_SCHEMA_NODES {
            return Err(HermesError::Tool(
                "structured subagent output node bound exceeded".to_owned(),
            ));
        }
        let next_depth = depth.saturating_add(1);
        match node {
            serde_json::Value::String(text) => {
                *text = Redactor::redact_text(text, Some(secrets));
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    push_structured_node(&mut stack, item, next_depth, visited)?;
                }
            }
            serde_json::Value::Object(map) => {
                for value in map.values_mut() {
                    push_structured_node(&mut stack, value, next_depth, visited)?;
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
    Ok(())
}

fn push_structured_node<'a>(
    stack: &mut Vec<(&'a mut serde_json::Value, usize)>,
    node: &'a mut serde_json::Value,
    depth: usize,
    visited: usize,
) -> HermesResult<()> {
    if depth > hermes_core::MAX_OUTPUT_SCHEMA_DEPTH {
        return Err(HermesError::Tool(
            "structured subagent output nesting bound exceeded".to_owned(),
        ));
    }
    if visited.saturating_add(stack.len()) >= hermes_core::MAX_OUTPUT_SCHEMA_NODES {
        return Err(HermesError::Tool(
            "structured subagent output node bound exceeded".to_owned(),
        ));
    }
    stack.push((node, depth));
    Ok(())
}

pub(crate) fn redact_json_value(root: &mut serde_json::Value, secrets: Option<&SecretScope>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            serde_json::Value::String(text) => {
                *text = Redactor::redact_text(text, secrets);
            }
            serde_json::Value::Array(items) => {
                for item in items.iter_mut() {
                    stack.push(item);
                }
            }
            serde_json::Value::Object(map) => {
                let original = std::mem::take(map);
                let mut redacted = serde_json::Map::with_capacity(original.len());
                for (key, mut value) in original {
                    if is_sensitive_json_key(&key)
                        && let serde_json::Value::String(ref mut text) = value
                        && !text.is_empty()
                    {
                        "[REDACTED]".clone_into(text);
                    }
                    redacted.insert(Redactor::redact_text(&key, secrets), value);
                }
                *map = redacted;
                for value in map.values_mut() {
                    stack.push(value);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
}

fn is_sensitive_json_key(key: &str) -> bool {
    const KEYWORDS: &[&str] = &["password", "secret", "token", "api_key", "api-key"];
    let trimmed = key.trim();
    let lower = trimmed.to_ascii_lowercase();
    KEYWORDS.iter().any(|keyword| {
        lower.strip_suffix(keyword).is_some_and(|prefix| {
            if prefix.is_empty() {
                return true;
            }
            let Some(prev) = prefix.chars().next_back() else {
                return true;
            };
            if !prev.is_alphanumeric() {
                return true;
            }
            trimmed
                .get(prefix.len()..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|next| prev.is_ascii_lowercase() && next.is_ascii_uppercase())
        })
    })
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

/// Whether a failure class already recorded by a transport matches or refines the
/// fallback class inferred from the public [`HermesError`].
fn recorded_class_matches_terminal_error(
    recorded: ProviderFailureClass,
    terminal: ProviderFailureClass,
) -> bool {
    recorded == terminal
        || (recorded == ProviderFailureClass::AuthPermanent
            && terminal == ProviderFailureClass::Auth)
        || (terminal == ProviderFailureClass::Unknown
            && matches!(
                recorded,
                ProviderFailureClass::Transport | ProviderFailureClass::Protocol
            ))
}

/// Strip oversized delegation schemas before persistence and return their paired tool error.
fn reject_oversized_delegate_schema(call: &mut ToolCall) -> Option<Message> {
    if call.name != "delegate_task" {
        return None;
    }
    let task_schemas = call
        .arguments
        .get("tasks")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|task| task.get("output_schema"));
    let mut schemas = call
        .arguments
        .get("output_schema")
        .into_iter()
        .chain(task_schemas);
    let oversized = schemas.any(|schema| match serde_json::to_vec(schema) {
        Ok(bytes) => bytes.len() > hermes_core::MAX_OUTPUT_SCHEMA_BYTES,
        Err(_) => true,
    });
    if !oversized {
        return None;
    }
    call.arguments = serde_json::json!({});
    let error = HermesError::Tool(format!(
        "delegate_task output_schema exceeds the {}-byte limit",
        hermes_core::MAX_OUTPUT_SCHEMA_BYTES
    ));
    Some(Message::tool_result(
        call.id.clone(),
        call.name.clone(),
        error.to_string(),
    ))
}

fn validate_tool_call_count(count: usize) -> HermesResult<()> {
    if count > MAX_TOOL_CALLS_PER_RESPONSE {
        return Err(HermesError::Protocol(format!(
            "provider response contained {count} tool calls, exceeding the maximum of {MAX_TOOL_CALLS_PER_RESPONSE}"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::{
        ApprovalMode, HermesConfig, HermesError, HermesHome, HermesResult, Message, Role,
        SecretScope, SessionId, TokenUsage,
    };
    use hermes_providers::types::{ChatResponse, LlmProvider, MockProvider};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, TerminalBackend};
    use hermes_tools::deferred::TOOL_CALL_NAME;
    use hermes_tools::registry::ToolRegistry;
    use hermes_tools::state_tools::DelegateTaskTool;
    use hermes_tools::trait_def::{Tool, ToolContext, ToolResult};
    use tempfile::tempdir;
    use tokio::sync::watch;

    use super::{
        AIAgent, AgentConfig, AllowAllApprovalHandler, ApprovalDecision, ApprovalHandler,
        BoundedSessionMap, MAX_APPROVED_TOOLS_PER_SESSION, MAX_TOOL_CALLS_PER_RESPONSE,
        MAX_TRACKED_APPROVAL_SESSIONS, NullTerminal, ToolCall, approval_pattern_for_call,
    };

    struct CountingTool {
        calls: Arc<AtomicUsize>,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for CountingTool {
        fn name(&self) -> &str {
            "lookup"
        }

        fn description(&self) -> &str {
            "Count invocations."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
        ) -> HermesResult<ToolResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ToolResult::ok("ok"))
        }
    }

    #[tokio::test]
    async fn run_turn_rejects_excess_tool_calls_before_execution_or_persistence() {
        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();

        let calls: Vec<ToolCall> = (0..=MAX_TOOL_CALLS_PER_RESPONSE)
            .map(|idx| ToolCall {
                id: format!("call_{idx}"),
                name: "lookup".to_owned(),
                arguments: serde_json::json!({}),
            })
            .collect();
        let provider: Arc<dyn LlmProvider> = Arc::new(MockProvider::new(vec![ChatResponse {
            message: Message::assistant("", None, calls.clone()),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        }]));
        let executed = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        let tool: Arc<dyn Tool> = Arc::new(CountingTool {
            calls: Arc::clone(&executed),
        });
        registry.register(tool);

        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Yolo;
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let secrets = Arc::new(SecretScope::in_memory());
        let approval_handler: Arc<dyn ApprovalHandler> = Arc::new(AllowAllApprovalHandler);
        let terminal: Arc<dyn TerminalBackend> = Arc::new(NullTerminal);
        let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
        let agent = AIAgent::new(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            provider,
            Arc::new(registry),
            Arc::clone(&store),
            skills,
            secrets,
            approval_handler,
            terminal,
            background,
            Vec::new(),
        )
        .unwrap();

        let session = agent.new_session("tool-cap", "cli").unwrap();
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let err = agent
            .run_turn(&session.id, "trigger burst", cancel_rx)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Protocol(_)), "{err}");
        assert_eq!(executed.load(Ordering::SeqCst), 0);
        let stored = store.load_messages(&session.id).unwrap();
        assert!(
            stored.iter().all(|message| message.role != Role::Assistant),
            "oversized assistant message must not be persisted"
        );

        let mut cancelled_messages = Vec::new();
        let cancel_err = agent
            .persist_cancelled_tool_calls(&session.id, &mut cancelled_messages, &calls)
            .unwrap_err();
        assert!(
            matches!(cancel_err, HermesError::Protocol(_)),
            "{cancel_err}"
        );
        assert_eq!(cancelled_messages.len(), 0);
    }

    #[test]
    fn approval_pattern_for_call_only_matches_exact_terminal_commands() {
        let make = |name: &str, arguments: serde_json::Value| ToolCall {
            id: "call-1".to_owned(),
            name: name.to_owned(),
            arguments,
        };
        assert_eq!(
            approval_pattern_for_call(&make(
                "terminal",
                serde_json::json!({"command": "mkdir build (1)"}),
            )),
            Some(r"^mkdir build \(1\)$".to_owned())
        );
        for call in [
            make(
                "write_file",
                serde_json::json!({"path": "a", "content": "b"}),
            ),
            make("patch_file", serde_json::json!({"path": "a"})),
            make(
                "web_fetch",
                serde_json::json!({"url": "https://example.invalid"}),
            ),
            make(
                "browser",
                serde_json::json!({"action": "navigate", "url": "https://example.invalid"}),
            ),
            make(
                "browser",
                serde_json::json!({"action": "evaluate", "expression": "1"}),
            ),
            make("terminal", serde_json::json!({"action": "status"})),
            make("terminal", serde_json::json!({"command": "   "})),
        ] {
            assert!(
                approval_pattern_for_call(&call).is_none(),
                "unexpected pattern for tool '{}'",
                call.name
            );
        }
    }

    #[test]
    fn bounded_session_map_evicts_lru_and_cleans_order_on_remove() {
        let s1 = SessionId("s1".to_owned());
        let s2 = SessionId("s2".to_owned());
        let s3 = SessionId("s3".to_owned());

        let mut map = BoundedSessionMap::new(2);
        map.insert(s1.clone(), 1_usize);
        map.insert(s2.clone(), 2_usize);
        // Touch s1 so s2 becomes the least-recently-used entry.
        assert_eq!(map.get_mut(&s1).copied(), Some(1));
        map.insert(s3.clone(), 3_usize);

        assert!(map.get_mut(&s2).is_none());
        assert_eq!(map.get_mut(&s1).copied(), Some(1));
        assert_eq!(map.get_mut(&s3).copied(), Some(3));
        assert_eq!(map.entries.len(), 2);
        assert_eq!(map.order.len(), 2);

        map.remove(&s1);
        assert!(map.get_mut(&s1).is_none());
        assert_eq!(map.entries.len(), 1);
        assert_eq!(map.order.len(), 1);
        assert!(!map.order.contains(&s1));

        map.remove(&s3);
        assert_eq!(map.entries.len(), 0);
        assert_eq!(map.order.len(), 0);

        let mut zero = BoundedSessionMap::new(0);
        zero.insert(s1, 9_usize);
        assert_eq!(zero.entries.len(), 0);
        assert_eq!(zero.order.len(), 0);
    }

    #[test]
    fn session_approval_caches_enforce_caps_and_evict_cleanly() {
        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();

        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Smart;
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = AIAgent::new_scripted(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            store,
            Vec::new(),
        )
        .unwrap();

        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            arguments: serde_json::json!({"command": "custom_unrecognized_cmd"}),
        };
        let s0 = SessionId("s-0".to_owned());
        let s1 = SessionId("s-1".to_owned());
        let latest = SessionId(format!("s-{MAX_TRACKED_APPROVAL_SESSIONS}"));

        // Evaluating a session without overrides must not allocate a cache entry.
        assert!(matches!(
            agent.evaluate_tool_for_session(&s0, &call),
            ApprovalDecision::RequireApproval { .. }
        ));
        assert_eq!(agent.session_approvals.lock().unwrap().entries.len(), 0);

        for idx in 0..=MAX_TRACKED_APPROVAL_SESSIONS {
            agent
                .approve_pattern_for_session(
                    &SessionId(format!("s-{idx}")),
                    "^custom_unrecognized_cmd$".to_owned(),
                )
                .unwrap();
        }
        assert!(matches!(
            agent.evaluate_tool_for_session(&s0, &call),
            ApprovalDecision::RequireApproval { .. }
        ));
        assert_eq!(
            agent.evaluate_tool_for_session(&latest, &call),
            ApprovalDecision::Allow
        );
        {
            let guard = agent.session_approvals.lock().unwrap();
            assert_eq!(guard.entries.len(), MAX_TRACKED_APPROVAL_SESSIONS);
            assert_eq!(guard.order.len(), MAX_TRACKED_APPROVAL_SESSIONS);
        }

        // An invalid regex in a new session must not evict an existing session.
        assert!(
            agent
                .approve_pattern_for_session(&SessionId("bad".to_owned()), "[".to_owned())
                .is_err()
        );
        assert!(
            agent
                .session_approvals
                .lock()
                .unwrap()
                .entries
                .contains_key(&s1)
        );

        // Per-session tool approvals cap at MAX_APPROVED_TOOLS_PER_SESSION (fail-closed).
        for idx in 0..MAX_APPROVED_TOOLS_PER_SESSION {
            agent.approve_tool_for_session(&latest, &format!("tool-{idx}"));
        }
        let overflow_tool = format!("tool-{MAX_APPROVED_TOOLS_PER_SESSION}");
        agent.approve_tool_for_session(&latest, &overflow_tool);
        agent.approve_tool_for_session(&latest, "tool-0");
        assert!(agent.tool_is_session_approved(&latest, "tool-0"));
        assert!(!agent.tool_is_session_approved(&latest, &overflow_tool));

        // Explicit eviction clears both entries and ordering metadata from both caches.
        agent.evict_session_state(&latest);
        assert!(!agent.tool_is_session_approved(&latest, "tool-0"));
        {
            let approvals = agent.session_approvals.lock().unwrap();
            assert_eq!(approvals.entries.len(), MAX_TRACKED_APPROVAL_SESSIONS - 1);
            assert_eq!(approvals.order.len(), MAX_TRACKED_APPROVAL_SESSIONS - 1);
            assert!(!approvals.order.contains(&latest));
        }
        {
            let tools = agent.session_approved_tools.lock().unwrap();
            assert_eq!(tools.entries.len(), 0);
            assert_eq!(tools.order.len(), 0);
        }

        // Per-session tool cache also evicts oldest session beyond MAX_TRACKED_APPROVAL_SESSIONS.
        for idx in 0..=MAX_TRACKED_APPROVAL_SESSIONS {
            agent.approve_tool_for_session(&SessionId(format!("t-{idx}")), "write_file");
        }
        assert!(!agent.tool_is_session_approved(&SessionId("t-0".to_owned()), "write_file"));
        assert!(agent.tool_is_session_approved(
            &SessionId(format!("t-{MAX_TRACKED_APPROVAL_SESSIONS}")),
            "write_file"
        ));
        let tools = agent.session_approved_tools.lock().unwrap();
        assert_eq!(tools.entries.len(), MAX_TRACKED_APPROVAL_SESSIONS);
        assert_eq!(tools.order.len(), MAX_TRACKED_APPROVAL_SESSIONS);
    }

    #[test]
    fn process_manage_requires_per_call_approval() {
        assert!(super::tool_name_requires_per_call_approval(
            "process_manage"
        ));
        assert!(super::tool_name_requires_per_call_approval("terminal"));
    }

    #[test]
    fn upstream_aliases_require_per_call_approval_and_canonicalize() {
        for alias in [
            "execute_code",
            "cronjob_manage",
            "skills_list",
            "skill_manage",
        ] {
            assert!(
                super::tool_name_requires_per_call_approval(alias),
                "alias={alias}"
            );
        }
        assert!(!super::tool_name_requires_per_call_approval("read_file"));
        assert!(!super::tool_name_requires_per_call_approval("web_fetch"));

        // Checkpointing treats alias calls as mutations of their canonical tool.
        assert!(super::is_mutating_tool("patch"));
        assert!(super::is_mutating_tool("execute_code"));
        assert!(super::is_mutating_tool("image_generate"));
        assert!(!super::is_mutating_tool("todo_list"));
        assert!(!super::is_mutating_tool("web_extract"));
    }

    fn scripted_agent(config: HermesConfig) -> AIAgent {
        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        AIAgent::new_scripted(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            Arc::new(StateStore::open_in_memory().unwrap()),
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn session_tool_approvals_share_one_canonical_entry_for_aliases() {
        let agent = scripted_agent(HermesConfig::default());
        let session = SessionId("alias-session".to_owned());
        agent.approve_tool_for_session(&session, "patch");
        assert!(agent.tool_is_session_approved(&session, "patch"));
        assert!(agent.tool_is_session_approved(&session, "patch_file"));
        agent.approve_tool_for_session(&session, "patch_file");
        {
            let tools = agent.session_approved_tools.lock().unwrap();
            let names = tools.entries.get(&session).unwrap();
            assert_eq!(names.len(), 1);
            assert!(names.contains("patch_file"));
        }
    }

    #[test]
    fn evaluate_tool_for_session_screens_aliases_under_canonical_names() {
        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Safe;
        let agent = scripted_agent(config);

        // A malformed `code_execution` call is high risk and denied in Safe
        // mode; the raw alias name would be unrecognized (medium risk) and
        // only prompt for approval.
        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "execute_code".to_owned(),
            arguments: serde_json::json!({}),
        };
        let session = SessionId("alias-eval".to_owned());
        assert!(matches!(
            agent.evaluate_tool_for_session(&session, &call),
            ApprovalDecision::Deny { .. }
        ));
    }

    struct NamedStubTool(&'static str);

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for NamedStubTool {
        fn name(&self) -> &str {
            self.0
        }

        fn description(&self) -> &str {
            "Named stub tool."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
        ) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("ok"))
        }
    }

    fn agent_with_tools(
        config: HermesConfig,
        registry: super::ToolRegistry,
        responses: Vec<ChatResponse>,
    ) -> (AIAgent, tempfile::TempDir) {
        let dir = tempdir().unwrap();
        let home = HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let background = Arc::new(super::BackgroundProcessRegistry::new(&workspace));
        let skills = Arc::new(super::SkillManager::new(&home, Vec::new()));
        let agent = AIAgent::new(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace,
                home,
            },
            Arc::new(MockProvider::new(responses)),
            Arc::new(registry),
            Arc::new(StateStore::open_in_memory().unwrap()),
            skills,
            Arc::new(super::SecretScope::in_memory()),
            Arc::new(AllowAllApprovalHandler),
            Arc::new(NullTerminal),
            background,
            Vec::new(),
        )
        .unwrap();
        (agent, dir)
    }

    fn structured_schema() -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "required": ["payload"],
            "properties": {
                "payload": {"type": "string"},
                "nested": {
                    "type": "object",
                    "properties": {"secret": {"type": "string"}},
                    "additionalProperties": false
                }
            },
            "additionalProperties": false
        })
    }

    fn delegation_agent(
        responses: Vec<ChatResponse>,
    ) -> (AIAgent, tempfile::TempDir, hermes_core::SessionMetadata) {
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(DelegateTaskTool::new()));
        let (agent, dir) = agent_with_tools(HermesConfig::default(), registry, responses);
        let parent = agent.new_session("Delegation callback", "cli").unwrap();
        (agent, dir, parent)
    }

    async fn execute_delegate_tool(
        agent: &AIAgent,
        session_id: &SessionId,
        args: serde_json::Value,
    ) -> HermesResult<ToolResult> {
        let call = ToolCall {
            id: "delegate-callback-test".to_owned(),
            name: "delegate_task".to_owned(),
            arguments: args,
        };
        let (_cancel_tx, cancel) = watch::channel(false);
        let mut attempted = false;
        let mut checkpoint = None;
        let mut state = super::TurnCheckpointState {
            turn: 1,
            attempted: &mut attempted,
            checkpoint: &mut checkpoint,
        };
        agent
            .run_registered_tool(session_id, &call, 0, 2, &cancel, &mut state)
            .await
    }

    #[tokio::test]
    async fn oversized_delegate_schema_is_rejected_before_arguments_are_persisted() {
        let oversized = "x".repeat(hermes_core::MAX_OUTPUT_SCHEMA_BYTES + 1);
        let call = ToolCall {
            id: "oversized-schema".to_owned(),
            name: "delegate_task".to_owned(),
            arguments: serde_json::json!({
                "task": "do not persist this schema",
                "output_schema": {"description": oversized}
            }),
        };
        let tool_response = ChatResponse {
            message: Message::assistant("", None, vec![call]),
            ..stop_response()
        };
        let (agent, _dir, parent) = delegation_agent(vec![tool_response, stop_response()]);
        let outcome = agent
            .run_turn(&parent.id, "delegate", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(outcome.final_response, "done");

        let stored = agent.store.load_messages(&parent.id).unwrap();
        assert_eq!(stored.len(), 5);
        assert_eq!(stored[2].tool_calls[0].arguments, serde_json::json!({}));
        assert_eq!(stored[3].role, Role::Tool);
        assert!(stored[3].content.contains("tool error:"));
        assert!(stored[3].content.contains("16384-byte limit"));
    }

    #[tokio::test]
    async fn delegate_single_fails_closed_when_child_outcome_is_not_ok() {
        let (agent, _dir, parent) = delegation_agent(vec![stop_text_response(r#"{"payload":1}"#)]);
        let error = execute_delegate_tool(
            &agent,
            &parent.id,
            serde_json::json!({"task": "invalid child", "output_schema": structured_schema()}),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        assert!(error.to_string().contains("type"), "{error}");
    }

    #[tokio::test]
    async fn delegate_batch_marks_failed_outcomes_without_incrementing_succeeded() {
        let (agent, _dir, parent) = delegation_agent(vec![
            stop_text_response(r#"{"payload":1}"#),
            stop_text_response(r#"{"payload":2}"#),
        ]);
        let schema = structured_schema();
        let result = execute_delegate_tool(
            &agent,
            &parent.id,
            serde_json::json!({"tasks": [
                {"task": "first", "output_schema": schema.clone()},
                {"task": "second", "output_schema": schema}
            ]}),
        )
        .await
        .unwrap();
        assert_eq!(result.metadata["succeeded"], 0);
        assert_eq!(result.metadata["failed"], 2);
        let results = result.metadata["results"].as_array().unwrap();
        assert_eq!(results.len(), 2);
        for item in results {
            assert_eq!(item["ok"], false);
            assert!(item["error"].is_string());
            assert!(item.get("result").is_none());
        }
    }

    #[tokio::test]
    async fn delegate_returns_large_structured_json_intact_and_redacted() {
        let payload = "x".repeat(5_000);
        let secret = "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890";
        let raw = serde_json::json!({
            "payload": payload,
            "nested": {"secret": secret}
        })
        .to_string();
        let (agent, _dir, parent) = delegation_agent(vec![stop_text_response(&raw)]);
        let result = execute_delegate_tool(
            &agent,
            &parent.id,
            serde_json::json!({"task": "large valid child", "output_schema": structured_schema()}),
        )
        .await
        .unwrap();
        let structured_output = &result.metadata["structured_output"];
        assert!(structured_output.is_object());
        assert_eq!(structured_output["payload"].as_str().unwrap().len(), 5_000);
        assert_eq!(structured_output["nested"]["secret"], "[REDACTED]");
        assert!(!structured_output.to_string().contains(secret));
        let parsed: serde_json::Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(parsed, result.metadata);
        assert!(!result.output.contains(secret));
        let result_text = result.metadata["result"].as_str().unwrap();
        assert!(result_text.len() > 4_000);
        assert!(!result_text.contains("chars truncated"));
        assert!(!result_text.contains(secret));
    }

    #[tokio::test]
    async fn delegate_rejects_structured_output_over_64_kib() {
        let raw = serde_json::json!({
            "payload": "x".repeat(super::MAX_STRUCTURED_OUTPUT_BYTES + 1)
        })
        .to_string();
        let (agent, _dir, parent) = delegation_agent(vec![stop_text_response(&raw)]);
        let error = execute_delegate_tool(
            &agent,
            &parent.id,
            serde_json::json!({"task": "oversized child", "output_schema": structured_schema()}),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        assert!(error.to_string().contains("65536-byte limit"), "{error}");
    }

    #[test]
    fn failed_callback_outcome_is_redacted_before_becoming_tool_error() {
        let secret = "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890";
        let outcome = crate::delegate::SubagentOutcome {
            child_session_id: SessionId("failed-child".to_owned()),
            summary: format!("child failed with {secret}"),
            usage: TokenUsage::default(),
            ok: false,
            structured_output: None,
        };
        let error =
            super::finish_subagent_callback(outcome, false, &SecretScope::in_memory()).unwrap_err();
        assert!(matches!(error, HermesError::Tool(_)), "{error}");
        assert!(!error.to_string().contains(secret));
        assert!(error.to_string().contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn direct_alias_registration_uses_registry_policy_name() {
        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Safe;

        // Direct registration of `todo_list` must stay Medium risk (not downgraded
        // to builtin `todo` Low risk), and direct `patch` must not grant session
        // approval to `patch_file`.
        let mut direct_registry = super::ToolRegistry::new();
        direct_registry.register(Arc::new(NamedStubTool("todo_list")));
        direct_registry.register(Arc::new(NamedStubTool("patch")));
        direct_registry.register(Arc::new(NamedStubTool("patch_file")));
        let (direct_agent, _dir_direct) = agent_with_tools(config.clone(), direct_registry, vec![]);
        let session = SessionId("direct-alias".to_owned());
        assert_eq!(direct_agent.tools.policy_name("todo_list"), "todo_list");
        let todo_call = ToolCall {
            id: "c1".to_owned(),
            name: "todo_list".to_owned(),
            arguments: serde_json::json!({}),
        };
        assert!(matches!(
            direct_agent.evaluate_tool_for_session(&session, &todo_call),
            ApprovalDecision::RequireApproval {
                risk: super::RiskLevel::Medium,
                ..
            }
        ));
        direct_agent.approve_tool_for_session(&session, "patch");
        assert!(direct_agent.tool_is_session_approved(&session, "patch"));
        assert!(!direct_agent.tool_is_session_approved(&session, "patch_file"));

        // When only `patch_file` and `todo` are registered, aliases map to them,
        // and `ApprovalRequested.tool` displays the resolved canonical name.
        let mut alias_registry = super::ToolRegistry::new();
        alias_registry.register(Arc::new(NamedStubTool("patch_file")));
        alias_registry.register(Arc::new(NamedStubTool("todo")));
        alias_registry.register(Arc::new(NamedStubTool("skills")));
        let (alias_agent, _dir_alias) = agent_with_tools(
            config,
            alias_registry,
            vec![
                ChatResponse {
                    message: Message::assistant(
                        "",
                        None,
                        vec![ToolCall {
                            id: "call-alias".to_owned(),
                            name: "skills_list".to_owned(),
                            arguments: serde_json::json!({}),
                        }],
                    ),
                    usage: TokenUsage::default(),
                    finish_reason: "tool_calls".to_owned(),
                    model: "mock-model".to_owned(),
                },
                ChatResponse {
                    message: Message::assistant("done", None, Vec::new()),
                    usage: TokenUsage::default(),
                    finish_reason: "stop".to_owned(),
                    model: "mock-model".to_owned(),
                },
            ],
        );
        let alias_session = SessionId("canonical-alias".to_owned());
        assert_eq!(alias_agent.tools.policy_name("patch"), "patch_file");
        alias_agent.approve_tool_for_session(&alias_session, "patch");
        assert!(alias_agent.tool_is_session_approved(&alias_session, "patch_file"));

        let live_session = alias_agent.new_session("alias-event", "cli").unwrap();
        let mut receiver = alias_agent.subscribe_session(live_session.id.clone());
        let _ = alias_agent
            .run_turn(&live_session.id, "list skills", watch::channel(false).1)
            .await
            .unwrap();
        let mut requested_tool = None;
        let mut started_name = None;
        while let Ok(event) = receiver.try_recv() {
            match event {
                super::AgentEvent::ApprovalRequested { tool, .. } => requested_tool = Some(tool),
                super::AgentEvent::ToolStarted { name, .. } => started_name = Some(name),
                _ => {}
            }
        }
        assert_eq!(requested_tool.as_deref(), Some("skills"));
        assert_eq!(started_name.as_deref(), Some("skills_list"));
    }

    struct SessionApprovingHandler {
        requests: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl ApprovalHandler for SessionApprovingHandler {
        async fn request_approval(
            &self,
            _request: super::ApprovalRequest,
        ) -> HermesResult<super::ApprovalChoice> {
            self.requests.fetch_add(1, Ordering::SeqCst);
            Ok(super::ApprovalChoice::ApproveSession)
        }
    }

    struct NamedCountingTool {
        name: &'static str,
        calls: Arc<AtomicUsize>,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for NamedCountingTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "Count named invocations."
        }

        fn toolset(&self) -> &str {
            "test"
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "additionalProperties": true})
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
        ) -> HermesResult<ToolResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(ToolResult::ok("ok"))
        }
    }

    struct MutatingSummaryProvider {
        store: Arc<StateStore>,
        session_id: SessionId,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl LlmProvider for MutatingSummaryProvider {
        fn name(&self) -> &str {
            "mutating-summary"
        }

        async fn complete(
            &self,
            _request: &hermes_providers::types::ChatRequest,
            _stream_tx: Option<hermes_providers::types::ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            self.store
                .append_message(&self.session_id, &Message::user("concurrent"))?;
            Ok(ChatResponse {
                message: Message::assistant("summary", None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: "mock-model".to_owned(),
            })
        }
    }

    fn tool_call_response(id: &str, name: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    arguments: serde_json::json!({}),
                }],
            ),
            usage: TokenUsage::default(),
            finish_reason: "tool_calls".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn stop_response() -> ChatResponse {
        ChatResponse {
            message: Message::assistant("done", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "mock-model".to_owned(),
        }
    }

    fn stop_text_response(text: impl Into<String>) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(text, None, Vec::new()),
            ..stop_response()
        }
    }

    #[tokio::test]
    async fn tool_call_requires_per_call_approval_and_is_mutating() {
        assert!(super::tool_name_requires_per_call_approval(TOOL_CALL_NAME));
        assert!(super::is_mutating_tool(TOOL_CALL_NAME));

        let dir = tempdir().unwrap();
        let home_root = dir.path().join("home");
        let home = HermesHome::new(home_root.clone(), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("a.txt"), "v1").unwrap();

        let invocations = Arc::new(AtomicUsize::new(0));
        let approvals = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(NamedCountingTool {
            name: TOOL_CALL_NAME,
            calls: Arc::clone(&invocations),
        }));
        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Smart;
        let checkpoints = Arc::new(super::CheckpointManager::new(home_root, 10).unwrap());
        let agent = AIAgent::new(
            AgentConfig {
                config,
                context_window: 32_768,
                workspace_root: workspace.clone(),
                home,
            },
            Arc::new(MockProvider::new(vec![
                tool_call_response("tc-1", TOOL_CALL_NAME),
                stop_response(),
                tool_call_response("tc-2", TOOL_CALL_NAME),
                stop_response(),
            ])),
            Arc::new(registry),
            Arc::new(StateStore::open_in_memory().unwrap()),
            Arc::new(super::SkillManager::new(
                &HermesHome::new(dir.path().join("home"), "default").unwrap(),
                Vec::new(),
            )),
            Arc::new(super::SecretScope::in_memory()),
            Arc::new(SessionApprovingHandler {
                requests: Arc::clone(&approvals),
            }),
            Arc::new(NullTerminal),
            Arc::new(super::BackgroundProcessRegistry::new(&workspace)),
            Vec::new(),
        )
        .unwrap()
        .with_checkpoints(Arc::clone(&checkpoints));

        let session = agent.new_session("tool-call-guard", "cli").unwrap();
        agent
            .run_turn(&session.id, "first", watch::channel(false).1)
            .await
            .unwrap();
        assert!(!agent.tool_is_session_approved(&session.id, TOOL_CALL_NAME));
        agent
            .run_turn(&session.id, "second", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(approvals.load(Ordering::SeqCst), 2);
        assert_eq!(invocations.load(Ordering::SeqCst), 2);
        assert!(!agent.tool_is_session_approved(&session.id, TOOL_CALL_NAME));

        let git_ok = std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|out| out.status.success());
        if git_ok {
            let listed = checkpoints
                .list(&workspace, session.id.as_str())
                .await
                .unwrap();
            assert_eq!(listed.len(), 1);
        }
    }

    #[tokio::test]
    async fn with_plan_mode_enforces_read_only_and_toggles_live() {
        let write_calls = Arc::new(AtomicUsize::new(0));
        let tool_call_calls = Arc::new(AtomicUsize::new(0));
        let read_calls = Arc::new(AtomicUsize::new(0));
        let mut registry = ToolRegistry::new();
        registry.register(Arc::new(NamedCountingTool {
            name: "write_file",
            calls: Arc::clone(&write_calls),
        }));
        registry.register(Arc::new(NamedCountingTool {
            name: TOOL_CALL_NAME,
            calls: Arc::clone(&tool_call_calls),
        }));
        registry.register(Arc::new(NamedCountingTool {
            name: "read_file",
            calls: Arc::clone(&read_calls),
        }));
        let mut config = HermesConfig::default();
        config.approval.mode = ApprovalMode::Yolo;
        let (base_agent, _dir) = agent_with_tools(
            config,
            registry,
            vec![
                tool_call_response("p-1", "write_file"),
                tool_call_response("p-2", TOOL_CALL_NAME),
                tool_call_response("p-3", "read_file"),
                stop_response(),
                tool_call_response("p-4", "write_file"),
                stop_response(),
                tool_call_response("p-5", "write_file"),
                stop_response(),
            ],
        );

        assert!(base_agent.plan_mode().is_none());
        assert!(!base_agent.plan_mode_enabled());
        assert_eq!(base_agent.interceptor_count(), 0);
        assert!(matches!(
            base_agent.set_plan_mode_enabled(true),
            Err(HermesError::Validation(_))
        ));

        let mode = Arc::new(super::PlanMode {
            enabled: true,
            ..super::PlanMode::default()
        });
        let agent = base_agent
            .with_plan_mode(Arc::clone(&mode))
            .with_plan_mode(Arc::clone(&mode));
        assert!(agent.plan_mode().is_some());
        assert!(agent.plan_mode_enabled());
        assert_eq!(agent.interceptor_count(), 1);

        let session = agent.new_session("plan-mode", "cli").unwrap();
        agent
            .run_turn(&session.id, "inspect", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(write_calls.load(Ordering::SeqCst), 0);
        assert_eq!(tool_call_calls.load(Ordering::SeqCst), 0);
        assert_eq!(read_calls.load(Ordering::SeqCst), 1);

        let cloned = agent.clone();
        cloned.set_plan_mode_enabled(false).unwrap();
        assert!(!agent.plan_mode_enabled());
        agent
            .run_turn(&session.id, "edit", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(write_calls.load(Ordering::SeqCst), 1);

        agent.set_plan_mode_enabled(true).unwrap();
        assert!(cloned.plan_mode_enabled());
        agent
            .run_turn(&session.id, "blocked again", watch::channel(false).1)
            .await
            .unwrap();
        assert_eq!(write_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn compact_session_rejects_active_turn_cancelled_and_missing_session_and_compacts_long_history()
     {
        let mut config = HermesConfig::default();
        config.compression.enabled = false;
        config.compression.keep_recent_turns = 1;
        let agent = scripted_agent(config);

        assert!(matches!(
            agent
                .compact_session(&SessionId("missing".to_owned()), watch::channel(false).1)
                .await,
            Err(HermesError::NotFound(_))
        ));

        let session = agent.new_session("compact-test", "cli").unwrap();
        let system_prompt = agent.store.load_messages(&session.id).unwrap()[0].clone();

        {
            let _turn =
                super::SessionTurnGuard::acquire(&agent.session_activity, vec![session.id.clone()])
                    .unwrap();
            assert!(matches!(
                agent
                    .compact_session(&session.id, watch::channel(false).1)
                    .await,
                Err(HermesError::Conflict(_))
            ));
        }
        {
            let _rollback =
                super::SessionRollbackGuard::acquire(&agent.session_activity, &session.id).unwrap();
            assert!(matches!(
                agent
                    .compact_session(&session.id, watch::channel(false).1)
                    .await,
                Err(HermesError::Conflict(_))
            ));
        }

        let cancelled = agent
            .compact_session(&session.id, watch::channel(true).1)
            .await
            .unwrap_err();
        assert!(matches!(cancelled, HermesError::Cancelled(_)));
        assert!(
            cancelled
                .to_string()
                .contains("compaction cancelled before start")
        );

        let mut events = agent.subscribe_session(session.id.clone());
        agent
            .store
            .append_message(&session.id, &Message::user("only one turn"))
            .unwrap();
        let before_short = agent.store.load_messages(&session.id).unwrap();
        let short = agent
            .compact_session(&session.id, watch::channel(false).1)
            .await
            .unwrap();
        assert!(!short.compressed);
        assert_eq!(
            agent.store.load_messages(&session.id).unwrap(),
            before_short
        );
        assert!(events.try_recv().is_err());

        for idx in 1..=3 {
            agent
                .store
                .append_message(
                    &session.id,
                    &Message::assistant(format!("a-{idx}"), None, Vec::new()),
                )
                .unwrap();
            agent
                .store
                .append_message(&session.id, &Message::user(format!("u-{idx}")))
                .unwrap();
        }
        let outcome = agent
            .compact_session(&session.id, watch::channel(false).1)
            .await
            .unwrap();
        assert!(outcome.compressed);
        assert!(outcome.after_messages < outcome.before_messages);
        assert_eq!(outcome.messages[0], system_prompt);
        assert_eq!(
            agent.store.load_messages(&session.id).unwrap(),
            outcome.messages
        );
        assert!(matches!(
            events.try_recv(),
            Ok(super::AgentEvent::ContextCompressed {
                before_messages,
                after_messages,
            }) if before_messages == outcome.before_messages
                && after_messages == outcome.after_messages
        ));

        // Concurrent mutation during provider compaction fails CAS with `Conflict`.
        for idx in 4..=6 {
            agent
                .store
                .append_message(
                    &session.id,
                    &Message::assistant(format!("a-{idx}"), None, Vec::new()),
                )
                .unwrap();
            agent
                .store
                .append_message(&session.id, &Message::user(format!("u-{idx}")))
                .unwrap();
        }
        let racing = agent.clone().with_compression_provider(
            Arc::new(MutatingSummaryProvider {
                store: Arc::clone(&agent.store),
                session_id: session.id.clone(),
            }),
            "mock-model",
        );
        let conflict = racing
            .compact_session(&session.id, watch::channel(false).1)
            .await
            .unwrap_err();
        assert!(matches!(conflict, HermesError::Conflict(_)));
        assert!(
            conflict
                .to_string()
                .contains("session transcript changed during compaction")
        );
    }

    struct TaggedStubTool {
        name: &'static str,
        toolset: &'static str,
    }

    #[allow(clippy::unnecessary_literal_bound)]
    #[async_trait::async_trait]
    impl Tool for TaggedStubTool {
        fn name(&self) -> &str {
            self.name
        }

        fn description(&self) -> &str {
            "Stub tool with explicit toolset."
        }

        fn toolset(&self) -> &str {
            self.toolset
        }

        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object"})
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _ctx: &ToolContext,
        ) -> HermesResult<ToolResult> {
            Ok(ToolResult::ok("ok"))
        }
    }

    #[test]
    fn toolset_catalog_and_skills_catalog_return_live_filtered_entries_without_paths() {
        let mut registry = ToolRegistry::new();
        for (name, toolset) in [
            ("read_file", "filesystem"),
            ("write_file", "filesystem"),
            ("web_search", "web"),
            ("terminal", "terminal"),
        ] {
            registry.register(Arc::new(TaggedStubTool { name, toolset }));
        }
        let mut config = HermesConfig::default();
        config.toolsets.enabled = vec!["fs".to_owned(), "web".to_owned(), "terminal".to_owned()];
        config.toolsets.disabled = vec!["terminal".to_owned()];
        let (agent, _dir) = agent_with_tools(config, registry, Vec::new());
        assert_eq!(
            agent.toolset_catalog(),
            vec![
                (
                    "filesystem".to_owned(),
                    vec!["read_file".to_owned(), "write_file".to_owned()],
                ),
                ("web".to_owned(), vec!["web_search".to_owned()]),
            ]
        );

        let mut disabled_fs_registry = ToolRegistry::new();
        disabled_fs_registry.register(Arc::new(TaggedStubTool {
            name: "read_file",
            toolset: "filesystem",
        }));
        let mut disabled_cfg = HermesConfig::default();
        disabled_cfg.toolsets.disabled = vec!["file".to_owned()];
        let (disabled_agent, _dir2) =
            agent_with_tools(disabled_cfg, disabled_fs_registry, Vec::new());
        assert_eq!(disabled_agent.toolset_catalog().len(), 0);

        let skills_root = agent.agent_config().home.skills_dir();
        let beta_dir = skills_root.join("beta-skill");
        let alpha_dir = skills_root.join("alpha-skill");
        std::fs::create_dir_all(&beta_dir).unwrap();
        std::fs::create_dir_all(&alpha_dir).unwrap();
        std::fs::write(
            beta_dir.join("SKILL.md"),
            "---\nname: beta-skill\ndescription: Beta helper\ncategory: ops\n---\nSECRET_BODY_ONLY\n",
        )
        .unwrap();
        std::fs::write(
            alpha_dir.join("SKILL.md"),
            "---\nname: alpha-skill\ndescription: Alpha helper\n---\nANOTHER_BODY\n",
        )
        .unwrap();

        let catalog = agent.skills_catalog().unwrap();
        assert_eq!(
            catalog,
            vec![
                ("alpha-skill".to_owned(), "Alpha helper".to_owned(), None,),
                (
                    "beta-skill".to_owned(),
                    "Beta helper".to_owned(),
                    Some("ops".to_owned()),
                ),
            ]
        );
        let root_str = skills_root.display().to_string();
        for (name, description, category) in &catalog {
            assert!(!name.contains(&root_str));
            assert!(!description.contains(&root_str));
            assert!(!description.contains("SKILL.md"));
            assert!(!description.contains("SECRET_BODY_ONLY"));
            if let Some(cat) = category {
                assert!(!cat.contains(&root_str));
            }
        }
    }
}
