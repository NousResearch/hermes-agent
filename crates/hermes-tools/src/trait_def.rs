//! Shared tool contracts, execution context, and result types.
//!
//! Every concrete tool implements [`Tool`] and receives a [`ToolContext`] that
//! carries the confined workspace, approval policy, persistent state, skills,
//! terminal backend, secret scope, and delegation limits for one agent turn.

#![forbid(unsafe_code)]

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;

use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope, SessionId};
use hermes_security::{ApprovalEngine, PathPolicy};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, TerminalBackend};

/// Errors raised while validating or executing a tool.
///
/// Every variant converts into [`HermesError::Tool`] through the
/// [`From<ToolError>`] implementation so callers observe one stable error
/// category regardless of which tool rejected the invocation.
#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    /// The tool name is not present in the registry.
    #[error("unknown tool: {0}")]
    UnknownTool(String),

    /// The JSON arguments are missing a required field or use an invalid type
    /// or value.
    #[error("invalid tool arguments: {0}")]
    InvalidArguments(String),

    /// The approval engine or another security boundary refused the call.
    #[error("tool invocation denied: {0}")]
    Denied(String),

    /// The tool failed while performing an otherwise valid operation.
    #[error("tool execution failed: {0}")]
    Execution(String),
}

impl From<ToolError> for HermesError {
    fn from(value: ToolError) -> Self {
        Self::Tool(value.to_string())
    }
}

/// Asynchronous callback used by delegation tools to start and await a
/// subagent, receiving the delegated prompt, a short task label, and a shared
/// optional JSON Schema enforced against the child turn's final response.
pub type SubagentCallback = Arc<
    dyn Fn(
            String,
            String,
            Option<Arc<serde_json::Value>>,
        ) -> Pin<Box<dyn Future<Output = HermesResult<String>> + Send>>
        + Send
        + Sync,
>;

/// Everything a tool may need while executing inside one session.
///
/// The context intentionally owns shared handles ([`Arc`]) so it can be borrowed
/// across concurrent tool calls without cloning the underlying state stores.
pub struct ToolContext {
    /// Canonical workspace root used as the default directory for tools.
    pub workspace_root: PathBuf,
    /// Authoritative profile-scoped Hermes home for this session.
    ///
    /// Filesystem tools use this root, plus its base home and sibling profiles,
    /// for file-safety checks so credential stores cannot be reached through a
    /// workspace or environment-derived path.
    pub hermes_home: HermesHome,
    /// Fail-closed confinement policy for every filesystem read and write.
    pub path_policy: PathPolicy,
    /// Command and tool approval policy for this session.
    pub approval: ApprovalEngine,
    /// Persistent session, memory, and scheduler state.
    pub store: Arc<StateStore>,
    /// Catalog and lifecycle manager for reusable skills.
    pub skills: Arc<SkillManager>,
    /// Foreground command execution backend.
    pub terminal: Arc<dyn TerminalBackend>,
    /// Registry managing long-running background commands.
    pub bg_processes: Arc<BackgroundProcessRegistry>,
    /// Identifier of the session that owns the current turn.
    pub session_id: SessionId,
    /// Authoritative upstream call identifier, never read from model arguments.
    pub call_id: Option<String>,
    /// Secret scope used for redaction and explicit secret lookup.
    pub secrets: Arc<SecretScope>,
    /// Current delegation nesting depth (zero for the root agent).
    pub delegation_depth: usize,
    /// Maximum delegation nesting depth permitted for this run.
    pub max_delegation_depth: usize,
    /// Optional callback for spawning delegated subagents.
    pub subagent_runner: Option<SubagentCallback>,
}

/// Operator-facing summary and deferred grant for one prepared invocation.
pub struct PreparedApproval {
    /// Structured fields resolved before the operator reviews the invocation.
    pub summary_fields: serde_json::Map<String, serde_json::Value>,
    /// Grant issuer whose implementation revokes unconsumed grants on drop.
    pub grant: Box<dyn ApprovalGrantHandle>,
}

impl std::fmt::Debug for PreparedApproval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedApproval")
            .field("summary_fields", &self.summary_fields)
            .field("grant", &"<ApprovalGrantHandle>")
            .finish()
    }
}

/// Deferred one-shot approval issuance for a prepared tool invocation.
///
/// Implementations must revoke any issued but unconsumed grant when dropped.
pub trait ApprovalGrantHandle: Send + Sync {
    /// Deliver the bound grant immediately before approved execution.
    fn issue(&self) -> HermesResult<()>;
}

/// Normalized result returned by every tool implementation.
///
/// A tool may report a domain-level failure with [`ToolResult::err`] while still
/// returning `Ok` from [`Tool::execute`]; transport and validation failures use
/// the surrounding [`HermesResult`] instead.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolResult {
    /// Human- or model-readable output, already bounded by the tool.
    pub output: String,
    /// Whether the output represents a failed operation.
    pub is_error: bool,
    /// Structured details for UIs, telemetry, and follow-up tools.
    pub metadata: serde_json::Value,
}

impl ToolResult {
    /// Build a successful result with null metadata.
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: false,
            metadata: serde_json::Value::Null,
        }
    }

    /// Build a failed result with null metadata.
    pub fn err(output: impl Into<String>) -> Self {
        Self {
            output: output.into(),
            is_error: true,
            metadata: serde_json::Value::Null,
        }
    }
}

/// Object-safe asynchronous contract implemented by every Hermes tool.
#[async_trait::async_trait]
pub trait Tool: Send + Sync {
    /// Stable name used by the model and the registry.
    fn name(&self) -> &str;

    /// Concise description shown in tool definitions.
    fn description(&self) -> &str;

    /// Logical toolset used by [`crate::registry::ToolRegistry::filtered`].
    fn toolset(&self) -> &str;

    /// JSON Schema describing the accepted argument object.
    fn parameters_schema(&self) -> serde_json::Value;

    /// Resolve operator-facing details and defer a one-shot grant when required.
    fn prepare_approval(
        &self,
        _args: &serde_json::Value,
        _ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        Ok(None)
    }

    /// Validate and execute the tool with `args`.
    async fn execute(&self, args: serde_json::Value, ctx: &ToolContext)
    -> HermesResult<ToolResult>;
}
