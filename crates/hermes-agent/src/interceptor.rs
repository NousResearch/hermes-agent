//! Tool approval handlers and interception hooks.

#![forbid(unsafe_code)]

use hermes_core::{ApprovalAudience, ApprovalChoice, HermesResult, SessionId, ToolCall};
use hermes_security::RiskLevel;
use hermes_tools::trait_def::ToolResult;
use serde_json::Value;

/// A pending approval question presented to a human operator.
#[derive(Debug, Clone, PartialEq)]
pub struct ApprovalRequest {
    /// Session requesting the tool call.
    pub session_id: SessionId,
    /// Registered tool name.
    pub tool_name: String,
    /// Raw JSON arguments requested by the model.
    pub arguments: Value,
    /// Structured, redacted details resolved by the tool before approval.
    pub metadata: serde_json::Map<String, Value>,
    /// Policy explanation describing why approval is required.
    pub reason: String,
    /// Classified risk tier for the invocation.
    pub risk: RiskLevel,
    /// Opaque request identifier matching the live tool call, when known.
    pub request_id: Option<String>,
    /// Whether a permanent `Always` grant may be offered.
    pub allow_always: bool,
    /// Whether a session grant may be offered.
    pub allow_session: bool,
    /// Who may answer this approval and which chat raised it.
    pub audience: ApprovalAudience,
}

impl ApprovalRequest {
    /// Construct an approval request.
    pub fn new(
        session_id: SessionId,
        tool_name: String,
        arguments: Value,
        reason: String,
        risk: RiskLevel,
    ) -> Self {
        Self {
            session_id,
            tool_name,
            arguments,
            metadata: serde_json::Map::new(),
            reason,
            risk,
            request_id: None,
            allow_always: true,
            allow_session: true,
            audience: ApprovalAudience::default(),
        }
    }

    /// Attach structured details prepared by the tool before the prompt.
    #[must_use]
    pub fn with_metadata(mut self, metadata: serde_json::Map<String, Value>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Pin the request identifier used by approval buttons and `/approve` batches.
    #[must_use]
    pub fn with_request_id(mut self, request_id: impl Into<String>) -> Self {
        self.request_id = Some(request_id.into());
        self
    }

    /// Pin the choices this request may grant and the audience allowed to answer.
    #[must_use]
    pub fn with_approval_policy(
        mut self,
        allow_always: bool,
        allow_session: bool,
        audience: ApprovalAudience,
    ) -> Self {
        self.allow_always = allow_always;
        self.allow_session = allow_session;
        self.audience = audience;
        self
    }

    /// The audience line to render on a card, empty for the default audience.
    #[must_use]
    pub fn audience_line(&self) -> String {
        self.audience.audience_line()
    }
}

/// Asynchronous human approval callback used by the turn engine.
#[async_trait::async_trait]
pub trait ApprovalHandler: Send + Sync {
    /// Resolve a pending approval request.
    ///
    /// The default delegates to [`ApprovalHandler::approve`], which fails
    /// closed by denying the invocation.
    async fn request_approval(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        self.approve(request).await
    }

    /// Compatibility alias for handlers that prefer a shorter method name.
    ///
    /// The default fails closed by denying the invocation.
    async fn approve(&self, _request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        Ok(ApprovalChoice::Deny)
    }

    /// Whether this callback answers automatically rather than consulting a human.
    #[must_use]
    fn is_automated(&self) -> bool {
        false
    }
}

/// Approval handler that allows every gated invocation once.
#[derive(Debug, Clone, Copy, Default)]
pub struct AllowAllApprovalHandler;

#[async_trait::async_trait]
impl ApprovalHandler for AllowAllApprovalHandler {
    async fn request_approval(&self, _request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        Ok(ApprovalChoice::ApproveOnce)
    }

    fn is_automated(&self) -> bool {
        true
    }
}

/// Approval handler that denies every gated invocation.
#[derive(Debug, Clone, Copy, Default)]
pub struct DenyAllApprovalHandler;

#[async_trait::async_trait]
impl ApprovalHandler for DenyAllApprovalHandler {
    async fn request_approval(&self, _request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        Ok(ApprovalChoice::Deny)
    }
}

/// Observational hooks run immediately before and after tool execution.
#[async_trait::async_trait]
pub trait ToolInterceptor: Send + Sync {
    /// Validate or observe a tool call before approval and execution.
    async fn before_tool_call(&self, call: &ToolCall, _session_id: &SessionId) -> HermesResult<()> {
        self.before_tool(call).await
    }

    /// Compatibility hook without the session identifier.
    async fn before_tool(&self, call: &ToolCall) -> HermesResult<()> {
        self.before_call(call).await
    }

    /// Compatibility alias using the shortest hook name.
    async fn before_call(&self, _call: &ToolCall) -> HermesResult<()> {
        Ok(())
    }

    /// Observe the final tool result, including policy refusals.
    async fn after_tool_call(&self, call: &ToolCall, result: &ToolResult, _session_id: &SessionId) {
        self.after_tool(call, result).await;
    }

    /// Compatibility hook without the session identifier.
    async fn after_tool(&self, call: &ToolCall, result: &ToolResult) {
        self.after_call(call, result).await;
    }

    /// Compatibility alias using the shortest hook name.
    async fn after_call(&self, _call: &ToolCall, _result: &ToolResult) {}
}

/// Interceptor with no behavior, useful as a default.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopToolInterceptor;

#[async_trait::async_trait]
impl ToolInterceptor for NoopToolInterceptor {}
