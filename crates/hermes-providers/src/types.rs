//! Provider-neutral request, response, streaming, and mock types.
#![forbid(unsafe_code)]

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use hermes_core::{HermesError, Message, TokenUsage};
use serde_json::Value;

/// Errors produced by language-model provider implementations.
#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    /// The provider transport failed or returned an unsuccessful HTTP status.
    #[error("provider HTTP error: {0}")]
    Http(String),
    /// Credentials are missing, malformed, or rejected by the provider.
    #[error("provider authentication error: {0}")]
    Auth(String),
    /// The provider rejected the request because a rate limit was exceeded.
    #[error("provider rate limit exceeded: {message}")]
    RateLimited {
        /// Sanitized provider status and response text.
        message: String,
        /// Delay advertised by the provider's `Retry-After` response header.
        retry_after: Option<Duration>,
    },
    /// The provider returned malformed, incomplete, or unusable data.
    #[error("invalid provider response: {0}")]
    InvalidResponse(String),
    /// The provider stream violated framing or resource bounds.
    #[error("provider protocol error: {0}")]
    Protocol(String),
    /// The caller cancelled before another request could be attempted.
    #[error("provider request cancelled: {0}")]
    Cancelled(String),
    /// The request target was refused by SSRF validation.
    #[error("provider SSRF refusal: {0}")]
    Ssrf(String),
}

impl ProviderError {
    pub(crate) fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::RateLimited { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

impl From<ProviderError> for HermesError {
    fn from(error: ProviderError) -> Self {
        match error {
            ProviderError::Http(message)
            | ProviderError::Auth(message)
            | ProviderError::InvalidResponse(message)
            | ProviderError::RateLimited { message, .. } => Self::Provider(message),
            ProviderError::Protocol(message) => Self::Protocol(message),
            ProviderError::Cancelled(message) => Self::Cancelled(message),
            ProviderError::Ssrf(message) => Self::Security(message),
        }
    }
}

/// A provider tool declaration in JSON Schema form.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolDefinition {
    /// Stable function name exposed to the model.
    pub name: String,
    /// Human-readable explanation of what the tool does.
    pub description: String,
    /// JSON Schema object describing the tool arguments.
    pub parameters: Value,
}

/// Provider-neutral control over whether and how the model invokes tools.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    /// Let the model decide whether to invoke a tool.
    Auto,
    /// Prevent the model from invoking tools.
    None,
    /// Require the model to invoke at least one available tool.
    Required,
    /// Require the model to invoke one named tool.
    Tool {
        /// Stable function name from the corresponding tool declaration.
        name: String,
    },
}

/// A normalized completion request accepted by every provider adapter.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChatRequest {
    /// Provider-specific model identifier.
    pub model: String,
    /// Ordered conversation transcript.
    pub messages: Vec<Message>,
    /// Tools the model may invoke during this request.
    pub tools: Vec<ToolDefinition>,
    /// Optional completion-token ceiling.
    pub max_tokens: Option<u32>,
    /// Optional sampling temperature.
    pub temperature: Option<f32>,
    /// Whether the caller wants incremental stream chunks.
    pub stream: bool,
    /// Optional reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, or `xhigh`).
    /// Adapters trim, lowercase, and ignore unknown or non-ASCII values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional Anthropic extended-thinking budget (at least 1024 when enabled).
    /// Explicit `max_tokens` must exceed the budget; an unset ceiling is raised if needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Optional provider-neutral policy controlling tool invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
}

pub(crate) fn normalized_reasoning_effort(value: Option<&str>) -> Option<String> {
    let effort = value?.trim();
    if !effort.is_ascii() {
        return None;
    }
    let normalized = effort.to_ascii_lowercase();
    matches!(
        normalized.as_str(),
        "none" | "minimal" | "low" | "medium" | "high" | "xhigh"
    )
    .then_some(normalized)
}

/// A normalized non-streaming completion response.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResponse {
    /// Assistant message containing text, reasoning, and any tool calls.
    pub message: Message,
    /// Provider-reported token accounting.
    pub usage: TokenUsage,
    /// Provider-specific stop reason.
    pub finish_reason: String,
    /// Concrete model identifier that served the request.
    pub model: String,
}

/// An incremental event emitted while a completion is streaming.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamChunk {
    /// An incremental assistant text fragment.
    TextDelta(String),
    /// An incremental model reasoning fragment.
    ReasoningDelta(String),
    /// A partial tool call assembled by index across successive chunks.
    ToolCallDelta {
        /// Zero-based tool-call position within the assistant turn.
        index: usize,
        /// Provider-assigned call identifier, usually present on the first delta.
        id: Option<String>,
        /// Tool name, usually present on the first delta.
        name: Option<String>,
        /// Incremental JSON argument fragment.
        arguments_delta: String,
    },
    /// Token accounting reported by the provider.
    Usage(TokenUsage),
    /// Terminal stream event carrying the provider stop reason.
    Done {
        /// Provider-specific stop reason.
        finish_reason: String,
    },
}

/// Channel used by providers to emit incremental completion events.
pub type ChunkSender = tokio::sync::mpsc::Sender<StreamChunk>;

/// Common asynchronous interface implemented by all LLM backends.
#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    /// Returns the stable provider identifier.
    fn name(&self) -> &str;

    /// Executes a completion and optionally emits incremental stream chunks.
    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ChatResponse>;

    /// Execute a completion while checking `cancel` before any credential retry.
    ///
    /// Providers without internal retry hooks retain their normal behavior;
    /// the agent also wraps this future in its outer cancellation boundary.
    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        _cancel: tokio::sync::watch::Receiver<bool>,
    ) -> hermes_core::HermesResult<ChatResponse> {
        self.complete(req, stream_tx).await
    }
}

/// Deterministic in-memory provider useful for tests and local smoke checks.
#[derive(Debug)]
pub struct MockProvider {
    /// Queued responses and requests observed by this mock.
    state: Mutex<MockState>,
}

/// Mutable state protected by the mock provider's lock.
#[derive(Debug, Default)]
struct MockState {
    /// Responses returned in FIFO order.
    responses: VecDeque<ChatResponse>,
    /// Requests captured in completion order.
    recorded_requests: Vec<ChatRequest>,
}

impl MockProvider {
    /// Creates a mock that returns `responses` in FIFO order.
    pub fn new(responses: Vec<ChatResponse>) -> Self {
        Self {
            state: Mutex::new(MockState {
                responses: VecDeque::from(responses),
                recorded_requests: Vec::new(),
            }),
        }
    }

    /// Returns clones of every request observed so far, in completion order.
    pub fn recorded_requests(&self) -> Vec<ChatRequest> {
        self.state().recorded_requests.clone()
    }

    /// Locks the mock state, recovering the data if a test thread panicked while holding it.
    fn state(&self) -> MutexGuard<'_, MockState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for MockProvider {
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "mock"
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ChatResponse> {
        let timing = crate::diagnostics::ApiAttemptTiming::new("mock", &req.model, req.stream);
        let response = {
            let mut state = self.state();
            state.recorded_requests.push(req.clone());
            state.responses.pop_front().ok_or_else(|| {
                ProviderError::InvalidResponse(
                    "mock provider has no queued response remaining".to_owned(),
                )
            })?
        };
        timing.headers();
        timing.first_chunk();
        timing.response_output(&response);
        timing.record_refusal_if_present();
        drop(timing);

        if let Some(tx) = stream_tx {
            tx.send(StreamChunk::TextDelta(response.message.content.clone()))
                .await
                .map_err(|_| ProviderError::Http("stream receiver disconnected".to_owned()))?;
            tx.send(StreamChunk::Done {
                finish_reason: response.finish_reason.clone(),
            })
            .await
            .map_err(|_| ProviderError::Http("stream receiver disconnected".to_owned()))?;
        }

        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::normalized_reasoning_effort;

    #[test]
    fn normalized_reasoning_effort_enforces_allowlist() {
        for (raw, expected) in [
            ("none", "none"),
            (" Minimal ", "minimal"),
            ("LOW", "low"),
            ("\tmedium\n", "medium"),
            ("HiGh", "high"),
            (" xhigh ", "xhigh"),
        ] {
            assert_eq!(
                normalized_reasoning_effort(Some(raw)),
                Some(expected.to_owned())
            );
        }
        for invalid in ["", "   ", "héllo", "max", "turbo", "auto"] {
            assert_eq!(normalized_reasoning_effort(Some(invalid)), None);
        }
        assert_eq!(normalized_reasoning_effort(None), None);
    }
}
