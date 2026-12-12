#![forbid(unsafe_code)]

//! Wire protocol and canonical DTOs for the Hermes gateway.
//!
//! The gateway speaks a versioned JSON-RPC 2.0 dialect identified by
//! [`PROTOCOL_VERSION`].  It also exposes an OpenAI-compatible chat surface so
//! existing clients can talk to a Hermes agent without a bespoke transport.
//!
//! All request/response identifiers are kept as [`serde_json::Value`] because
//! JSON-RPC permits string and number identifiers (plus `null` for unknown
//! responses).  Use [`RpcRequest::new`], [`RpcResponse::success`],
//! [`RpcResponse::failure`], and [`RpcNotification::new`] to build frames with
//! the correct JSON-RPC version already populated.

use std::fmt;

use hermes_core::HermesError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// Gateway protocol identifier advertised during capability negotiation.
pub const PROTOCOL_VERSION: &str = "hermes-gateway-v1";

/// JSON-RPC specification version used by every frame.
pub const JSONRPC_VERSION: &str = "2.0";

/// JSON-RPC parse error code.
pub const JSONRPC_PARSE_ERROR: i64 = -32_700;

/// JSON-RPC invalid request code.
pub const JSONRPC_INVALID_REQUEST: i64 = -32_600;

/// JSON-RPC method-not-found code.
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32_601;

/// JSON-RPC invalid-params code.
pub const JSONRPC_INVALID_PARAMS: i64 = -32_602;

/// JSON-RPC internal error code.
pub const JSONRPC_INTERNAL_ERROR: i64 = -32_603;

/// Result type used by gateway protocol operations.
pub type GatewayResult<T> = Result<T, GatewayError>;

/// A JSON-RPC request or response identifier.
///
/// The alias intentionally uses a JSON value so timestamps, trace identifiers,
/// and numeric client identifiers can all round-trip unchanged.
pub type RpcId = Value;

/// Errors raised while decoding, validating, or serving gateway frames.
///
/// Every variant converts into either [`HermesError::Protocol`] or
/// [`HermesError::Security`] through the [`From`] implementation, which keeps
/// gateway failures aligned with the workspace-wide error taxonomy.
#[derive(Debug, Error)]
pub enum GatewayError {
    /// Malformed frame, unsupported method, invalid state transition, or other
    /// protocol-level failure.
    #[error("protocol error: {0}")]
    Protocol(String),

    /// Authentication, authorization, SSRF, or other security refusal.
    #[error("security refusal: {0}")]
    Security(String),
}

impl GatewayError {
    /// Construct a [`GatewayError::Protocol`] from any displayable message.
    pub fn protocol(message: impl Into<String>) -> Self {
        Self::Protocol(message.into())
    }

    /// Construct a [`GatewayError::Security`] from any displayable message.
    pub fn security(message: impl Into<String>) -> Self {
        Self::Security(message.into())
    }

    /// JSON-RPC error code that best represents this gateway failure.
    pub fn rpc_code(&self) -> i64 {
        match self {
            Self::Protocol(_) => JSONRPC_INVALID_REQUEST,
            Self::Security(_) => JSONRPC_INTERNAL_ERROR,
        }
    }
}

impl From<GatewayError> for HermesError {
    fn from(value: GatewayError) -> Self {
        match value {
            GatewayError::Protocol(message) => Self::Protocol(message),
            GatewayError::Security(message) => Self::Security(message),
        }
    }
}

impl From<HermesError> for GatewayError {
    fn from(value: HermesError) -> Self {
        match value {
            HermesError::Security(message) => Self::Security(message),
            other => Self::Protocol(other.to_string()),
        }
    }
}

impl From<serde_json::Error> for GatewayError {
    fn from(value: serde_json::Error) -> Self {
        Self::Protocol(format!("invalid JSON: {value}"))
    }
}

/// A single JSON-RPC 2.0 request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcRequest {
    /// JSON-RPC version, normally [`JSONRPC_VERSION`].
    #[serde(default = "default_jsonrpc_version")]
    pub jsonrpc: String,

    /// Client-chosen request identifier.
    #[serde(default)]
    pub id: RpcId,

    /// Method name to invoke.
    pub method: String,

    /// Structured method parameters.
    #[serde(default = "default_empty_object")]
    pub params: Value,
}

impl RpcRequest {
    /// Construct a request using the canonical JSON-RPC version.
    pub fn new(id: impl Into<RpcId>, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: default_jsonrpc_version(),
            id: id.into(),
            method: method.into(),
            params,
        }
    }

    /// Validate the mandatory JSON-RPC invariants.
    ///
    /// Method names must be non-empty and identifiers must be strings, numbers,
    /// or `null` as required by JSON-RPC 2.0.  String identifiers must not be
    /// empty.
    pub fn validate(&self) -> GatewayResult<()> {
        if self.jsonrpc != JSONRPC_VERSION {
            return Err(GatewayError::Protocol(format!(
                "unsupported JSON-RPC version '{}'",
                self.jsonrpc
            )));
        }
        if self.method.trim().is_empty() {
            return Err(GatewayError::Protocol(
                "JSON-RPC method must not be empty".to_owned(),
            ));
        }
        if !(self.id.is_string() || self.id.is_number() || self.id.is_null()) {
            return Err(GatewayError::Protocol(
                "JSON-RPC id must be a string, number, or null".to_owned(),
            ));
        }
        if self.id.as_str().is_some_and(str::is_empty) {
            return Err(GatewayError::Protocol(
                "JSON-RPC string id must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// A JSON-RPC 2.0 response.
///
/// Exactly one of [`Self::result`] and [`Self::error`] should be populated.
/// The named constructors maintain that invariant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcResponse {
    /// JSON-RPC version, normally [`JSONRPC_VERSION`].
    #[serde(default = "default_jsonrpc_version")]
    pub jsonrpc: String,

    /// Identifier copied from the originating request.
    #[serde(default)]
    pub id: RpcId,

    /// Successful method result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,

    /// Error payload for a failed method invocation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<RpcError>,
}

impl RpcResponse {
    /// Construct a successful response.
    pub fn success(id: impl Into<RpcId>, result: Value) -> Self {
        Self {
            jsonrpc: default_jsonrpc_version(),
            id: id.into(),
            result: Some(result),
            error: None,
        }
    }

    /// Construct an error response.
    pub fn failure(id: impl Into<RpcId>, error: RpcError) -> Self {
        Self {
            jsonrpc: default_jsonrpc_version(),
            id: id.into(),
            result: None,
            error: Some(error),
        }
    }

    /// Whether this frame represents a successful invocation.
    pub fn is_success(&self) -> bool {
        self.error.is_none() && self.result.is_some()
    }
}

/// Structured JSON-RPC error object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RpcError {
    /// Numeric JSON-RPC error code.
    pub code: i64,

    /// Human-readable error summary.
    pub message: String,

    /// Optional structured diagnostic detail.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl RpcError {
    /// Construct an error object without diagnostic data.
    pub fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    /// Construct an error object with structured diagnostic data.
    pub fn with_data(code: i64, message: impl Into<String>, data: Value) -> Self {
        Self {
            code,
            message: message.into(),
            data: Some(data),
        }
    }
}

impl fmt::Display for RpcError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "JSON-RPC error {}: {}", self.code, self.message)
    }
}

impl std::error::Error for RpcError {}

/// A JSON-RPC 2.0 notification.
///
/// Notifications carry no identifier and therefore never receive a response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RpcNotification {
    /// JSON-RPC version, normally [`JSONRPC_VERSION`].
    #[serde(default = "default_jsonrpc_version")]
    pub jsonrpc: String,

    /// Notification method name.
    pub method: String,

    /// Structured notification parameters.
    #[serde(default = "default_empty_object")]
    pub params: Value,
}

impl RpcNotification {
    /// Construct a notification using the canonical JSON-RPC version.
    pub fn new(method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: default_jsonrpc_version(),
            method: method.into(),
            params,
        }
    }
}

/// One message in an OpenAI-compatible chat completion request or response.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OpenAiChatMessage {
    /// Message role such as `system`, `user`, `assistant`, or `tool`.
    #[serde(default)]
    pub role: String,

    /// Text content of the message.
    ///
    /// Accepts plain string content, OpenAI content-part arrays
    /// (`[{"type": "text", "text": "..."}]`), or `null`.
    #[serde(default, deserialize_with = "deserialize_openai_content")]
    pub content: Option<String>,

    /// Optional participant name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Tool call identifier for messages with the `tool` role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl OpenAiChatMessage {
    /// Construct a text message with `role` and `content`.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(content.into()),
            name: None,
            tool_call_id: None,
        }
    }

    /// Construct a `system` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Construct a `user` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Construct an `assistant` message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// Construct a `tool` result message.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".to_owned(),
            content: Some(content.into()),
            name: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Deserialize OpenAI message content from a string, array of text parts, or null.
fn deserialize_openai_content<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value: Option<Value> = Option::deserialize(deserializer)?;
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(Value::Array(parts)) => {
            let joined = parts
                .iter()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n");
            Ok(Some(joined))
        }
        Some(other) => Err(serde::de::Error::custom(format!(
            "unsupported OpenAI message content type: {other}"
        ))),
    }
}

/// OpenAI-compatible chat completion request.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct OpenAiChatRequest {
    /// Provider model identifier (defaults to `"hermes"` when omitted).
    #[serde(default)]
    pub model: String,

    /// Ordered conversation messages.
    #[serde(default)]
    pub messages: Vec<OpenAiChatMessage>,

    /// Sampling temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    /// Nucleus sampling probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    /// Maximum number of tokens to generate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    /// Whether the response should be streamed using server-sent events.
    #[serde(default)]
    pub stream: bool,

    /// Optional stop sequences.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
}

impl OpenAiChatRequest {
    /// Construct a non-streaming request from a model and message list.
    pub fn new(model: impl Into<String>, messages: Vec<OpenAiChatMessage>) -> Self {
        Self {
            model: model.into(),
            messages,
            ..Self::default()
        }
    }

    /// Return this request with streaming enabled or disabled.
    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }
}

/// OpenAI-compatible token accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct OpenAiUsage {
    /// Tokens consumed by the prompt.
    #[serde(default)]
    pub prompt_tokens: u64,

    /// Tokens generated in the completion.
    #[serde(default)]
    pub completion_tokens: u64,

    /// Sum of prompt and completion tokens.
    #[serde(default)]
    pub total_tokens: u64,
}

/// One completion choice returned by an OpenAI-compatible endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChoice {
    /// Zero-based choice index.
    #[serde(default)]
    pub index: u32,

    /// Assistant message for this choice.
    pub message: OpenAiChatMessage,

    /// Reason generation stopped (`stop`, `length`, `tool_calls`, or similar).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

/// OpenAI-compatible chat completion response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenAiChatResponse {
    /// Provider-assigned completion identifier.
    pub id: String,

    /// Object discriminator, normally `chat.completion`.
    #[serde(default = "default_chat_completion_object")]
    pub object: String,

    /// Unix creation timestamp in seconds.
    #[serde(default)]
    pub created: i64,

    /// Model that produced the completion.
    pub model: String,

    /// Generated choices.
    #[serde(default)]
    pub choices: Vec<OpenAiChoice>,

    /// Optional token accounting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<OpenAiUsage>,
}

/// One entry in the OpenAI-compatible `/v1/models` response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiModelEntry {
    /// Model identifier.
    pub id: String,

    /// Object discriminator, normally `model`.
    #[serde(default = "default_model_object")]
    pub object: String,

    /// Unix creation timestamp in seconds.
    #[serde(default)]
    pub created: i64,

    /// Organization or runtime that owns the model.
    #[serde(default)]
    pub owned_by: String,
}

impl Default for OpenAiModelEntry {
    /// Create an empty model entry with the canonical `model` discriminator.
    fn default() -> Self {
        Self {
            id: String::new(),
            object: default_model_object(),
            created: 0,
            owned_by: String::new(),
        }
    }
}

/// OpenAI-compatible `/v1/models` list response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiModelList {
    /// Object discriminator, normally `list`.
    #[serde(default = "default_model_list_object")]
    pub object: String,

    /// Available model entries.
    #[serde(default)]
    pub data: Vec<OpenAiModelEntry>,
}

impl Default for OpenAiModelList {
    /// Create an empty model list with the canonical `list` discriminator.
    fn default() -> Self {
        Self {
            object: default_model_list_object(),
            data: Vec::new(),
        }
    }
}

/// Return the canonical JSON-RPC version string for serde defaults.
fn default_jsonrpc_version() -> String {
    JSONRPC_VERSION.to_owned()
}

/// Return an empty JSON object for optional params defaults.
fn default_empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

/// Return the canonical chat completion object discriminator.
fn default_chat_completion_object() -> String {
    "chat.completion".to_owned()
}

/// Return the canonical model object discriminator.
fn default_model_object() -> String {
    "model".to_owned()
}

/// Return the canonical model-list object discriminator.
fn default_model_list_object() -> String {
    "list".to_owned()
}
