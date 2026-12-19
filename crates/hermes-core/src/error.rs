//! Unified error taxonomy for Hermes Agent crates.

use thiserror::Error;

/// Canonical result type across the Hermes workspace.
pub type HermesResult<T> = Result<T, HermesError>;

/// Structured error categories shared across all Hermes crates.
#[derive(Debug, Error)]
pub enum HermesError {
    /// Configuration parse, lookup, or validation error.
    #[error("configuration error: {0}")]
    Config(String),

    /// Filesystem or operating system I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// Requested resource (session, skill, job, tool) does not exist.
    #[error("not found: {0}")]
    NotFound(String),

    /// Security boundary, SSRF, path confinement, or approval rejection.
    #[error("security refusal: {0}")]
    Security(String),

    /// LLM provider transport, auth, or rate-limit failure.
    #[error("provider error: {0}")]
    Provider(String),

    /// Tool execution or schema validation failure.
    #[error("tool error: {0}")]
    Tool(String),

    /// Persistent storage or SQLite error.
    #[error("storage error: {0}")]
    Storage(String),

    /// Optimistic-concurrency conflict with a newer revision.
    #[error("revision conflict: {0}")]
    Conflict(String),

    /// Wire protocol, JSON-RPC, or gateway framing error.
    #[error("protocol error: {0}")]
    Protocol(String),

    /// Input validation failure.
    #[error("validation error: {0}")]
    Validation(String),

    /// Operation cancelled by user interrupt or shutdown signal.
    #[error("operation cancelled: {0}")]
    Cancelled(String),

    /// Operation exceeded its configured deadline.
    #[error("operation timed out: {0}")]
    Timeout(String),
}

impl From<serde_json::Error> for HermesError {
    fn from(value: serde_json::Error) -> Self {
        Self::Serialization(value.to_string())
    }
}

impl From<serde_yaml_ng::Error> for HermesError {
    fn from(value: serde_yaml_ng::Error) -> Self {
        Self::Serialization(value.to_string())
    }
}
