//! Canonical message, session, tool, and event types shared across all Hermes crates.

use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use uuid::Uuid;

/// Supported `mad-core-ux` visual themes for the TUI and CLI output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeName {
    /// Madronis Obsidian-Violet Dark palette (`#0D0A12` canvas, `#8B5CF6` accent).
    #[default]
    Dark,
    /// Madronis Clean Light palette (`#FAFAFB` canvas, `#6D28D9` accent).
    Light,
    /// WCAG AAA High-Contrast Dark palette.
    HighContrastDark,
    /// WCAG AAA High-Contrast Light palette.
    HighContrastLight,
}

impl ThemeName {
    /// Parse a theme name from CLI/slash-command text.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dark" | "obsidian" | "default" => Some(Self::Dark),
            "light" => Some(Self::Light),
            "hc-dark" | "high-contrast-dark" => Some(Self::HighContrastDark),
            "hc-light" | "high-contrast-light" => Some(Self::HighContrastLight),
            _ => None,
        }
    }

    /// Canonical kebab-case identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::HighContrastDark => "high-contrast-dark",
            Self::HighContrastLight => "high-contrast-light",
        }
    }

    /// Cycle through available themes in order.
    pub fn next(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::HighContrastDark,
            Self::HighContrastDark => Self::HighContrastLight,
            Self::HighContrastLight => Self::Dark,
        }
    }
}

/// Conversation message role adhering to OpenAI/Anthropic canonical role alternation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Byte-stable system prompt (position 0 only).
    System,
    /// Human input, slash skill injection, or `/steer` redirection.
    User,
    /// Model turn response and/or tool calls.
    Assistant,
    /// Tool execution output matched by `tool_call_id`.
    Tool,
}

/// A structured tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned unique call identifier.
    pub id: String,
    /// Registered tool name.
    pub name: String,
    /// JSON object arguments string or structured value.
    pub arguments: serde_json::Value,
}

/// Display kind for a user message injected by `/steer`.
pub const STEER_DISPLAY_KIND: &str = "steer";

/// A single message in a conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// Sender role.
    pub role: Role,
    /// Primary text payload.
    pub content: String,
    /// Optional model reasoning / thinking trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tool calls issued by an assistant message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Matching `tool_call_id` for `Role::Tool` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool name for `Role::Tool` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional display classification for an injected user message.
    ///
    /// Persisted in `messages.display_kind` and restored on load. Compression
    /// CAS comparisons intentionally ignore transient in-memory display tags so
    /// a stale tag cannot block a content-preserving replacement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_kind: Option<String>,
    /// Durable per-occurrence identity for this transcript message.
    ///
    /// A replacement or compaction re-inserts the same logical message under
    /// this identity, so equal timestamps and equal content remain separate
    /// turns. Older rows and callers that do not need identity may leave it
    /// unset. It is transport metadata and never serializes to a provider or
    /// gateway payload.
    #[serde(default, skip_serializing)]
    pub uid: Option<String>,
    /// Creation timestamp (UTC).
    #[serde(default = "OffsetDateTime::now_utc", with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

impl Message {
    /// Construct a system prompt message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct an assistant text response (optionally with reasoning and tool calls).
    pub fn assistant(
        content: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            reasoning,
            tool_calls,
            tool_call_id: None,
            name: None,
            display_kind: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct a tool result message bound to `tool_call_id` and `tool_name`.
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: Some(tool_name.into()),
            display_kind: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Return the durable occurrence identity, generating one on first use.
    ///
    /// Call this before persisting a message that must remain distinguishable
    /// from another message with the same role, content, and timestamp.
    pub fn ensure_uid(&mut self) -> &str {
        self.uid
            .get_or_insert_with(|| Uuid::new_v4().to_string())
            .as_str()
    }
}

/// Token consumption accounting for a turn or cumulative session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Prompt / input tokens billed.
    pub input_tokens: u64,
    /// Completion / output tokens billed.
    pub output_tokens: u64,
    /// Prompt-cache hit tokens.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Prompt-cache creation tokens.
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Dedicated reasoning tokens when reported by the provider.
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl TokenUsage {
    /// Total tokens across input and output.
    pub fn total(self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Accumulate another usage record in place.
    pub fn add_assign(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
    }
}

/// Stable session identifier wrapper.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

impl SessionId {
    /// Generate a fresh UUIDv4 session identifier.
    pub fn generate() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Persisted session summary metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMetadata {
    /// Unique session ID.
    pub id: SessionId,
    /// Human-readable title (auto-generated or user-renamed).
    pub title: String,
    /// Owning platform surface (`cli`, `tui`, `telegram`, `discord`, `slack`, `cron`, `acp`).
    pub platform: String,
    /// Active provider identifier.
    pub provider: String,
    /// Active model identifier.
    pub model: String,
    /// Working directory when the session began.
    pub cwd: String,
    /// Optional parent session ID (subagent delegation or compression lineage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<SessionId>,
    /// Cumulative token usage.
    #[serde(default)]
    pub usage: TokenUsage,
    /// Number of stored messages.
    #[serde(default)]
    pub message_count: usize,
    /// Creation timestamp (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Last modification timestamp (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

/// Human decision returned for an interactive approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalChoice {
    /// Allow this single invocation.
    ApproveOnce,
    /// Allow matching invocations for the remainder of the session.
    ApproveSession,
    /// Deny this invocation and return a refusal message to the model.
    Deny,
}

/// Live structured events emitted during an agent turn for TUI, CLI, and Gateway subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// Turn started with iteration limit.
    TurnStarted {
        /// Active session ID.
        session_id: SessionId,
        /// Turn sequence number (1-indexed).
        turn: usize,
    },
    /// Streamed assistant text chunk.
    TextDelta {
        /// Incremental UTF-8 text fragment.
        delta: String,
    },
    /// Seal the currently open streamed reply before an in-band follow-up.
    ReplySegmentSealed {
        /// Active session ID.
        session_id: SessionId,
        /// One-based segment identifier owned by the follow-up reply.
        next_segment: u64,
    },
    /// Streamed reasoning/thinking chunk.
    ReasoningDelta {
        /// Incremental reasoning fragment.
        delta: String,
    },
    /// Tool execution began.
    ToolStarted {
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// Redacted short argument preview.
        summary: String,
    },
    /// Tool execution finished.
    ToolCompleted {
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// True when the tool succeeded.
        ok: bool,
        /// Wall-clock duration in milliseconds.
        duration_ms: u64,
        /// Short output summary.
        preview: String,
    },
    /// Context compression ran and compacted older messages.
    ContextCompressed {
        /// Message count before compaction.
        before_messages: usize,
        /// Message count after compaction.
        after_messages: usize,
    },
    /// Subagent task lifecycle update.
    SubagentUpdated {
        /// Subagent session ID.
        child_id: SessionId,
        /// Role or task title.
        label: String,
        /// Current state (`running`, `completed`, `failed`).
        state: String,
    },
    /// Turn completed with final response and usage.
    TurnCompleted {
        /// Active session ID.
        session_id: SessionId,
        /// Final assistant reply text.
        final_response: String,
        /// Turn token accounting.
        usage: TokenUsage,
    },
    /// Non-fatal status or warning banner.
    Status {
        /// Severity level (`info`, `warn`, `error`).
        level: String,
        /// Human-readable message.
        message: String,
    },
    /// Interactive approval requested for a gated tool call before execution.
    ApprovalRequested {
        /// Matching tool call ID awaiting the human decision.
        call_id: String,
        /// Tool name awaiting approval.
        tool: String,
        /// Redacted short preview of the invocation (e.g. command line).
        command_preview: String,
        /// Risk tier label (`low`, `medium`, `high`, `critical`).
        risk: String,
        /// Human-readable explanation surfaced with the approval prompt.
        reason: String,
    },
    /// Active session switched (resume, `/new`, or subagent hand-off).
    SessionSwitched {
        /// Newly active session ID.
        session_id: SessionId,
        /// Human-readable title of the newly active session.
        title: String,
        /// Cumulative token usage carried into the session.
        usage: TokenUsage,
    },
    /// Turn aborted with an error before producing a final response.
    TurnFailed {
        /// Active session ID.
        session_id: SessionId,
        /// Human-readable error description.
        error: String,
    },
}
