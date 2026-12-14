//! Context compression with deterministic fallback preserving tool-call pairing and index-0 system prompt.

#![forbid(unsafe_code)]

use hermes_core::{CompressionConfig, Message, Role, truncate_head_tail};
use hermes_providers::types::{ChatRequest, LlmProvider};

/// Maximum characters of old transcript retained inside a fallback summary.
const SUMMARY_EXCERPT_CHARS: usize = 4_000;

/// Result of one context-compression pass.
#[derive(Debug, Clone)]
pub struct CompressionOutcome {
    /// Replacement transcript containing the preserved system prompt.
    pub messages: Vec<Message>,
    /// Whether the transcript was actually compacted.
    pub compressed: bool,
    /// Message count before compaction.
    pub before_messages: usize,
    /// Message count after compaction.
    pub after_messages: usize,
    /// Human-readable audit note persisted with the compression record.
    pub note: String,
}

/// Deterministic transcript compactor driven by [`CompressionConfig`].
#[derive(Debug, Clone)]
pub struct ContextCompressor {
    /// Compression thresholds and recent-turn retention.
    config: CompressionConfig,
}

impl ContextCompressor {
    /// Construct a compressor from profile compression settings.
    pub fn new(config: CompressionConfig) -> Self {
        Self { config }
    }

    /// Borrow the active compression settings.
    pub fn config(&self) -> &CompressionConfig {
        &self.config
    }

    /// Estimate prompt tokens as UTF-8 characters divided by four.
    pub fn estimated_tokens(&self, messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|message| {
                let tool_args: usize = message
                    .tool_calls
                    .iter()
                    .map(|call| call.arguments.to_string().chars().count())
                    .sum();
                let chars = message.content.chars().count()
                    + message
                        .reasoning
                        .as_deref()
                        .map_or(0, |reason| reason.chars().count())
                    + tool_args;
                chars.div_ceil(4).max(1)
            })
            .sum()
    }

    /// Return whether the transcript crosses the configured token threshold.
    pub fn should_compress(&self, messages: &[Message], context_window: usize) -> bool {
        if !self.config.enabled || messages.len() <= 2 || context_window == 0 {
            return false;
        }
        let threshold = context_window.saturating_mul(usize::from(self.config.threshold_pct)) / 100;
        self.estimated_tokens(messages) >= threshold
    }

    /// Compress only when thresholds are exceeded; otherwise return an
    /// unchanged clone.
    pub fn compress(&self, messages: &[Message], context_window: usize) -> CompressionOutcome {
        if !self.should_compress(messages, context_window) {
            return Self::unchanged_static(messages, "compression threshold not reached");
        }
        self.compress_deterministic(messages, self.config.keep_recent_turns)
    }

    /// Deterministically compact old turns using a local summary.
    ///
    /// The message at index `0` is copied verbatim when it is a system
    /// prompt. The most recent `keep_recent_turns` user turns are retained,
    /// and a tool result is never separated from its assistant tool call.
    pub fn compress_deterministic(
        &self,
        messages: &[Message],
        keep_recent_turns: usize,
    ) -> CompressionOutcome {
        let Some(start) = Self::recent_start(messages, keep_recent_turns) else {
            return Self::unchanged_static(messages, "no older turns available to compress");
        };
        let summary = Self::render_deterministic_summary(messages, start);
        Self::build_outcome(
            messages,
            start,
            &summary,
            "deterministic fallback summary; recent turns retained",
        )
    }

    /// Attempt provider-assisted summarization, falling back to the
    /// deterministic compactor on any provider or empty-summary failure.
    pub async fn compress_with_provider(
        &self,
        provider: &dyn LlmProvider,
        model: &str,
        messages: &[Message],
        context_window: usize,
    ) -> hermes_core::HermesResult<CompressionOutcome> {
        let fallback = self.compress(messages, context_window);
        if !fallback.compressed {
            return Ok(fallback);
        }
        let Some(start) = Self::recent_start(messages, self.config.keep_recent_turns) else {
            return Ok(fallback);
        };

        let mut transcript = String::new();
        for message in &messages[..start] {
            if message.role == Role::System {
                continue;
            }
            transcript.push_str(role_label(message.role));
            transcript.push_str(": ");
            transcript.push_str(&message.content);
            transcript.push('\n');
        }
        let transcript = truncate_head_tail(&transcript, SUMMARY_EXCERPT_CHARS * 3);
        let request = ChatRequest {
            model: model.to_owned(),
            messages: vec![
                Message::system(
                    "Summarize the earlier agent transcript. Preserve decisions, file paths, \
                     unresolved errors, and any tool-call constraints. Reply with plain text only.",
                ),
                Message::user(transcript),
            ],
            tools: Vec::new(),
            max_tokens: Some(1_024),
            temperature: Some(0.0),
            stream: false,
        };

        match hermes_providers::diagnostics::scope_without_turn_trace(
            provider.complete(&request, None),
        )
        .await
        {
            Ok(response) => {
                let summary = response.message.content.trim();
                if summary.is_empty() {
                    Ok(fallback)
                } else {
                    let outcome = Self::build_outcome(
                        messages,
                        start,
                        summary,
                        "provider-assisted summary; recent turns retained",
                    );
                    if outcome.compressed {
                        Ok(outcome)
                    } else {
                        Ok(fallback)
                    }
                }
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "provider compression failed; using deterministic fallback"
                );
                Ok(fallback)
            }
        }
    }

    /// Build an outcome from a summary and a recent-turn boundary.
    fn build_outcome(
        messages: &[Message],
        start: usize,
        summary: &str,
        note: &str,
    ) -> CompressionOutcome {
        let before_messages = messages.len();
        let system_offset = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        let first_user = messages
            .iter()
            .position(|message| message.role == Role::User);
        // In a single-user tool loop, keep the original request ahead of the
        // compressed summary in a single user turn so providers requiring
        // strict role alternation never see consecutive `Role::User` messages.
        let preserve_initial_user = first_user.filter(|index| {
            *index < start
                && messages
                    .get(start)
                    .is_some_and(|message| message.role == Role::Assistant)
                && !messages[*index + 1..start]
                    .iter()
                    .any(|message| message.role == Role::User)
        });
        let mut output = Vec::with_capacity(before_messages.saturating_sub(start) + 3);
        if system_offset == 1 {
            output.push(messages[0].clone());
        }

        let recent = &messages[start..];
        if let Some(index) = preserve_initial_user {
            let mut initial = messages[index].clone();
            if initial.content.is_empty() {
                summary.clone_into(&mut initial.content);
            } else {
                initial.content = format!("{}\n\n{summary}", initial.content);
            }
            output.push(initial);
            output.extend(recent.iter().cloned());
        } else if recent.is_empty() {
            output.push(summary_message(messages, start, summary));
        } else if recent[0].role == Role::User {
            let mut first = recent[0].clone();
            first.content = format!("{summary}\n\n{}", first.content);
            output.push(first);
            output.extend(recent[1..].iter().cloned());
        } else {
            output.push(summary_message(messages, start, summary));
            output.extend(recent.iter().cloned());
        }

        let after_messages = output.len();
        let compressed = !output.is_empty() && after_messages < before_messages;
        if !compressed {
            return Self::unchanged_static(messages, note);
        }
        CompressionOutcome {
            messages: output,
            compressed,
            before_messages,
            after_messages,
            note: note.to_owned(),
        }
    }

    /// Find the first retained message index, adjusted backwards to keep a
    /// tool result together with its assistant tool call.
    ///
    /// Multi-turn transcripts retain the most recent `keep` user turns. A
    /// single-turn transcript with a long assistant/tool loop instead retains
    /// at least `keep * 2` trailing messages, which allows old tool-call pairs
    /// to be summarized without dropping the initial user request.
    fn recent_start(messages: &[Message], keep_recent_turns: usize) -> Option<usize> {
        if messages.len() <= 2 {
            return None;
        }
        let system_offset = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        let user_positions: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(index, message)| (message.role == Role::User).then_some(index))
            .collect();
        let keep = keep_recent_turns.max(1);
        let candidate = if user_positions.len() > keep {
            user_positions[user_positions.len() - keep]
        } else {
            messages.len().saturating_sub(keep.saturating_mul(2))
        };
        let mut start = candidate.max(system_offset.saturating_add(1));
        if start >= messages.len()
            || user_positions
                .first()
                .is_some_and(|first_user| start <= *first_user)
        {
            return None;
        }
        while start > system_offset {
            match messages[start].role {
                Role::Tool => {
                    let call_id = messages[start].tool_call_id.as_deref();
                    if let Some(id) = call_id
                        && let Some(owner) = messages[..start].iter().rposition(|message| {
                            message.role == Role::Assistant
                                && message.tool_calls.iter().any(|call| call.id.as_str() == id)
                        })
                    {
                        start = owner;
                        continue;
                    }
                    start = start.saturating_sub(1);
                }
                Role::Assistant | Role::System | Role::User => break,
            }
        }
        (start > system_offset && start < messages.len()).then_some(start)
    }

    /// Render a deterministic summary of everything before `start`.
    fn render_deterministic_summary(messages: &[Message], start: usize) -> String {
        let mut excerpt = String::new();
        let mut tool_calls = 0_usize;
        for message in &messages[..start] {
            if message.role == Role::System {
                continue;
            }
            tool_calls = tool_calls.saturating_add(message.tool_calls.len());
            excerpt.push_str(role_label(message.role));
            excerpt.push_str(": ");
            excerpt.push_str(&message.content);
            excerpt.push('\n');
            if excerpt.chars().count() > SUMMARY_EXCERPT_CHARS {
                break;
            }
        }
        let excerpt = truncate_head_tail(&excerpt, SUMMARY_EXCERPT_CHARS);
        format!(
            "<compressed_context>\nEarlier conversation compacted: {} messages, {} tool calls.\n{}</compressed_context>",
            messages[..start].len(),
            tool_calls,
            excerpt
        )
    }

    /// Return a clone marked as unchanged without borrowing `self`.
    fn unchanged_static(messages: &[Message], note: &str) -> CompressionOutcome {
        CompressionOutcome {
            messages: messages.to_vec(),
            compressed: false,
            before_messages: messages.len(),
            after_messages: messages.len(),
            note: note.to_owned(),
        }
    }
}

/// Build a deterministic summary user message using an existing timestamp.
fn summary_message(messages: &[Message], start: usize, summary: &str) -> Message {
    let timestamp = messages
        .get(start.saturating_sub(1))
        .map_or_else(chrono::Utc::now, |message| message.created_at);
    let mut message = Message::user(summary.to_owned());
    message.created_at = timestamp;
    message
}

/// Stable lower-case role label used in summaries.
fn role_label(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}
