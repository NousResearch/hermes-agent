//! Depth-bounded subagent delegation with explicit parent/child session lineage.

use hermes_core::{
    AgentEvent, HermesError, HermesResult, Message, Role, SessionId, TokenUsage, truncate_head_tail,
};
use tokio::sync::watch;

use crate::engine::AIAgent;

/// Maximum number of characters returned in a delegated summary.
const MAX_SUMMARY_CHARS: usize = 4_000;

/// Maximum number of characters used in a generated child-session title.
const MAX_TITLE_CHARS: usize = 120;

/// Declarative description of one delegated subagent task.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentSpec {
    /// Short role or task label shown in events and session titles.
    pub role: String,
    /// Task prompt delivered as the child session's first user message.
    pub prompt: String,
    /// Maximum model iterations for the child turn.
    pub max_iterations: usize,
}

/// Structured result of a delegated subagent run.
#[derive(Debug, Clone)]
pub struct SubagentOutcome {
    /// Persisted child session identifier.
    pub child_session_id: SessionId,
    /// Bounded final response or failure summary.
    pub summary: String,
    /// Token usage reported by the child turn.
    pub usage: TokenUsage,
    /// Whether the child completed successfully.
    pub ok: bool,
}

/// Conversion helper allowing delegation callers to pass owned or borrowed IDs.
pub trait IntoSessionId {
    /// Convert `self` into an owned [`SessionId`].
    fn into_session_id(self) -> SessionId;
}

impl IntoSessionId for SessionId {
    fn into_session_id(self) -> SessionId {
        self
    }
}

impl IntoSessionId for &SessionId {
    fn into_session_id(self) -> SessionId {
        self.clone()
    }
}

impl IntoSessionId for String {
    fn into_session_id(self) -> SessionId {
        SessionId(self)
    }
}

impl IntoSessionId for &String {
    fn into_session_id(self) -> SessionId {
        SessionId(self.clone())
    }
}

impl IntoSessionId for &str {
    fn into_session_id(self) -> SessionId {
        SessionId(self.to_owned())
    }
}

/// Run a delegated subagent inside a new child session linked to its parent.
///
/// The function enforces `depth < max_depth`, persists the child session and
/// transcript in the shared [`hermes_storage::StateStore`], emits
/// [`AgentEvent::SubagentUpdated`] with `running`, then `completed` or `failed`,
/// and returns a bounded summary. Turn-level failures are reported through
/// [`SubagentOutcome::ok`] after the failed transcript has been recorded.
pub async fn run_subagent<A, P>(
    agent: A,
    parent_session_id: P,
    spec: SubagentSpec,
    depth: usize,
    max_depth: usize,
    cancel: watch::Receiver<bool>,
) -> HermesResult<SubagentOutcome>
where
    A: AsRef<AIAgent>,
    P: IntoSessionId,
{
    let agent = agent.as_ref();
    let parent_session_id = parent_session_id.into_session_id();

    if depth >= max_depth {
        return Err(HermesError::Validation(format!(
            "delegation depth {depth} would reach max_depth {max_depth}"
        )));
    }
    if *cancel.borrow() {
        return Err(HermesError::Cancelled(
            "subagent delegation cancelled before start".to_owned(),
        ));
    }

    let parent = agent
        .store_handle()
        .get_session(&parent_session_id)?
        .ok_or_else(|| HermesError::NotFound(format!("parent session {parent_session_id}")))?;
    let title = bounded_title(&spec.role);
    let platform = if parent.platform.trim().is_empty() {
        "subagent"
    } else {
        parent.platform.as_str()
    };
    let child = agent.create_child_session(&title, platform, &parent_session_id)?;

    agent.emit_for_session(
        &parent_session_id,
        AgentEvent::SubagentUpdated {
            child_id: child.id.clone(),
            label: spec.role.clone(),
            state: "running".to_owned(),
        },
    );

    let result = agent
        .run_turn_with_delegation_limit(
            &child.id,
            &spec.prompt,
            cancel,
            spec.max_iterations.max(1),
            depth.saturating_add(1),
            max_depth,
        )
        .await;

    match result {
        Ok(outcome) => {
            let summary = if outcome.final_response.trim().is_empty() {
                "Subagent completed without producing a textual summary.".to_owned()
            } else {
                truncate_head_tail(&outcome.final_response, MAX_SUMMARY_CHARS)
            };
            agent.emit_for_session(
                &parent_session_id,
                AgentEvent::SubagentUpdated {
                    child_id: child.id.clone(),
                    label: spec.role.clone(),
                    state: "completed".to_owned(),
                },
            );
            Ok(SubagentOutcome {
                child_session_id: child.id,
                summary,
                usage: outcome.usage,
                ok: true,
            })
        }
        Err(error) => {
            let summary = truncate_head_tail(&error.to_string(), MAX_SUMMARY_CHARS);
            if let Err(record_error) =
                record_failure_transcript(agent, &child.id, &spec.prompt, &summary)
            {
                tracing::warn!(
                    child_session_id = %child.id,
                    %record_error,
                    "failed to persist subagent failure transcript"
                );
            }
            agent.emit_for_session(
                &parent_session_id,
                AgentEvent::SubagentUpdated {
                    child_id: child.id.clone(),
                    label: spec.role.clone(),
                    state: "failed".to_owned(),
                },
            );
            Ok(SubagentOutcome {
                child_session_id: child.id,
                summary,
                usage: TokenUsage::default(),
                ok: false,
            })
        }
    }
}

/// Append a failure record while preserving assistant/tool-call pairing.
fn record_failure_transcript(
    agent: &AIAgent,
    session_id: &SessionId,
    prompt: &str,
    summary: &str,
) -> HermesResult<()> {
    let store = agent.store_handle();
    let mut messages = store.load_messages(session_id)?;

    match messages.last().map(|message| message.role) {
        None | Some(Role::System) => {
            let user = Message::user(prompt);
            store.append_message(session_id, &user)?;
            messages.push(user);
        }
        Some(Role::Assistant) => {
            let pending_calls = messages
                .last()
                .map_or_else(Vec::new, |message| message.tool_calls.clone());
            let had_pending_calls = !pending_calls.is_empty();
            for call in pending_calls {
                let tool = Message::tool_result(
                    call.id,
                    call.name,
                    "Delegated turn interrupted before this tool produced a result.",
                );
                store.append_message(session_id, &tool)?;
                messages.push(tool);
            }
            if !had_pending_calls {
                let user = Message::user(
                    "The delegated model turn failed before producing a final answer.",
                );
                store.append_message(session_id, &user)?;
                messages.push(user);
            }
        }
        Some(Role::User | Role::Tool) => {}
    }

    let failure = Message::assistant(format!("Subagent turn failed: {summary}"), None, Vec::new());
    store.append_message(session_id, &failure)?;
    Ok(())
}

/// Bound and sanitize a generated child-session title.
fn bounded_title(role: &str) -> String {
    let role = role.trim();
    let label = if role.is_empty() { "subagent" } else { role };
    let title = format!("subagent: {label}");
    if title.chars().count() <= MAX_TITLE_CHARS {
        return title;
    }
    let mut bounded: String = title
        .chars()
        .take(MAX_TITLE_CHARS.saturating_sub(3))
        .collect();
    bounded.push_str("...");
    bounded
}
