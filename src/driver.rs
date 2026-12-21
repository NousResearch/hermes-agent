//! In-process `AIAgent` adapter for the terminal UI driver.

use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hermes_agent::{AIAgent, ApprovalHandler, ApprovalRequest};
use hermes_core::{
    AgentEvent, ApprovalChoice, ApprovalMode, HermesError, HermesResult, SecretScope, SessionId,
    TokenUsage, truncate_head_tail,
};
use hermes_security::approval::PreapprovedRegistry;
use hermes_security::{Redactor, RiskLevel};
use hermes_storage::StateStore;
use hermes_tui::{ApprovalsCommand, DriverFuture, TuiDriver, TuiEventReceiver};
use tokio::sync::{RwLock as AsyncRwLock, broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::app::status_event;

const EVENT_CAPACITY: usize = 256;

/// Maximum characters of the redacted command preview in approval prompts.
const APPROVAL_PREVIEW_MAX_CHARS: usize = 2048;

/// Maximum Unicode scalar values accepted for an optional `/fork` label.
const MAX_FORK_LABEL_CHARS: usize = 120;

/// Maximum scheduled jobs rendered inline in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_SUMMARY_JOBS: usize = 5;

/// Maximum characters shown per job name in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_NAME_CHARS: usize = 32;

/// Maximum characters shown per cron schedule expression in [`AgentTuiDriver::cron_summary`].
const MAX_CRON_SCHEDULE_CHARS: usize = 48;

/// Maximum characters preserved in a scrubbed error message returned to the TUI.
const MAX_ERROR_MESSAGE_CHARS: usize = 256;

type PendingApproval = (String, oneshot::Sender<ApprovalChoice>);

/// Human approval broker shared by [`AIAgent`] and [`AgentTuiDriver`].
///
/// The agent side parks in [`InteractiveApprovalHandler::request_approval`]
/// until the terminal side resolves the pending prompt through
/// [`AgentTuiDriver::respond_approval`] or
/// [`AgentTuiDriver::respond_approval_for_call`].  Every pending prompt is
/// announced on the handler's broadcast stream as
/// [`AgentEvent::ApprovalRequested`], and dropping or replacing an unanswered
/// prompt fails closed and denies the invocation instead of hanging the turn
/// forever.
pub struct InteractiveApprovalHandler {
    pending: Arc<Mutex<Option<PendingApproval>>>,
    events: broadcast::Sender<AgentEvent>,
    secrets: Arc<SecretScope>,
    next_call_id: AtomicU64,
}

impl InteractiveApprovalHandler {
    /// Create a broker that redacts approval previews with `secrets`.
    pub fn new(secrets: Arc<SecretScope>) -> Self {
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        Self {
            pending: Arc::new(Mutex::new(None)),
            events,
            secrets,
            next_call_id: AtomicU64::new(1),
        }
    }

    /// Subscribe to [`AgentEvent::ApprovalRequested`] prompts from this handler.
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    /// Park until the terminal answers the pending prompt for `request`.
    ///
    /// A dropped or superseded prompt resolves to [`ApprovalChoice::Deny`].
    async fn prompt(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        let (sender, receiver) = oneshot::channel();
        let call_id = format!(
            "approval-{}",
            self.next_call_id.fetch_add(1, Ordering::Relaxed)
        );
        match self.pending.lock() {
            Ok(mut guard) => *guard = Some((call_id.clone(), sender)),
            Err(poisoned) => *poisoned.into_inner() = Some((call_id.clone(), sender)),
        }
        let preview_value = if request.metadata.is_empty() {
            request.arguments.clone()
        } else {
            serde_json::json!({
                "arguments": request.arguments,
                "approval": request.metadata,
            })
        };
        let preview = truncate_head_tail(
            &Redactor::redact_text(&preview_value.to_string(), Some(self.secrets.as_ref())),
            APPROVAL_PREVIEW_MAX_CHARS,
        );
        let _ = self.events.send(AgentEvent::ApprovalRequested {
            call_id,
            tool: request.tool_name.clone(),
            command_preview: preview,
            risk: risk_label(request.risk).to_owned(),
            reason: request.reason.clone(),
        });
        match receiver.await {
            Ok(choice) => Ok(choice),
            // A dropped sender (superseded prompt, cancelled turn, shutdown)
            // must deny rather than hang the agent forever.
            Err(_dropped) => Ok(ApprovalChoice::Deny),
        }
    }

    /// Resolve the pending prompt with `choice`.
    ///
    /// Returns `false` when no prompt is pending or its awaiting side has
    /// already gone away; both cases leave nothing to answer.
    pub(crate) fn resolve_pending(&self, choice: ApprovalChoice) -> bool {
        let sender = match self.pending.lock() {
            Ok(mut guard) => guard.take().map(|(_, sender)| sender),
            Err(poisoned) => poisoned.into_inner().take().map(|(_, sender)| sender),
        };
        sender.is_some_and(|sender| sender.send(choice).is_ok())
    }

    /// Resolve the pending prompt only when its `call_id` matches.
    ///
    /// Returns `false` and leaves any newer prompt untouched when `call_id`
    /// is stale or no prompt is pending.
    pub(crate) fn resolve_pending_for_call(&self, call_id: &str, choice: ApprovalChoice) -> bool {
        let sender = {
            let mut guard = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if guard
                .as_ref()
                .is_some_and(|(pending_id, _)| pending_id == call_id)
            {
                guard.take().map(|(_, sender)| sender)
            } else {
                None
            }
        };
        sender.is_some_and(|sender| sender.send(choice).is_ok())
    }
}

// The binary does not depend on `async-trait`, so the `ApprovalHandler` methods
// are written directly in the boxed shape `#[async_trait]` generates for the
// trait.  Both entry points park on the same pending prompt.
impl ApprovalHandler for InteractiveApprovalHandler {
    fn request_approval<'life0, 'async_trait>(
        &'life0 self,
        request: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = HermesResult<ApprovalChoice>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
    {
        Box::pin(self.prompt(request))
    }

    fn approve<'life0, 'async_trait>(
        &'life0 self,
        request: ApprovalRequest,
    ) -> Pin<Box<dyn Future<Output = HermesResult<ApprovalChoice>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
    {
        Box::pin(self.prompt(request))
    }
}

/// Object-safe TUI driver backed by an in-process [`AIAgent`].
///
/// The driver owns the active session, cooperative cancellation, and the bridge
/// from the agent's broadcast stream to the TUI's bounded MPSC receiver.
pub struct AgentTuiDriver {
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
    approval: Arc<InteractiveApprovalHandler>,
    secrets: Arc<SecretScope>,
    active_session: AsyncRwLock<SessionId>,
    active_model: AsyncRwLock<String>,
    cancel_tx: watch::Sender<bool>,
    event_rx: AsyncRwLock<Option<mpsc::Receiver<AgentEvent>>>,
    event_tx: mpsc::Sender<AgentEvent>,
    event_bridge: JoinHandle<()>,
    approval_bridge: JoinHandle<()>,
    running: Arc<AtomicBool>,
}

impl AgentTuiDriver {
    /// Wrap an agent and immediately begin forwarding its live event stream.
    ///
    /// `approval` must be the same broker handed to [`AIAgent::new`] so that
    /// approval prompts raised mid-turn reach this driver's event stream and
    /// [`AgentTuiDriver::respond_approval`] can answer them.
    pub fn new(
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        approval: Arc<InteractiveApprovalHandler>,
        secrets: Arc<SecretScope>,
        active_session: SessionId,
    ) -> Self {
        let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
        let mut broadcast_rx = agent.subscribe();
        let bridge_tx = event_tx.clone();
        let event_bridge = tokio::spawn(async move {
            // `approval_bridge` below is the single authoritative emitter of
            // `ApprovalRequested` for interactive TUI sessions so prompts are
            // never delivered twice.
            forward_events(&mut broadcast_rx, &bridge_tx, true).await;
        });
        let mut approval_rx = approval.subscribe();
        let approval_tx = event_tx.clone();
        let approval_bridge = tokio::spawn(async move {
            forward_events(&mut approval_rx, &approval_tx, false).await;
        });
        let (cancel_tx, _cancel_rx) = watch::channel(false);
        let active_model = agent.current_model();
        Self {
            agent,
            store,
            approval,
            secrets,
            active_session: AsyncRwLock::new(active_session),
            active_model: AsyncRwLock::new(active_model),
            cancel_tx,
            event_rx: AsyncRwLock::new(Some(event_rx)),
            event_tx,
            event_bridge,
            approval_bridge,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Announce a newly active session so the TUI state resynchronizes.
    async fn announce_session_switch(
        &self,
        session_id: SessionId,
        title: String,
        usage: TokenUsage,
        notice: String,
    ) -> HermesResult<()> {
        self.event_tx
            .send(status_event("info", &notice))
            .await
            .map_err(|error| HermesError::Protocol(error.to_string()))?;
        self.event_tx
            .send(AgentEvent::SessionSwitched {
                session_id,
                title,
                usage,
            })
            .await
            .map_err(|error| HermesError::Protocol(error.to_string()))
    }

    fn reserve_turn(&self) -> HermesResult<()> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| {
                HermesError::Validation("a turn is already running; steer or cancel it".to_owned())
            })
    }

    fn acquire_idle(&self, reason: &'static str) -> HermesResult<RunningGuard> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| RunningGuard(Arc::clone(&self.running)))
            .map_err(|_| HermesError::Validation(reason.to_owned()))
    }

    fn scrub_inline(&self, text: &str) -> String {
        // Sanitizing strips bidi/control characters, which can reassemble a
        // secret that was split by one. Redact again after sanitizing so the
        // reassembled value never reaches the TUI.
        let redacted = Redactor::redact_text(text, Some(self.secrets.as_ref()));
        let sanitized = sanitize_inline(&redacted);
        Redactor::redact_text(&sanitized, Some(self.secrets.as_ref()))
    }

    fn scrub_error_text(&self, text: &str) -> String {
        let scrubbed = self.scrub_inline(text);
        truncate_inline_chars(&scrubbed, MAX_ERROR_MESSAGE_CHARS).to_owned()
    }

    fn redact_error(&self, error: HermesError) -> HermesError {
        match error {
            HermesError::Config(msg) => HermesError::Config(self.scrub_error_text(&msg)),
            HermesError::Io(err) => HermesError::Io(std::io::Error::new(
                err.kind(),
                self.scrub_error_text(&err.to_string()),
            )),
            HermesError::Serialization(msg) => {
                HermesError::Serialization(self.scrub_error_text(&msg))
            }
            HermesError::NotFound(msg) => HermesError::NotFound(self.scrub_error_text(&msg)),
            HermesError::Security(msg) => HermesError::Security(self.scrub_error_text(&msg)),
            HermesError::Provider(msg) => HermesError::Provider(self.scrub_error_text(&msg)),
            HermesError::Tool(msg) => HermesError::Tool(self.scrub_error_text(&msg)),
            HermesError::Storage(msg) => HermesError::Storage(self.scrub_error_text(&msg)),
            HermesError::Conflict(msg) => HermesError::Conflict(self.scrub_error_text(&msg)),
            HermesError::Protocol(msg) => HermesError::Protocol(self.scrub_error_text(&msg)),
            HermesError::Validation(msg) => HermesError::Validation(self.scrub_error_text(&msg)),
            HermesError::Cancelled(msg) => HermesError::Cancelled(self.scrub_error_text(&msg)),
            HermesError::Timeout(msg) => HermesError::Timeout(self.scrub_error_text(&msg)),
        }
    }

    fn redact_checkpoint_error(&self, error: HermesError) -> HermesError {
        let redacted = self.redact_error(error);
        match redacted {
            HermesError::Tool(_) => {
                tracing::warn!(error = %redacted, "checkpoint operation failed");
                HermesError::Tool("Checkpoint operation failed.".to_owned())
            }
            HermesError::Io(ref err) => {
                let kind = err.kind();
                tracing::warn!(error = %redacted, "checkpoint operation failed");
                HermesError::Io(std::io::Error::new(kind, "Checkpoint operation failed."))
            }
            other => other,
        }
    }
}

/// Clears the turn-in-progress flag when the spawned turn task ends, including
/// on panic or task abort.
struct RunningGuard(Arc<AtomicBool>);

impl Drop for RunningGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl TuiDriver for AgentTuiDriver {
    fn submit_prompt(&self, prompt: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "prompt must not be empty".to_owned(),
                ));
            }
            let session_id = self.active_session.read().await.clone();
            self.reserve_turn()?;
            self.cancel_tx.send_replace(false);

            let agent = Arc::clone(&self.agent);
            let cancel = self.cancel_tx.clone();
            let running = Arc::clone(&self.running);
            tokio::spawn(async move {
                let _running_guard = RunningGuard(running);
                // `AIAgent::run_turn` emits a single redacted `TurnFailed` event
                // on error, so the driver avoids duplicating it here.
                let _ = agent
                    .run_turn(&session_id, &prompt, cancel.subscribe())
                    .await;
            });
            Ok(())
        })
    }

    fn steer(&self, prompt: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "steering instructions must not be empty".to_owned(),
                ));
            }
            let session_id = self.active_session.read().await.clone();
            self.agent.steer_session(&session_id, prompt);
            Ok(())
        })
    }

    fn cancel(&self) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            if let Err(error) = self
                .agent
                .stop_session(&session_id, "session stop requested")
            {
                let error = self.redact_error(error);
                tracing::warn!(%error, "session stop could not be made durable");
            }
            self.cancel_tx.send_replace(true);
            let _ = self
                .event_tx
                .send(status_event("info", "Cancellation requested."))
                .await;
            Ok(())
        })
    }

    fn new_session(&self) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before creating a session")?;
            let session = self
                .agent
                .new_session("TUI session", "tui")
                .map_err(|err| self.redact_error(err))?;
            let title = self.scrub_inline(&session.title);
            let usage = session.usage;
            *self.active_model.write().await = session.model;
            let id = session.id;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            let notice = format!("Started session {}.", self.scrub_inline(id.as_str()));
            self.announce_session_switch(id, title, usage, notice)
                .await
                .map_err(|err| self.redact_error(err))
        })
    }

    fn switch_session(&self, session_id: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before switching sessions")?;
            let id = SessionId(session_id);
            let session = self
                .store
                .get_session(&id)
                .map_err(|err| self.redact_error(err))?
                .ok_or_else(|| {
                    HermesError::NotFound(format!("session {}", self.scrub_inline(id.as_str())))
                })?;
            let title = self.scrub_inline(&session.title);
            let usage = session.usage;
            let message_count = session.message_count;
            *self.active_model.write().await = session.model;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            let notice = format!(
                "Switched to session {} ({message_count} messages).",
                self.scrub_inline(id.as_str())
            );
            self.announce_session_switch(id, title, usage, notice)
                .await
                .map_err(|err| self.redact_error(err))
        })
    }

    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if self.approval.resolve_pending(choice) {
                return Ok(());
            }
            // Nothing to answer: report a clean notice instead of crashing the
            // interface with a spurious approval response.
            let _ = self
                .event_tx
                .send(status_event("warn", "No approval prompt is pending."))
                .await;
            Ok(())
        })
    }

    fn respond_approval_for_call(
        &self,
        call_id: &str,
        choice: ApprovalChoice,
    ) -> DriverFuture<'_, ()> {
        let call_id = call_id.to_owned();
        Box::pin(async move {
            if self.approval.resolve_pending_for_call(&call_id, choice) {
                return Ok(());
            }
            // A stale denial for a superseded call is expected; leave any newer
            // prompt untouched without spamming a warning banner.
            if choice != ApprovalChoice::Deny {
                let _ = self
                    .event_tx
                    .send(status_event(
                        "warn",
                        "No matching approval prompt is pending.",
                    ))
                    .await;
            }
            Ok(())
        })
    }

    fn set_model(&self, model: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            let model = model.trim().to_owned();
            if model.is_empty() {
                return Err(HermesError::Validation(
                    "model identifier must not be empty".to_owned(),
                ));
            }
            let _idle = self.acquire_idle("cancel the active turn before changing the model")?;
            self.agent
                .set_model(model.clone())
                .map_err(|err| self.redact_error(err))?;
            *self.active_model.write().await = model.clone();
            let message = format!("Active model set to {}.", self.scrub_inline(&model));
            self.event_tx
                .send(status_event("info", &message))
                .await
                .map_err(|error| self.redact_error(HermesError::Protocol(error.to_string())))
        })
    }

    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
        Box::pin(async move {
            self.event_rx.write().await.take().ok_or_else(|| {
                HermesError::Protocol("the TUI event stream is already subscribed".to_owned())
            })
        })
    }

    fn undo(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle =
                self.acquire_idle("cancel the active turn before rolling back a checkpoint")?;
            let session_id = self.active_session.read().await.clone();
            let Some(checkpoints) = self.agent.checkpoints() else {
                return Ok(Some(
                    "Checkpoints are not configured for this workspace.".to_owned(),
                ));
            };
            let workspace = &self.agent.agent_config().workspace_root;
            let latest = checkpoints
                .list(workspace, session_id.as_str())
                .await
                .map_err(|err| self.redact_checkpoint_error(err))?
                .into_iter()
                .max_by(|left, right| {
                    left.turn
                        .cmp(&right.turn)
                        .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
                        .then_with(|| left.id.cmp(&right.id))
                });
            let Some(latest) = latest else {
                return Ok(Some("No checkpoints available to roll back.".to_owned()));
            };
            let restored = self
                .agent
                .rollback_checkpoint(&session_id, &latest.id)
                .await
                .map_err(|err| self.redact_checkpoint_error(err))?;
            Ok(Some(format!(
                "Rolled back workspace to checkpoint for turn {}.",
                restored.turn
            )))
        })
    }

    fn fork_session(&self, label: Option<String>) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            // Keep `_idle` held across `announce_session_switch` so no turn can start
            // before `SessionSwitched` is queued on the TUI event stream.
            let _idle = self.acquire_idle("cancel the active turn before forking the session")?;
            let title = validate_fork_label(label)?;
            let source_id = self.active_session.read().await.clone();
            let session = self
                .agent
                .fork_session(&source_id, title.as_deref())
                .map_err(|err| self.redact_error(err))?;
            // Match the gateway fork contract: the child inherits the
            // preapproved-only overlay and its skipped report so the source
            // stops skipping new approval requests once the fork is active.
            self.agent.transfer_preapproved(&source_id, &session.id);
            let title = self.scrub_inline(&session.title);
            let usage = session.usage;
            let message_count = session.message_count;
            *self.active_model.write().await = session.model;
            let id = session.id;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            let notice = format!("Forked session {id} ({message_count} messages).");
            self.announce_session_switch(id, title, usage, notice)
                .await
                .map_err(|err| self.redact_error(err))?;
            // `announce_session_switch` already emitted the status notice.
            Ok(None)
        })
    }

    fn status_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            let model = self.active_model.read().await.clone();
            let state = if self.running.load(Ordering::Acquire) {
                "running"
            } else {
                "idle"
            };
            let count = self
                .store
                .get_session(&session_id)
                .map_err(|err| self.redact_error(err))?
                .map_or_else(
                    || "unknown".to_owned(),
                    |session| session.message_count.to_string(),
                );
            let checkpoints = match self.agent.checkpoints() {
                None => "off".to_owned(),
                Some(manager) => match manager
                    .list(
                        &self.agent.agent_config().workspace_root,
                        session_id.as_str(),
                    )
                    .await
                {
                    Ok(entries) => entries.len().to_string(),
                    Err(_) => "unavailable".to_owned(),
                },
            };
            let mode = if self.agent.plan_mode_enabled() {
                "plan"
            } else {
                "standard"
            };
            let session_display = self.scrub_inline(session_id.as_str());
            let model_display = self.scrub_inline(&model);
            Ok(Some(format!(
                "Session {session_display} | model: {model_display} | state: {state} | \
                 messages: {count} | checkpoints: {checkpoints} | mode: {mode}"
            )))
        })
    }

    fn cron_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let jobs = self
                .store
                .list_cron_jobs()
                .map_err(|err| self.redact_error(err))?;
            if jobs.is_empty() {
                return Ok(Some("Cron: no scheduled jobs.".to_owned()));
            }
            let total = jobs.len();
            let enabled = jobs.iter().filter(|job| job.enabled).count();
            let paused = total.saturating_sub(enabled);
            let mut previews = Vec::with_capacity(total.min(MAX_CRON_SUMMARY_JOBS));
            for job in jobs.iter().take(MAX_CRON_SUMMARY_JOBS) {
                // Intentionally omit `job.prompt`, which may contain sensitive instructions.
                let scrubbed_name = self.scrub_inline(&job.name);
                let trimmed_name =
                    truncate_inline_chars(&scrubbed_name, MAX_CRON_NAME_CHARS).trim();
                let name = if trimmed_name.is_empty() {
                    "unnamed"
                } else {
                    trimmed_name
                };
                let scrubbed_schedule = self.scrub_inline(&job.schedule);
                let schedule =
                    truncate_inline_chars(&scrubbed_schedule, MAX_CRON_SCHEDULE_CHARS).trim();
                let status = if job.enabled { "enabled" } else { "paused" };
                previews.push(format!("{name} ({schedule}, {status})"));
            }
            let noun = if total == 1 { "job" } else { "jobs" };
            let mut summary = format!(
                "Cron: {total} {noun} ({enabled} enabled, {paused} paused): {}",
                previews.join("; ")
            );
            if total > MAX_CRON_SUMMARY_JOBS {
                let _ = write!(summary, " (+{} more)", total - MAX_CRON_SUMMARY_JOBS);
            }
            Ok(Some(summary))
        })
    }

    fn compact(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle =
                self.acquire_idle("cancel the active turn before compacting the session")?;
            let session_id = self.active_session.read().await.clone();
            self.cancel_tx.send_replace(false);
            let cancel = self.cancel_tx.subscribe();
            let outcome = self
                .agent
                .compact_session(&session_id, cancel)
                .await
                .map_err(|err| self.redact_error(err))?;
            let summary = if outcome.compressed {
                format!(
                    "Compacted session: {} -> {} messages.",
                    outcome.before_messages, outcome.after_messages
                )
            } else {
                format!(
                    "Session did not require compaction ({} messages).",
                    outcome.before_messages
                )
            };
            Ok(Some(summary))
        })
    }

    fn set_plan_mode(&self, enabled: bool) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let _idle = self.acquire_idle("cancel the active turn before toggling plan mode")?;
            self.agent
                .set_plan_mode_enabled(enabled)
                .map_err(|err| self.redact_error(err))?;
            let notice = if enabled {
                "Plan mode enabled (read-only tools only)."
            } else {
                "Plan mode disabled (standard mode)."
            };
            Ok(Some(notice.to_owned()))
        })
    }

    fn approvals(&self, command: ApprovalsCommand) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let session_id = self.active_session.read().await.clone();
            match command {
                ApprovalsCommand::Preapproved => {
                    // Session-scoped overlay only: the config file is never
                    // written; the persisted approval mode is consulted solely
                    // to refuse activation under a live bypass.
                    let bypass_live = self.agent.config().approval.mode == ApprovalMode::Yolo;
                    let outcome = self.agent.enable_preapproved(&session_id, bypass_live);
                    let message = if outcome.refused {
                        "Preapproved-only was not enabled because the current profile \
                         uses YOLO approvals. Choose a non-bypass profile first; no \
                         configuration was changed."
                    } else if outcome.changed {
                        "Preapproved-only enabled for this session. Existing explicit \
                         approvals remain allowed; new approval requests will be \
                         skipped. No configuration was changed."
                    } else if self.agent.is_preapproved_active(&session_id) {
                        "Preapproved-only is already active for this session. No \
                         configuration was changed."
                    } else {
                        "Preapproved-only could not be enabled for this session. No \
                         configuration was changed."
                    };
                    Ok(Some(message.to_owned()))
                }
                ApprovalsCommand::Off | ApprovalsCommand::ProfileMode => {
                    let was_active = self.agent.is_preapproved_active(&session_id);
                    let report = self.agent.disable_preapproved(&session_id);
                    let mut message = if was_active {
                        "Preapproved-only disabled for this session.".to_owned()
                    } else {
                        "Preapproved-only was not active for this session.".to_owned()
                    };
                    if matches!(command, ApprovalsCommand::ProfileMode) {
                        message.push_str(" The requested profile mode was not applied.");
                    }
                    message
                        .push_str(" The profile approval mode and config.yaml were not changed.");
                    if let Some(report) = report.filter(|report| report.total > 0) {
                        message.push_str("\n\n");
                        message.push_str(&PreapprovedRegistry::format_human_report(&report));
                    }
                    Ok(Some(message))
                }
            }
        })
    }

    fn hooks_summary(&self) -> DriverFuture<'_, Option<String>> {
        Box::pin(async move {
            let total = self.agent.interceptor_count();
            let has_plan = self.agent.plan_mode().is_some();
            let plan_active = self.agent.plan_mode_enabled();
            let custom = total.saturating_sub(usize::from(has_plan));
            let plan_state = if !has_plan {
                "unconfigured"
            } else if plan_active {
                "enabled"
            } else {
                "disabled"
            };
            Ok(Some(format!(
                "Tool interceptors: {total} total ({custom} custom) | plan gate: {plan_state}"
            )))
        })
    }
}

impl Drop for AgentTuiDriver {
    fn drop(&mut self) {
        self.event_bridge.abort();
        self.approval_bridge.abort();
    }
}

async fn forward_events(
    source: &mut broadcast::Receiver<AgentEvent>,
    destination: &mpsc::Sender<AgentEvent>,
    skip_approval_requested: bool,
) {
    loop {
        match source.recv().await {
            Ok(event) => {
                if skip_approval_requested && matches!(event, AgentEvent::ApprovalRequested { .. })
                {
                    continue;
                }
                if destination.send(event).await.is_err() {
                    break;
                }
            }
            Err(broadcast::error::RecvError::Lagged(skipped)) => {
                tracing::warn!(skipped, "TUI event bridge lagged");
                let event = status_event(
                    "warn",
                    &format!("Skipped {skipped} agent events while recovering the display."),
                );
                if destination.send(event).await.is_err() {
                    break;
                }
            }
            Err(broadcast::error::RecvError::Closed) => break,
        }
    }
}

/// Lower-case wire label for a risk tier, matching
/// [`AgentEvent::ApprovalRequested`].
fn risk_label(risk: RiskLevel) -> &'static str {
    match risk {
        RiskLevel::Low => "low",
        RiskLevel::Medium => "medium",
        RiskLevel::High => "high",
        RiskLevel::Critical => "critical",
    }
}

const fn is_bidi_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn sanitize_inline(text: &str) -> String {
    text.chars()
        .filter(|ch| !ch.is_control() && !is_bidi_char(*ch))
        .collect()
}

fn truncate_inline_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

fn validate_fork_label(label: Option<String>) -> HermesResult<Option<String>> {
    let Some(raw) = label else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_control() || is_bidi_char(ch))
    {
        return Err(HermesError::Validation(
            "fork label must not contain control or bidi characters".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_FORK_LABEL_CHARS {
        return Err(HermesError::Validation(format!(
            "fork label must be at most {MAX_FORK_LABEL_CHARS} characters"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_agent::PlanMode;
    use serde_json::json;
    use tempfile::{TempDir, tempdir};

    use super::*;

    fn sample_request(tool: &str) -> ApprovalRequest {
        ApprovalRequest {
            session_id: SessionId("session-1".to_owned()),
            tool_name: tool.to_owned(),
            arguments: json!({ "cmd": "ls" }),
            metadata: serde_json::Map::new(),
            reason: "gated".to_owned(),
            risk: RiskLevel::High,
            request_id: None,
            allow_always: true,
            allow_session: true,
            audience: hermes_core::ApprovalAudience::default(),
        }
    }

    async fn recv_call_id(events: &mut broadcast::Receiver<AgentEvent>) -> String {
        loop {
            if let AgentEvent::ApprovalRequested { call_id, .. } = events.recv().await.unwrap() {
                return call_id;
            }
        }
    }

    #[tokio::test]
    async fn resolve_pending_for_call_ignores_stale_call_id_and_resolves_matching() {
        let handler = Arc::new(InteractiveApprovalHandler::new(Arc::new(
            SecretScope::in_memory(),
        )));
        let mut events = handler.subscribe();

        let h_a = Arc::clone(&handler);
        let task_a = tokio::spawn(async move { h_a.request_approval(sample_request("a")).await });
        let call_a = recv_call_id(&mut events).await;

        let h_b = Arc::clone(&handler);
        let task_b = tokio::spawn(async move { h_b.request_approval(sample_request("b")).await });
        let call_b = recv_call_id(&mut events).await;
        assert_ne!(call_a, call_b);

        // Superseding prompt A drops its sender so A resolves to Deny.
        assert_eq!(task_a.await.unwrap().unwrap(), ApprovalChoice::Deny);

        // Stale call_id A (deny or approve) must never resolve pending prompt B.
        assert!(!handler.resolve_pending_for_call(&call_a, ApprovalChoice::Deny));
        assert!(!handler.resolve_pending_for_call(&call_a, ApprovalChoice::ApproveOnce));
        assert!(!task_b.is_finished());

        // Matching call_id B resolves B.
        assert!(handler.resolve_pending_for_call(&call_b, ApprovalChoice::ApproveOnce));
        assert_eq!(task_b.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);

        // Fallback resolve_pending still works when no call_id is provided.
        let h_c = Arc::clone(&handler);
        let task_c = tokio::spawn(async move { h_c.request_approval(sample_request("c")).await });
        let _ = recv_call_id(&mut events).await;
        assert!(handler.resolve_pending(ApprovalChoice::ApproveSession));
        assert_eq!(
            task_c.await.unwrap().unwrap(),
            ApprovalChoice::ApproveSession
        );
    }

    struct DriverFixture {
        _dir: TempDir,
        workspace: std::path::PathBuf,
        store: Arc<StateStore>,
        checkpoints: Option<Arc<hermes_agent::CheckpointManager>>,
        session_id: SessionId,
        driver: AgentTuiDriver,
    }

    fn make_driver(with_checkpoints: bool, secrets: SecretScope) -> DriverFixture {
        make_driver_with_plan_mode(with_checkpoints, secrets, None)
    }

    fn make_driver_with_plan_mode(
        with_checkpoints: bool,
        secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
    ) -> DriverFixture {
        make_driver_with_config(
            with_checkpoints,
            secrets,
            plan_mode,
            hermes_core::HermesConfig::default(),
        )
    }

    /// Build a driver fixture whose agent runs with a caller-provided base config.
    fn make_driver_with_config(
        with_checkpoints: bool,
        mut secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
        config: hermes_core::HermesConfig,
    ) -> DriverFixture {
        let dir = tempdir().unwrap();
        let home_root = dir.path().join("home");
        let home = hermes_core::HermesHome::new(home_root.clone(), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(hermes_skills::SkillManager::new(&home, Vec::new()));
        let _ = secrets.set("TEST_DRIVER_SECRET", "sk-driver-secret-987654");
        let secrets = Arc::new(secrets);
        let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(&secrets)));
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(Vec::new()));
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(workspace.clone()));
        let background = Arc::new(hermes_terminal::BackgroundProcessRegistry::new(&workspace));
        let mut agent = AIAgent::new(
            hermes_agent::AgentConfig {
                config,
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home,
            },
            provider,
            Arc::new(hermes_tools::build_default_registry()),
            Arc::clone(&store),
            skills,
            Arc::clone(&secrets),
            Arc::clone(&approval) as Arc<dyn ApprovalHandler>,
            terminal,
            background,
            Vec::new(),
        )
        .unwrap();
        let checkpoints = if with_checkpoints {
            let manager = Arc::new(hermes_agent::CheckpointManager::new(home_root, 10).unwrap());
            agent = agent.with_checkpoints(Arc::clone(&manager));
            Some(manager)
        } else {
            None
        };
        if let Some(mode) = plan_mode {
            agent = agent.with_plan_mode(mode);
        }
        let session = agent.new_session("Driver test", "tui").unwrap();
        let agent = Arc::new(agent);
        let driver = AgentTuiDriver::new(
            agent,
            Arc::clone(&store),
            approval,
            secrets,
            session.id.clone(),
        );
        DriverFixture {
            _dir: dir,
            workspace,
            store,
            checkpoints,
            session_id: session.id,
            driver,
        }
    }

    #[tokio::test]
    async fn driver_fork_session_switches_copies_messages_and_validates() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        fixture
            .store
            .append_message(&fixture.session_id, &hermes_core::Message::user("hello"))
            .unwrap();

        // Active turn blocks forking without clearing the flag.
        fixture.driver.running.store(true, Ordering::Release);
        let busy = fixture
            .driver
            .fork_session(Some("branch".to_owned()))
            .await
            .unwrap_err();
        assert!(matches!(busy, HermesError::Validation(_)));
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);

        // Control chars, bidi overrides, and oversized labels are rejected.
        for bad in ["bad\x1bname", "bad\u{202E}name", &"a".repeat(121)] {
            let err = fixture
                .driver
                .fork_session(Some(bad.to_owned()))
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "bad={bad:?}");
        }
        assert_eq!(
            *fixture.driver.active_session.read().await,
            fixture.session_id
        );

        // Valid label trims, returns Ok(None) (notice emitted once via event stream), and switches.
        assert_eq!(
            fixture
                .driver
                .fork_session(Some("  feature-branch  ".to_owned()))
                .await
                .unwrap(),
            None
        );
        let forked_id = fixture.driver.active_session.read().await.clone();
        assert_ne!(forked_id, fixture.session_id);
        let forked_meta = fixture.store.get_session(&forked_id).unwrap().unwrap();
        assert_eq!(forked_meta.title, "feature-branch");
        assert_eq!(forked_meta.message_count, 2);

        let first_event = events.recv().await.unwrap();
        assert!(matches!(
            first_event,
            AgentEvent::Status { ref level, ref message }
                if level == "info" && message.contains(forked_id.as_str())
        ));
        let second_event = events.recv().await.unwrap();
        assert!(matches!(
            second_event,
            AgentEvent::SessionSwitched { ref session_id, ref title, .. }
                if *session_id == forked_id && title == "feature-branch"
        ));

        // Whitespace-only label falls back to default fork title.
        assert_eq!(
            fixture
                .driver
                .fork_session(Some("   ".to_owned()))
                .await
                .unwrap(),
            None
        );
        let second_id = fixture.driver.active_session.read().await.clone();
        let second_meta = fixture.store.get_session(&second_id).unwrap().unwrap();
        assert_eq!(second_meta.title, "feature-branch (fork)");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_fork_transfers_preapproved_state_to_child_session() {
        let fixture = make_driver(false, SecretScope::in_memory());
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(enabled.contains("Preapproved-only enabled"), "{enabled}");
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Forking moves the overlay to the child so the source is not left
        // skipping approval requests for a session the user has left.
        fixture.driver.fork_session(None).await.unwrap();
        let child_id = fixture.driver.active_session.read().await.clone();
        assert_ne!(child_id, fixture.session_id);
        assert!(fixture.driver.agent.is_preapproved_active(&child_id));
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );
    }

    #[tokio::test]
    async fn driver_undo_handles_unconfigured_busy_empty_and_latest_checkpoint() {
        let plain = make_driver(false, SecretScope::in_memory());
        plain.driver.running.store(true, Ordering::Release);
        let busy = plain.driver.undo().await.unwrap_err();
        assert!(matches!(busy, HermesError::Validation(_)));
        plain.driver.running.store(false, Ordering::Release);
        assert_eq!(
            plain.driver.undo().await.unwrap().as_deref(),
            Some("Checkpoints are not configured for this workspace.")
        );

        let fixture = make_driver(true, SecretScope::in_memory());
        let git_ok = std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|output| output.status.success());
        if !git_ok {
            return;
        }
        assert_eq!(
            fixture.driver.undo().await.unwrap().as_deref(),
            Some("No checkpoints available to roll back.")
        );

        let file = fixture.workspace.join("note.txt");
        let manager = fixture.checkpoints.as_ref().unwrap();
        std::fs::write(&file, "v1").unwrap();
        manager
            .snapshot(&fixture.workspace, fixture.session_id.as_str(), 1, "first")
            .await
            .unwrap();
        std::fs::write(&file, "v2").unwrap();
        manager
            .snapshot(&fixture.workspace, fixture.session_id.as_str(), 2, "second")
            .await
            .unwrap();
        std::fs::write(&file, "v3").unwrap();

        let notice = fixture.driver.undo().await.unwrap().unwrap();
        assert_eq!(notice, "Rolled back workspace to checkpoint for turn 2.");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v2");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_status_summary_and_plan_mode_behave_safely() {
        let fixture = make_driver(true, SecretScope::in_memory());
        fixture
            .store
            .append_message(&fixture.session_id, &hermes_core::Message::user("hi"))
            .unwrap();
        let idle = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(idle.contains(fixture.session_id.as_str()), "{idle}");
        assert!(idle.contains("state: idle"), "{idle}");
        assert!(idle.contains("messages: 2"), "{idle}");
        assert!(idle.contains("checkpoints: 0"), "{idle}");
        assert!(idle.contains("mode: standard"), "{idle}");

        fixture.driver.running.store(true, Ordering::Release);
        let running = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(running.contains("state: running"), "{running}");
        fixture.driver.running.store(false, Ordering::Release);

        // Unconfigured checkpoints report `off`, and registered secrets are scrubbed.
        let plain = make_driver(false, SecretScope::in_memory());
        *plain.driver.active_model.write().await = "gpt-sk-driver-secret-987654\u{202E}".to_owned();
        let plain_status = plain.driver.status_summary().await.unwrap().unwrap();
        assert!(plain_status.contains("checkpoints: off"), "{plain_status}");
        assert!(!plain_status.contains("sk-driver-secret-987654"));
        assert!(!plain_status.contains('\u{202E}'));

        // `set_plan_mode` remains fail-closed when no gate is configured.
        let err = fixture.driver.set_plan_mode(true).await.unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(err.to_string().contains("not configured"), "{err}");
    }

    #[tokio::test]
    async fn driver_hooks_summary_and_plan_mode_reflect_configured_gate() {
        let plain = make_driver(false, SecretScope::in_memory());
        assert_eq!(
            plain.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 0 total (0 custom) | plan gate: unconfigured")
        );

        let fixture = make_driver_with_plan_mode(
            false,
            SecretScope::in_memory(),
            Some(Arc::new(PlanMode::default())),
        );
        // `PlanMode::default()` starts disabled even though the gate is installed.
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: disabled")
        );
        let initial = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(initial.contains("mode: standard"), "{initial}");

        let enabled = fixture.driver.set_plan_mode(true).await.unwrap().unwrap();
        assert_eq!(enabled, "Plan mode enabled (read-only tools only).");
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: enabled")
        );
        let active = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(active.contains("mode: plan"), "{active}");

        let disabled = fixture.driver.set_plan_mode(false).await.unwrap().unwrap();
        assert_eq!(disabled, "Plan mode disabled (standard mode).");
        assert_eq!(
            fixture.driver.hooks_summary().await.unwrap().as_deref(),
            Some("Tool interceptors: 1 total (0 custom) | plan gate: disabled")
        );
        let standard = fixture.driver.status_summary().await.unwrap().unwrap();
        assert!(standard.contains("mode: standard"), "{standard}");
    }

    #[tokio::test]
    async fn driver_approvals_toggles_session_preapproved_without_config_writes() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let config_file = fixture.driver.agent.agent_config().home.config_file();

        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );
        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(
            enabled.contains("Preapproved-only enabled for this session."),
            "{enabled}"
        );
        assert!(
            enabled.contains("No configuration was changed."),
            "{enabled}"
        );
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Repeating the enable is idempotent and reports the already-active state.
        let again = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(again.contains("already active"), "{again}");
        assert!(
            fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Profile-mode words disable the overlay and never touch the profile mode.
        let profile = fixture
            .driver
            .approvals(ApprovalsCommand::ProfileMode)
            .await
            .unwrap()
            .unwrap();
        assert!(
            profile.contains("Preapproved-only disabled for this session."),
            "{profile}"
        );
        assert!(
            profile.contains("The requested profile mode was not applied."),
            "{profile}"
        );
        assert!(
            profile.contains("The profile approval mode and config.yaml were not changed."),
            "{profile}"
        );
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Disabling again reports the inactive state without a skipped report.
        let off = fixture
            .driver
            .approvals(ApprovalsCommand::Off)
            .await
            .unwrap()
            .unwrap();
        assert!(off.contains("was not active for this session."), "{off}");
        assert!(!off.contains('\n'), "{off}");
        assert!(
            !fixture
                .driver
                .agent
                .is_preapproved_active(&fixture.session_id)
        );

        // Every transition stayed session-scoped: the config file was never written.
        assert!(!config_file.exists());

        // A bypass profile refuses activation without changing anything.
        let mut yolo_config = hermes_core::HermesConfig::default();
        yolo_config.approval.mode = ApprovalMode::Yolo;
        let bypass = make_driver_with_config(false, SecretScope::in_memory(), None, yolo_config);
        let refused = bypass
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(refused.contains("YOLO"), "{refused}");
        assert!(
            !bypass
                .driver
                .agent
                .is_preapproved_active(&bypass.session_id)
        );
        assert!(
            !bypass
                .driver
                .agent
                .agent_config()
                .home
                .config_file()
                .exists()
        );
    }

    #[tokio::test]
    async fn driver_compact_and_plan_mode_reject_busy_turns() {
        let fixture = make_driver(false, SecretScope::in_memory());
        fixture.driver.running.store(true, Ordering::Release);

        let compact_err = fixture.driver.compact().await.unwrap_err();
        assert!(matches!(&compact_err, HermesError::Validation(_)));
        assert!(
            compact_err
                .to_string()
                .contains("before compacting the session"),
            "{compact_err}"
        );

        let plan_err = fixture.driver.set_plan_mode(true).await.unwrap_err();
        assert!(matches!(&plan_err, HermesError::Validation(_)));
        assert!(
            plan_err.to_string().contains("before toggling plan mode"),
            "{plan_err}"
        );
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);
    }

    #[tokio::test]
    async fn driver_compact_reports_short_missing_and_compacted_sessions() {
        let fixture = make_driver(false, SecretScope::in_memory());

        let short = fixture.driver.compact().await.unwrap().unwrap();
        assert!(short.contains("did not require compaction"), "{short}");
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let missing_id = SessionId("missing-compact-session".to_owned());
        *fixture.driver.active_session.write().await = missing_id;
        let not_found = fixture.driver.compact().await.unwrap_err();
        assert!(matches!(not_found, HermesError::NotFound(_)));
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        *fixture.driver.active_session.write().await = fixture.session_id.clone();

        for index in 1..=5 {
            fixture
                .store
                .append_message(
                    &fixture.session_id,
                    &hermes_core::Message::assistant(format!("a-{index}"), None, Vec::new()),
                )
                .unwrap();
            fixture
                .store
                .append_message(
                    &fixture.session_id,
                    &hermes_core::Message::user(format!("u-{index}")),
                )
                .unwrap();
        }
        let before = fixture.store.load_messages(&fixture.session_id).unwrap();
        assert_eq!(before.len(), 11);
        let compacted = fixture.driver.compact().await.unwrap().unwrap();
        assert!(compacted.starts_with("Compacted session: "), "{compacted}");
        assert!(compacted.contains(" -> "), "{compacted}");
        let after = fixture.store.load_messages(&fixture.session_id).unwrap();
        assert!(after.len() < before.len());
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_cron_summary_formats_counts_caps_entries_and_hides_prompts() {
        let fixture = make_driver(false, SecretScope::in_memory());
        assert_eq!(
            fixture.driver.cron_summary().await.unwrap().as_deref(),
            Some("Cron: no scheduled jobs.")
        );

        let now = time::OffsetDateTime::now_utc();
        for index in 0..7 {
            let name = if index == 0 {
                format!("alpha\u{009B}\u{202E}-{}", "x".repeat(40))
            } else {
                format!("job-name-{index}")
            };
            fixture
                .store
                .upsert_cron_job(&hermes_storage::CronJobRecord {
                    id: format!("job-{index}"),
                    name,
                    schedule: format!("0 {index} * * *"),
                    prompt: "TOP_SECRET_OPERATOR_PROMPT_XYZ".to_owned(),
                    platform: "cron".to_owned(),
                    target: None,
                    enabled: index < 4,
                    next_run_at: None,
                    last_run_at: None,
                    last_status: None,
                    created_at: now,
                })
                .unwrap();
        }

        let summary = fixture.driver.cron_summary().await.unwrap().unwrap();
        assert!(
            summary.starts_with("Cron: 7 jobs (4 enabled, 3 paused): "),
            "{summary}"
        );
        assert!(summary.contains("(+2 more)"), "{summary}");
        assert!(summary.contains("alpha-xxxxxxxxxxxxxxxxxxxxxxxxxx (0 0 * * *, enabled)"));
        assert!(!summary.contains("xxxxxxxxxxxxxxxxxxxxxxxxxxx"));
        assert!(summary.contains("job-name-4 (0 4 * * *, paused)"));
        assert!(!summary.contains("job-name-5"));
        assert!(!summary.contains("job-name-6"));
        assert!(!summary.contains("TOP_SECRET_OPERATOR_PROMPT_XYZ"));
        assert!(!summary.contains('\u{009B}'));
        assert!(!summary.contains('\u{202E}'));
    }

    #[tokio::test]
    async fn driver_redact_error_scrubs_opaque_secrets_and_fork_title() {
        let mut secrets = SecretScope::in_memory();
        let opaque = "opaque-driver-secret-xyz";
        secrets.set("OPAQUE_TEST_TOKEN", opaque).unwrap();
        let fixture = make_driver(true, secrets);
        let mut events = fixture.driver.subscribe_events().await.unwrap();

        // Direct `redact_error` replaces opaque secrets, strips controls/bidi, and caps at 256.
        let boundary = format!("{} {opaque} tail", "a".repeat(250));
        let HermesError::Storage(msg) = fixture.driver.redact_error(HermesError::Storage(boundary))
        else {
            panic!("expected Storage variant");
        };
        assert_eq!(msg.chars().count(), MAX_ERROR_MESSAGE_CHARS);
        assert!(msg.contains("[RED"), "{msg}");
        assert!(!msg.contains("opaque"), "{msg}");

        let HermesError::Io(io_err) =
            fixture
                .driver
                .redact_error(HermesError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("denied {opaque}\u{009B}\u{202E}"),
                )))
        else {
            panic!("expected Io variant");
        };
        assert_eq!(io_err.kind(), std::io::ErrorKind::PermissionDenied);
        assert_eq!(io_err.to_string(), "denied [REDACTED]");

        // Checkpoint `Tool`/`Io` errors collapse to a static safe message; `Conflict` is preserved.
        let HermesError::Tool(tool_msg) = fixture
            .driver
            .redact_checkpoint_error(HermesError::Tool(format!("git failed: /srv/{opaque}")))
        else {
            panic!("expected Tool variant");
        };
        assert_eq!(tool_msg, "Checkpoint operation failed.");

        let HermesError::Io(cp_io) =
            fixture
                .driver
                .redact_checkpoint_error(HermesError::Io(std::io::Error::other(format!(
                    "/srv/{opaque}"
                ))))
        else {
            panic!("expected Io variant");
        };
        assert_eq!(cp_io.to_string(), "Checkpoint operation failed.");

        let HermesError::Conflict(conflict_msg) = fixture
            .driver
            .redact_checkpoint_error(HermesError::Conflict(format!("busy {opaque}")))
        else {
            panic!("expected Conflict variant");
        };
        assert_eq!(conflict_msg, "busy [REDACTED]");

        // Inherited session titles are scrubbed before emission in `SessionSwitched`.
        fixture
            .store
            .rename_session(&fixture.session_id, &format!("work {opaque}\u{009B}"))
            .unwrap();
        fixture.driver.fork_session(None).await.unwrap();
        let _ = events.recv().await.unwrap();
        let switched = events.recv().await.unwrap();
        assert!(
            matches!(
                switched,
                AgentEvent::SessionSwitched { ref title, .. }
                    if title.contains("[REDACTED]")
                        && !title.contains(opaque)
                        && !title.contains('\u{009B}')
            ),
            "{switched:?}"
        );

        // `fork_session` and `undo` error paths redact opaque secrets.
        *fixture.driver.active_session.write().await =
            SessionId(format!("missing-{opaque}\u{202E}"));
        let fork_err = fixture.driver.fork_session(None).await.unwrap_err();
        assert!(fork_err.to_string().contains("[REDACTED]"), "{fork_err}");
        assert!(!fork_err.to_string().contains(opaque), "{fork_err}");
        assert!(!fork_err.to_string().contains('\u{202E}'), "{fork_err}");

        // Removing the workspace makes `undo` preserve `NotFound` without leaking path or secret.
        std::fs::remove_dir_all(&fixture.workspace).unwrap();
        let undo_err = fixture.driver.undo().await.unwrap_err();
        let undo_text = undo_err.to_string();
        assert!(matches!(undo_err, HermesError::NotFound(_)), "{undo_text}");
        assert!(!undo_text.contains(opaque), "{undo_text}");
        assert!(
            !undo_text.contains(&fixture.workspace.display().to_string()),
            "{undo_text}"
        );
    }

    #[tokio::test]
    async fn driver_new_switch_and_model_commands_reject_busy_and_scrub_displayed_text() {
        let mut secrets = SecretScope::in_memory();
        let opaque = "opaque-driver-command-secret-4b1c";
        secrets.set("OPAQUE_COMMAND_TOKEN", opaque).unwrap();
        let fixture = make_driver(false, secrets);
        let mut events = fixture.driver.subscribe_events().await.unwrap();

        // Busy turns are rejected by every command without clearing the flag.
        fixture.driver.running.store(true, Ordering::Release);
        for error in [
            fixture.driver.new_session().await.unwrap_err(),
            fixture
                .driver
                .switch_session(fixture.session_id.0.clone())
                .await
                .unwrap_err(),
            fixture
                .driver
                .set_model("unused-model".to_owned())
                .await
                .unwrap_err(),
        ] {
            assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        }
        assert!(fixture.driver.running.load(Ordering::Acquire));
        fixture.driver.running.store(false, Ordering::Release);

        // Stored titles carrying the secret plus control and bidi characters
        // are scrubbed before the switch is announced to the TUI.
        fixture
            .store
            .rename_session(
                &fixture.session_id,
                &format!("work {opaque}\u{009B}\u{202E}"),
            )
            .unwrap();
        fixture
            .driver
            .switch_session(fixture.session_id.0.clone())
            .await
            .unwrap();
        let notice = events.recv().await.unwrap();
        assert!(
            matches!(
                &notice,
                AgentEvent::Status { message, .. }
                    if !message.contains(opaque) && !message.contains('\u{202E}')
            ),
            "{notice:?}"
        );
        let switched = events.recv().await.unwrap();
        assert!(
            matches!(
                &switched,
                AgentEvent::SessionSwitched { title, .. }
                    if title.contains("[REDACTED]") && !title.contains(opaque)
                        && !title.contains('\u{009B}') && !title.contains('\u{202E}')
            ),
            "{switched:?}"
        );

        // Unknown session ids carrying the secret are scrubbed in the error.
        let missing = format!("missing-{opaque}\u{202E}");
        let switch_err = fixture.driver.switch_session(missing).await.unwrap_err();
        let switch_text = switch_err.to_string();
        assert!(
            matches!(switch_err, HermesError::NotFound(_)),
            "{switch_text}"
        );
        assert!(switch_text.contains("[REDACTED]"), "{switch_text}");
        assert!(!switch_text.contains(opaque), "{switch_text}");
        assert!(!switch_text.contains('\u{202E}'), "{switch_text}");

        // The model notice is scrubbed even though the raw identifier is kept
        // for subsequent agent requests.
        fixture
            .driver
            .set_model(format!("gpt-{opaque}\u{202E}"))
            .await
            .unwrap();
        let model_notice = events.recv().await.unwrap();
        assert!(
            matches!(
                &model_notice,
                AgentEvent::Status { message, .. }
                    if message.contains("[REDACTED]") && !message.contains(opaque)
                        && !message.contains('\u{202E}')
            ),
            "{model_notice:?}"
        );

        // A fresh session is announced with its title and id notice intact.
        fixture.driver.new_session().await.unwrap();
        let new_notice = events.recv().await.unwrap();
        let new_id = fixture.driver.active_session.read().await.clone();
        assert!(
            matches!(
                &new_notice,
                AgentEvent::Status { message, .. } if message.contains(new_id.as_str())
            ),
            "{new_notice:?}"
        );
        let new_switched = events.recv().await.unwrap();
        assert!(
            matches!(
                &new_switched,
                AgentEvent::SessionSwitched { title, .. } if title == "TUI session"
            ),
            "{new_switched:?}"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn scrub_inline_redacts_secret_reassembled_by_bidi_stripping() {
        let secret = ["tok", "en_", "9f8e7d6c5b4a"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("SPLIT_TEST_TOKEN", &secret).unwrap();
        let fixture = make_driver(false, secrets);

        // The bidi control character splits the registered secret so the first
        // redaction pass cannot match; sanitizing removes it and reassembles
        // the value, which the second redaction pass must catch.
        let input = format!("prefix {}\u{202E}{} suffix", &secret[..3], &secret[3..]);
        let scrubbed = fixture.driver.scrub_inline(&input);

        assert!(!scrubbed.contains(&secret), "{scrubbed}");
        assert!(!scrubbed.contains('\u{202E}'), "{scrubbed}");
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
    }
}
