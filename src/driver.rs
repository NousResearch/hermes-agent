//! In-process `AIAgent` adapter for the terminal UI driver.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use hermes_agent::{AIAgent, ApprovalHandler, ApprovalRequest};
use hermes_core::{
    AgentEvent, ApprovalChoice, ApprovalMode, HermesError, HermesResult, SecretScope, SessionId,
    SessionMetadata, TokenUsage,
};
use hermes_security::approval::PreapprovedRegistry;
use hermes_security::{Redactor, RiskLevel};
use hermes_storage::StateStore;
use hermes_tui::{ApprovalsCommand, DriverFuture, TuiDriver, TuiEventReceiver};
use tokio::sync::{Mutex as AsyncMutex, RwLock as AsyncRwLock, broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::app::status_event;

const EVENT_CAPACITY: usize = 256;

/// Maximum characters of the redacted command preview in approval prompts.
const APPROVAL_PREVIEW_MAX_CHARS: usize = 2048;

/// Maximum characters reserved for approval metadata inside the command preview.
const APPROVAL_METADATA_MAX_CHARS: usize = 512;

/// Maximum serialized bytes kept intact before switching to head+tail bounds.
const APPROVAL_SERIALIZE_FULL_MAX_BYTES: usize = 256 * 1024;

/// Serialized head and tail byte budgets retained once the full-buffer cap is
/// exceeded.
const APPROVAL_SERIALIZE_HEAD_BYTES: usize = 16 * 1024;
const APPROVAL_SERIALIZE_TAIL_BYTES: usize = 16 * 1024;

/// Separator placed between the arguments preview and approval metadata.
const APPROVAL_METADATA_SEPARATOR: &str = " | approval: ";

/// Inline marker used when truncating a single-line field; it contains spaces
/// and ASCII punctuation only so truncation never reintroduces control
/// characters or newlines.
const INLINE_TRUNCATION_MARKER: &str = " [... truncated ...] ";

/// Maximum characters kept for the tool name in approval prompts.
const APPROVAL_TOOL_MAX_CHARS: usize = 128;

/// Maximum characters retained by the two-pass inline redaction pipeline for
/// ordinary status and error strings.
const MAX_SCRUB_INPUT_CHARS: usize = 4096;

/// Default time to wait for a human approval decision before failing closed.
const APPROVAL_RESPONSE_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum time a control method waits to queue a state-synchronizing event
/// when the TUI event channel is full.
const EVENT_DELIVERY_TIMEOUT: Duration = Duration::from_millis(250);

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
/// Concurrent prompts are serialized so a second gated tool call waits for the
/// active prompt instead of overwriting it. Prompts reach the driver over a
/// lossless MPSC path and the observer broadcast; dropped, cancelled, or timed
/// out prompts fail closed to [`ApprovalChoice::Deny`].
pub struct InteractiveApprovalHandler {
    pending: Arc<Mutex<Option<PendingApproval>>>,
    prompt_gate: AsyncMutex<()>,
    events: broadcast::Sender<AgentEvent>,
    driver_events: Mutex<Option<mpsc::UnboundedSender<AgentEvent>>>,
    secrets: Arc<SecretScope>,
    next_call_id: AtomicU64,
    response_timeout: Duration,
}

impl InteractiveApprovalHandler {
    /// Create a broker that redacts approval previews with `secrets`.
    pub fn new(secrets: Arc<SecretScope>) -> Self {
        Self::with_response_timeout(secrets, APPROVAL_RESPONSE_TIMEOUT)
    }

    pub(crate) fn with_response_timeout(
        secrets: Arc<SecretScope>,
        response_timeout: Duration,
    ) -> Self {
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        Self {
            pending: Arc::new(Mutex::new(None)),
            prompt_gate: AsyncMutex::new(()),
            events,
            driver_events: Mutex::new(None),
            secrets,
            next_call_id: AtomicU64::new(1),
            response_timeout,
        }
    }

    /// Subscribe to [`AgentEvent::ApprovalRequested`] observer broadcasts.
    #[cfg(test)]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events.subscribe()
    }

    pub(crate) fn subscribe_driver(&self) -> mpsc::UnboundedReceiver<AgentEvent> {
        let (sender, receiver) = mpsc::unbounded_channel();
        *self
            .driver_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(sender);
        receiver
    }

    /// Park until the terminal answers `request`; concurrent callers serialize
    /// on `prompt_gate` and dropped or timed-out prompts deny.
    async fn prompt(&self, request: ApprovalRequest) -> HermesResult<ApprovalChoice> {
        let _serialized = self.prompt_gate.lock().await;
        let (sender, receiver) = oneshot::channel();
        let next_id = self.next_call_id.fetch_add(1, Ordering::Relaxed);
        let call_id = format!("approval-{next_id}");
        {
            let mut guard = self
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // The gate makes an active occupant unreachable; a closed sender is
            // a cancelled prompt and may be replaced. Fail closed otherwise.
            if guard
                .as_ref()
                .is_some_and(|(_, pending)| !pending.is_closed())
            {
                return Ok(ApprovalChoice::Deny);
            }
            *guard = Some((call_id.clone(), sender));
        }

        let scrub = |text: &str, max| scrub_approval_text(text, self.secrets.as_ref(), max);
        let command_preview = format_approval_preview(&request, self.secrets.as_ref());
        let tool = scrub(&request.tool_name, APPROVAL_TOOL_MAX_CHARS);
        let reason = scrub(&request.reason, MAX_ERROR_MESSAGE_CHARS);
        let event = AgentEvent::ApprovalRequested {
            call_id: call_id.clone(),
            tool,
            command_preview,
            risk: risk_label(request.risk).to_owned(),
            reason,
        };
        let driver_sender = self
            .driver_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(sender) = driver_sender {
            let _ = sender.send(event.clone());
        }
        let _ = self.events.send(event);

        match tokio::time::timeout(self.response_timeout, receiver).await {
            Ok(Ok(choice)) => Ok(choice),
            Ok(Err(_dropped)) => Ok(ApprovalChoice::Deny),
            Err(_elapsed) => {
                tracing::warn!(%call_id, "interactive approval prompt timed out; denying");
                Ok(ApprovalChoice::Deny)
            }
        }
    }

    fn take_pending(&self) -> Option<oneshot::Sender<ApprovalChoice>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .map(|(_, sender)| sender)
    }

    /// Resolve the single serialized pending prompt with `choice`.
    pub(crate) fn resolve_pending(&self, choice: ApprovalChoice) -> bool {
        self.take_pending()
            .is_some_and(|sender| sender.send(choice).is_ok())
    }

    /// Resolve the pending prompt only when its `call_id` matches.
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

    /// Fail closed any parked prompt so a cancelled turn unblocks immediately.
    pub(crate) fn deny_all_pending(&self) -> bool {
        self.take_pending()
            .is_some_and(|sender| sender.send(ApprovalChoice::Deny).is_ok())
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
            forward_events(&mut broadcast_rx, &bridge_tx).await;
        });
        let mut approval_rx = approval.subscribe_driver();
        let approval_tx = event_tx.clone();
        let approval_bridge = tokio::spawn(async move {
            forward_approval_events(&mut approval_rx, &approval_tx).await;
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

    /// Deliver a best-effort status notice without waiting on a slow TUI.
    fn emit_status(&self, level: &str, message: &str) {
        let _ = self.event_tx.try_send(status_event(level, message));
    }

    /// Deliver a state-synchronizing event with a bounded wait.
    async fn deliver_event(&self, event: AgentEvent) -> HermesResult<()> {
        let event = match self.event_tx.try_send(event) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(HermesError::Protocol(
                    "the TUI event stream is closed".to_owned(),
                ));
            }
            Err(mpsc::error::TrySendError::Full(event)) => event,
        };
        tokio::time::timeout(EVENT_DELIVERY_TIMEOUT, self.event_tx.send(event))
            .await
            .map_err(|_| {
                HermesError::Protocol("timed out delivering a driver event to the TUI".to_owned())
            })?
            .map_err(|_| HermesError::Protocol("the TUI event stream is closed".to_owned()))
    }

    /// Announce a newly active session so the TUI state resynchronizes.
    async fn announce_session_switch(
        &self,
        session_id: SessionId,
        title: String,
        usage: TokenUsage,
        notice: String,
    ) -> HermesResult<()> {
        self.emit_status("info", &notice);
        self.deliver_event(AgentEvent::SessionSwitched {
            session_id,
            title,
            usage,
        })
        .await
    }

    /// Apply a validated session switch while the caller still holds the idle
    /// [`RunningGuard`]. If `SessionSwitched` cannot be delivered, the previous
    /// session id and model are restored before the guard is released.
    async fn commit_session_switch(
        &self,
        session: SessionMetadata,
        notice: String,
    ) -> HermesResult<()> {
        let previous_session = self.active_session.read().await.clone();
        let previous_model = self.active_model.read().await.clone();
        let SessionMetadata {
            id,
            title,
            usage,
            model,
            ..
        } = session;
        let title = self.scrub_inline(&title);
        *self.active_model.write().await = model;
        *self.active_session.write().await = id.clone();
        self.cancel_tx.send_replace(false);
        if let Err(error) = self.announce_session_switch(id, title, usage, notice).await {
            *self.active_session.write().await = previous_session;
            *self.active_model.write().await = previous_model;
            return Err(self.redact_error(error));
        }
        Ok(())
    }

    fn acquire_idle(&self, reason: &'static str) -> HermesResult<RunningGuard> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| RunningGuard(Arc::clone(&self.running)))
            .map_err(|_| HermesError::Validation(reason.to_owned()))
    }

    fn scrub_inline(&self, text: &str) -> String {
        scrub_inline_text(text, self.secrets.as_ref(), MAX_SCRUB_INPUT_CHARS)
    }

    fn scrub_error_text(&self, text: &str) -> String {
        scrub_inline_text(text, self.secrets.as_ref(), MAX_ERROR_MESSAGE_CHARS)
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
            // Reserve the turn before reading the active session so a
            // concurrent `switch_session` or `fork_session` cannot move the
            // target session between the check and the spawned turn.
            let running_guard =
                self.acquire_idle("a turn is already running; steer or cancel it")?;
            let session_id = self.active_session.read().await.clone();
            self.cancel_tx.send_replace(false);
            let cancel_rx = self.cancel_tx.subscribe();

            let agent = Arc::clone(&self.agent);
            tokio::spawn(async move {
                let _running_guard = running_guard;
                // `AIAgent::run_turn` emits a single redacted `TurnFailed` event
                // on error, so the driver avoids duplicating it here.
                let _ = agent.run_turn(&session_id, &prompt, cancel_rx).await;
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
            self.agent
                .try_steer_session(&session_id, prompt)
                .map_err(|error| self.redact_error(error))?;
            let notice = format!(
                "Steering instruction queued for session {}.",
                self.scrub_inline(session_id.as_str())
            );
            self.emit_status("info", &notice);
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
            let _ = self.approval.deny_all_pending();
            self.emit_status("info", "Cancellation requested.");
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
            let notice = format!(
                "Started session {}.",
                self.scrub_inline(session.id.as_str())
            );
            self.commit_session_switch(session, notice).await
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
            let notice = format!(
                "Switched to session {} ({} messages).",
                self.scrub_inline(id.as_str()),
                session.message_count
            );
            self.commit_session_switch(session, notice).await
        })
    }

    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if self.approval.resolve_pending(choice) {
                return Ok(());
            }
            // Nothing to answer: report a clean notice instead of crashing the
            // interface with a spurious approval response.
            self.emit_status("warn", "No approval prompt is pending.");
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
                self.emit_status("warn", "No matching approval prompt is pending.");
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
            self.emit_status("info", &message);
            Ok(())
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
            let child_id = session.id.clone();
            let notice = format!(
                "Forked session {} ({} messages).",
                self.scrub_inline(child_id.as_str()),
                session.message_count
            );
            if let Err(error) = self.commit_session_switch(session, notice).await {
                // Keep driver and TUI synchronized: undo the overlay move when
                // the fork could not be announced.
                self.agent.transfer_preapproved(&child_id, &source_id);
                return Err(error);
            }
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
                    Ok(Some(self.scrub_inline(message)))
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
                    Ok(Some(self.scrub_inline(&message)))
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
) {
    loop {
        match source.recv().await {
            Ok(AgentEvent::ApprovalRequested { .. }) => {}
            Ok(event) => {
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

async fn forward_approval_events(
    source: &mut mpsc::UnboundedReceiver<AgentEvent>,
    destination: &mpsc::Sender<AgentEvent>,
) {
    while let Some(event) = source.recv().await {
        if destination.send(event).await.is_err() {
            break;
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

/// Redact and sanitize inline text in two passes around control/format
/// stripping, so invisible characters that split a credential cannot hide it.
///
/// Inputs up to the 256 KiB cap are redacted in full before the final inline
/// head/tail truncation, so a credential crossing a truncation seam cannot leak
/// a partial prefix or suffix. Larger inputs are first reduced to a bounded
/// head+tail window whose partial seam tokens are dropped before redaction.
fn scrub_inline_text(text: &str, secrets: &SecretScope, max_chars: usize) -> String {
    let bounded = bounded_redaction_input(text);
    let bounded_str: &str = &bounded;
    let redacted = Redactor::redact_text(bounded_str, Some(secrets));
    let sanitized = sanitize_inline(&redacted);
    let fully_redacted = Redactor::redact_text(&sanitized, Some(secrets));
    truncate_inline_head_tail(&fully_redacted, max_chars)
}

/// Scrub an approval prompt field, redacting before the final inline
/// head/tail truncation to `max_chars`.
fn scrub_approval_text(text: &str, secrets: &SecretScope, max_chars: usize) -> String {
    scrub_inline_text(text, secrets, max_chars)
}

/// Streaming JSON writer that keeps the full serialized payload up to the
/// 256 KiB cap and otherwise retains a bounded head and rolling tail ring.
///
/// Each tail slot records whether the following byte is escaped so the finish
/// pass can trim a partial JSON string/scalar right at the cut seams without
/// letting secret fragments cross a seam.
struct BoundedHeadTailWriter {
    full: Vec<u8>,
    head: Vec<u8>,
    tail: VecDeque<(u8, bool)>,
    total_bytes: usize,
    overflowed: bool,
    stream_escaped_next: bool,
    tail_starts_escaped: bool,
}

impl BoundedHeadTailWriter {
    fn new() -> Self {
        Self {
            full: Vec::new(),
            head: Vec::with_capacity(APPROVAL_SERIALIZE_HEAD_BYTES),
            tail: VecDeque::with_capacity(APPROVAL_SERIALIZE_TAIL_BYTES),
            total_bytes: 0,
            overflowed: false,
            stream_escaped_next: false,
            tail_starts_escaped: false,
        }
    }

    fn push_tail(&mut self, byte: u8, escaped_next: bool) {
        if self.tail.len() == APPROVAL_SERIALIZE_TAIL_BYTES
            && let Some((_, popped_escaped_next)) = self.tail.pop_front()
        {
            self.tail_starts_escaped = popped_escaped_next;
        }
        self.tail.push_back((byte, escaped_next));
    }

    fn transition_to_overflow(&mut self, incoming: &[u8]) {
        self.overflowed = true;
        let from_full = self.full.len().min(APPROVAL_SERIALIZE_HEAD_BYTES);
        self.head.extend_from_slice(&self.full[..from_full]);
        let remaining_head = APPROVAL_SERIALIZE_HEAD_BYTES.saturating_sub(from_full);
        if remaining_head > 0 {
            let from_incoming = incoming.len().min(remaining_head);
            self.head.extend_from_slice(&incoming[..from_incoming]);
        }
        let tail_start = self
            .full
            .len()
            .saturating_sub(APPROVAL_SERIALIZE_TAIL_BYTES);
        let mut escaped_next = escaped_state_before(&self.full, tail_start);
        let tail_window = self.full[tail_start..].to_vec();
        for byte in tail_window {
            let next = !escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            escaped_next = next;
        }
        for &byte in incoming {
            let next = !escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            escaped_next = next;
        }
        self.stream_escaped_next = escaped_next;
        self.total_bytes = self.total_bytes.saturating_add(incoming.len());
        self.full.clear();
        self.full.shrink_to_fit();
    }

    fn finish(self) -> String {
        if !self.overflowed {
            return String::from_utf8_lossy(&self.full).into_owned();
        }
        let head = trim_serialized_head(utf8_prefix(&self.head)).to_owned();
        let tail_bytes: Vec<u8> = self.tail.iter().map(|&(byte, _)| byte).collect();
        let tail = trim_serialized_tail(&tail_bytes, self.tail_starts_escaped).to_owned();
        let omitted = self
            .total_bytes
            .saturating_sub(head.len().saturating_add(tail.len()));
        format!("{head} [... truncated {omitted} bytes ...] {tail}")
    }
}

impl std::io::Write for BoundedHeadTailWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if !self.overflowed {
            let new_total = self.total_bytes.saturating_add(buf.len());
            if new_total <= APPROVAL_SERIALIZE_FULL_MAX_BYTES {
                self.full.extend_from_slice(buf);
                self.total_bytes = new_total;
                return Ok(buf.len());
            }
            self.transition_to_overflow(buf);
            return Ok(buf.len());
        }
        for &byte in buf {
            let next = !self.stream_escaped_next && byte == b'\\';
            self.push_tail(byte, next);
            self.stream_escaped_next = next;
        }
        self.total_bytes = self.total_bytes.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn utf8_prefix(bytes: &[u8]) -> &str {
    match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => std::str::from_utf8(&bytes[..error.valid_up_to()]).unwrap_or_default(),
    }
}

fn utf8_suffix(bytes: &[u8]) -> &str {
    let mut start = 0;
    while start < bytes.len() {
        match std::str::from_utf8(&bytes[start..]) {
            Ok(text) => return text,
            Err(error) => {
                start = start.saturating_add(error.valid_up_to()).saturating_add(1);
            }
        }
    }
    ""
}

/// Whether the byte at `end` is escaped by an odd run of preceding backslashes.
fn escaped_state_before(bytes: &[u8], end: usize) -> bool {
    let mut count = 0_usize;
    let mut index = end.min(bytes.len());
    while index > 0 && bytes[index - 1] == b'\\' {
        count += 1;
        index -= 1;
    }
    !count.is_multiple_of(2)
}

/// Trim a serialized prefix back to the last complete JSON token boundary so a
/// partial string or scalar at the head seam cannot leak a secret fragment.
fn trim_serialized_head(head: &str) -> &str {
    let mut in_string = false;
    let mut escaped = false;
    let mut safe = 0_usize;
    for (idx, byte) in head.bytes().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
                safe = idx + 1;
            }
        } else if byte == b'"' {
            in_string = true;
        } else if byte.is_ascii_whitespace()
            || matches!(byte, b'{' | b'}' | b'[' | b']' | b',' | b':')
        {
            safe = idx + 1;
        }
    }
    &head[..safe]
}

/// Drop a leading partial JSON string or non-whitespace token at the tail seam.
fn trim_serialized_tail(bytes: &[u8], starts_escaped: bool) -> &str {
    let mut start = 0_usize;
    while start < bytes.len() {
        if let Ok(text) = std::str::from_utf8(&bytes[start..]) {
            let mut escaped = starts_escaped && start == 0;
            for (idx, ch) in text.char_indices() {
                if !escaped && (ch == '"' || ch.is_whitespace()) {
                    return &text[idx..];
                }
                escaped = !escaped && ch == '\\';
            }
            break;
        }
        start += 1;
    }
    ""
}

/// Drop a trailing partial non-whitespace token at a cut seam.
fn trim_head_partial_token(head: &str) -> &str {
    if head.is_empty() || head.chars().next_back().is_some_and(char::is_whitespace) {
        return head;
    }
    match head.char_indices().rev().find(|(_, ch)| ch.is_whitespace()) {
        Some((idx, _)) => &head[..idx],
        None => "",
    }
}

/// Drop a leading partial non-whitespace token at a cut seam.
fn trim_tail_partial_token(tail: &str) -> &str {
    if tail.is_empty() || tail.chars().next().is_some_and(char::is_whitespace) {
        return tail;
    }
    match tail.char_indices().find(|(_, ch)| ch.is_whitespace()) {
        Some((idx, _)) => &tail[idx..],
        None => "",
    }
}

fn bounded_redaction_input(text: &str) -> Cow<'_, str> {
    if text.len() <= APPROVAL_SERIALIZE_FULL_MAX_BYTES {
        return Cow::Borrowed(text);
    }
    let bytes = text.as_bytes();
    let head = utf8_prefix(&bytes[..APPROVAL_SERIALIZE_HEAD_BYTES]);
    let tail = utf8_suffix(&bytes[bytes.len() - APPROVAL_SERIALIZE_TAIL_BYTES..]);
    let head = trim_head_partial_token(head);
    let tail = trim_tail_partial_token(tail);
    let omitted = text
        .len()
        .saturating_sub(head.len().saturating_add(tail.len()));
    Cow::Owned(format!("{head} [... truncated {omitted} bytes ...] {tail}"))
}

fn bounded_json_string<T: serde::Serialize + ?Sized>(value: &T) -> String {
    let mut writer = BoundedHeadTailWriter::new();
    let _ = serde_json::to_writer(&mut writer, value);
    writer.finish()
}

/// Format the approval command preview from separately bounded `arguments`
/// first and approval metadata second, so large metadata can never crowd out
/// the arguments or hide a trailing destructive payload.
fn format_approval_preview(request: &ApprovalRequest, secrets: &SecretScope) -> String {
    let arguments_json = bounded_json_string(&request.arguments);
    let metadata_json = if request.metadata.is_empty() {
        None
    } else {
        Some(bounded_json_string(&request.metadata))
    };
    let arguments_budget = if metadata_json.is_some() {
        APPROVAL_PREVIEW_MAX_CHARS
            .saturating_sub(APPROVAL_METADATA_MAX_CHARS + APPROVAL_METADATA_SEPARATOR.len())
    } else {
        APPROVAL_PREVIEW_MAX_CHARS
    };
    let arguments = scrub_inline_text(&arguments_json, secrets, arguments_budget);
    let Some(metadata_json) = metadata_json else {
        return arguments;
    };
    let metadata = scrub_inline_text(&metadata_json, secrets, APPROVAL_METADATA_MAX_CHARS);
    let mut combined =
        String::with_capacity(arguments.len() + APPROVAL_METADATA_SEPARATOR.len() + metadata.len());
    combined.push_str(&arguments);
    combined.push_str(APPROVAL_METADATA_SEPARATOR);
    combined.push_str(&metadata);
    scrub_approval_text(&combined, secrets, APPROVAL_PREVIEW_MAX_CHARS)
}

/// Whether `ch` belongs to Unicode General Category `Cf` (Format) in Unicode
/// 16.0. Keeping the table complete prevents zero-width, bidi, and tag
/// controls from splitting a credential or spoofing terminal output.
fn is_unicode_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

/// Characters that must never reach single-line TUI text: C0/C1 controls,
/// bidi/format marks, line separators, and invisible fillers that can split or
/// conceal credentials.
fn is_unsafe_inline_char(ch: char) -> bool {
    ch.is_control()
        || is_unicode_format_char(ch)
        || matches!(
            ch,
            '\u{034F}'
                | '\u{115F}'..='\u{1160}'
                | '\u{17B4}'..='\u{17B5}'
                | '\u{2028}'..='\u{2029}'
                | '\u{3164}'
                | '\u{FFA0}'
                | '\u{E0000}'..='\u{E001F}'
        )
}

fn sanitize_inline(text: &str) -> String {
    text.chars()
        .filter(|ch| !is_unsafe_inline_char(*ch))
        .collect()
}

fn truncate_inline_chars(text: &str, max_chars: usize) -> &str {
    match text.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text,
    }
}

/// Truncate single-line text head-and-tail without introducing newlines or
/// control characters; the inline marker uses spaces and ASCII punctuation
/// only.
fn truncate_inline_head_tail(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let sanitized = sanitize_inline(text);
    let total = sanitized.chars().count();
    if total <= max_chars {
        return sanitized;
    }
    let marker_len = INLINE_TRUNCATION_MARKER.chars().count();
    if max_chars < marker_len {
        return truncate_inline_chars(&sanitized, max_chars).to_owned();
    }
    let budget = max_chars - marker_len;
    let head_len = budget.saturating_mul(65) / 100;
    let tail_len = budget.saturating_sub(head_len);
    let head: String = sanitized.chars().take(head_len).collect();
    let tail: String = sanitized
        .chars()
        .skip(total.saturating_sub(tail_len))
        .collect();
    format!("{head}{INLINE_TRUNCATION_MARKER}{tail}")
}

fn validate_fork_label(label: Option<String>) -> HermesResult<Option<String>> {
    let Some(raw) = label else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().any(is_unsafe_inline_char) {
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
    use hermes_providers::types::ChatResponse;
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
    async fn resolve_pending_for_call_serializes_concurrent_prompts_and_matches_call_id() {
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(SecretScope::in_memory()),
            Duration::from_secs(5),
        ));
        let mut events = handler.subscribe();
        let h_a = Arc::clone(&handler);
        let task_a = tokio::spawn(async move { h_a.request_approval(sample_request("a")).await });
        let call_a = recv_call_id(&mut events).await;
        let h_b = Arc::clone(&handler);
        let task_b = tokio::spawn(async move { h_b.request_approval(sample_request("b")).await });

        // The second prompt waits instead of overwriting the active slot.
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert!(
            tokio::time::timeout(Duration::from_millis(40), events.recv())
                .await
                .is_err()
        );
        assert_eq!(handler.pending.lock().unwrap().as_ref().unwrap().0, call_a);
        assert!(!task_a.is_finished() && !task_b.is_finished());
        assert!(!handler.resolve_pending_for_call("stale-call-id", ApprovalChoice::ApproveOnce));

        // Matching call_id A resolves A; only then does B become pending.
        assert!(handler.resolve_pending_for_call(&call_a, ApprovalChoice::ApproveOnce));
        assert_eq!(task_a.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);
        let call_b = within_two_seconds(recv_call_id(&mut events)).await;
        assert_ne!(call_a, call_b);
        assert!(!handler.resolve_pending_for_call(&call_a, ApprovalChoice::Deny));
        assert!(!task_b.is_finished());
        assert!(handler.resolve_pending_for_call(&call_b, ApprovalChoice::ApproveOnce));
        assert_eq!(task_b.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);

        // Fallback resolve_pending still works without a call_id.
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
        secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
        config: hermes_core::HermesConfig,
    ) -> DriverFixture {
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(Vec::new()));
        make_driver_with_provider(with_checkpoints, secrets, plan_mode, config, provider)
    }

    /// Build a driver fixture with a caller-provided LLM provider.
    fn make_driver_with_provider(
        with_checkpoints: bool,
        mut secrets: SecretScope,
        plan_mode: Option<Arc<PlanMode>>,
        config: hermes_core::HermesConfig,
        provider: Arc<dyn hermes_providers::types::LlmProvider>,
    ) -> DriverFixture {
        let dir = tempdir().unwrap();
        let home_root = dir.path().join("home");
        let home = hermes_core::HermesHome::new(home_root.clone(), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let skills = Arc::new(hermes_skills::SkillManager::new(&home, Vec::new()));
        let driver_secret = ["sk", "-driver-secret-987654"].concat();
        let _ = secrets.set("TEST_DRIVER_SECRET", driver_secret);
        let secrets = Arc::new(secrets);
        let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(&secrets)));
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
        let driver_secret = ["sk", "-driver-secret-987654"].concat();
        *plain.driver.active_model.write().await = format!("gpt-{driver_secret}\u{202E}");
        let plain_status = plain.driver.status_summary().await.unwrap().unwrap();
        assert!(plain_status.contains("checkpoints: off"), "{plain_status}");
        assert!(!plain_status.contains(&driver_secret));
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

    async fn within_two_seconds<T>(future: impl std::future::Future<Output = T>) -> T {
        tokio::time::timeout(Duration::from_secs(2), future)
            .await
            .unwrap()
    }

    fn unsafe_inline_count(text: &str) -> usize {
        text.chars().filter(|ch| is_unsafe_inline_char(*ch)).count()
    }

    fn assert_inline_safe(text: &str) {
        assert!(
            text.chars().all(|ch| !is_unsafe_inline_char(ch)),
            "unsafe inline character in {text:?}"
        );
    }

    fn assert_no_secret_fragments(output: &str, secret: &str) {
        assert!(!output.contains(secret), "{output}");
        for window in secret.as_bytes().windows(8) {
            let fragment = std::str::from_utf8(window).unwrap();
            assert!(
                !output.contains(fragment),
                "secret fragment {fragment:?} leaked in {output}"
            );
        }
    }

    fn inline_truncation_bounds(max_chars: usize) -> (usize, usize) {
        let budget = max_chars - INLINE_TRUNCATION_MARKER.chars().count();
        let head_len = budget * 65 / 100;
        (head_len, budget - head_len)
    }

    fn fill_event_channel(driver: &AgentTuiDriver) -> usize {
        let mut sent = 0;
        while driver
            .event_tx
            .try_send(status_event("info", "fill"))
            .is_ok()
        {
            sent += 1;
        }
        sent
    }

    fn approval_fields(event: AgentEvent) -> (String, String, String, String) {
        let AgentEvent::ApprovalRequested {
            call_id,
            tool,
            command_preview,
            reason,
            ..
        } = event
        else {
            panic!("expected ApprovalRequested");
        };
        (call_id, tool, command_preview, reason)
    }

    fn spawn_approval(
        handler: &Arc<InteractiveApprovalHandler>,
        request: ApprovalRequest,
    ) -> tokio::task::JoinHandle<HermesResult<ApprovalChoice>> {
        let handler = Arc::clone(handler);
        tokio::spawn(async move { handler.request_approval(request).await })
    }

    #[tokio::test]
    async fn zero_width_and_format_characters_are_stripped_and_redacted() {
        let unsafe_chars = concat!(
            "\u{00AD}\u{034F}\u{061C}\u{180E}\u{200B}\u{200C}\u{200D}\u{200E}\u{200F}",
            "\u{2028}\u{2029}\u{202A}\u{202B}\u{202C}\u{202D}\u{202E}",
            "\u{2060}\u{2061}\u{2066}\u{2069}\u{206F}\u{FEFF}\u{FFF9}\u{FFFB}",
            "\u{E0000}\u{E007F}"
        );
        assert_eq!(sanitize_inline(unsafe_chars), "");
        for ch in unsafe_chars.chars() {
            let label = format!("branch{ch}name");
            assert!(matches!(
                validate_fork_label(Some(label)),
                Err(HermesError::Validation(_))
            ));
        }
        let secret = ["zero", "_width_", "secret_4471"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ZERO_WIDTH_TEST_TOKEN", secret.as_str())
            .unwrap();
        let fixture = make_driver(false, secrets);
        for splitter in ['\u{200B}', '\u{00AD}', '\u{FEFF}', '\u{2060}', '\u{E0000}'] {
            let input = format!("prefix {}{splitter}{} suffix", &secret[..4], &secret[4..]);
            let scrubbed = fixture.driver.scrub_inline(&input);
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
            assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
            assert_eq!(unsafe_inline_count(&scrubbed), 0, "{scrubbed}");
        }
    }

    #[tokio::test]
    async fn approval_prompt_two_pass_scrubs_and_bounds_all_fields() {
        let secret = ["opaque", "_approval_", "token_8821"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("APPROVAL_TEST_TOKEN", secret.as_str()).unwrap();
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(secrets),
            Duration::from_secs(2),
        ));
        let mut events = handler.subscribe();
        let split = |at: usize, sep: char| format!("{}{sep}{}", &secret[..at], &secret[at..]);

        let mut request = sample_request("unused");
        request.tool_name = format!("tool-{}", split(3, '\u{200B}'));
        request.arguments = json!({ "cmd": format!("echo {}", split(5, '\u{202E}')) });
        request.reason = format!("because {}", split(2, '\u{200B}'));
        let task = spawn_approval(&handler, request);
        let (call_id, tool, command_preview, reason) =
            approval_fields(within_two_seconds(events.recv()).await.unwrap());
        assert_eq!(tool, "tool-[REDACTED]");
        assert!(command_preview.contains("[REDACTED]"), "{command_preview}");
        assert!(reason.contains("[REDACTED]"), "{reason}");
        for field in [&tool, &command_preview, &reason] {
            assert!(!field.contains(&secret), "{field}");
            assert_eq!(unsafe_inline_count(field), 0, "{field}");
        }
        assert!(handler.resolve_pending_for_call(&call_id, ApprovalChoice::Deny));
        assert_eq!(task.await.unwrap().unwrap(), ApprovalChoice::Deny);

        let mut oversized = sample_request("second");
        oversized.arguments = json!({
            "cmd": format!("echo {}", split(4, '\u{200B}')),
            "padding": "x".repeat(60_000),
        });
        oversized
            .metadata
            .insert("note".to_owned(), json!(split(6, '\u{2060}')));
        oversized.tool_name = format!("tool-{}{}", split(3, '\u{200B}'), "t".repeat(200));
        oversized.reason = format!("reason {} {}", split(2, '\u{200B}'), "r".repeat(400));
        let task = spawn_approval(&handler, oversized);
        let (call_id, tool, command_preview, reason) =
            approval_fields(within_two_seconds(events.recv()).await.unwrap());
        assert!(
            tool.chars().count() <= APPROVAL_TOOL_MAX_CHARS
                && tool.contains("[REDACTED]")
                && !tool.contains(&secret),
            "{tool}"
        );
        assert!(
            command_preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS
                && command_preview.contains("[REDACTED]")
                && !command_preview.contains(&secret)
                && !command_preview.contains('\u{200B}')
                && !command_preview.contains('\u{2060}'),
            "{command_preview}"
        );
        assert!(
            reason.chars().count() <= MAX_ERROR_MESSAGE_CHARS
                && reason.contains("[REDACTED]")
                && !reason.contains(&secret)
                && !reason.contains('\u{200B}'),
            "{reason}"
        );
        assert_inline_safe(&tool);
        assert_inline_safe(&command_preview);
        assert_inline_safe(&reason);
        assert!(!command_preview.contains("\n\n"), "{command_preview:?}");
        assert!(handler.resolve_pending_for_call(&call_id, ApprovalChoice::Deny));
        assert_eq!(task.await.unwrap().unwrap(), ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn approval_prompt_times_out_fail_closed_and_releases_gate() {
        let handler = Arc::new(InteractiveApprovalHandler::with_response_timeout(
            Arc::new(SecretScope::in_memory()),
            Duration::from_millis(150),
        ));
        let mut events = handler.subscribe();
        let first = spawn_approval(&handler, sample_request("a"));
        let _ = recv_call_id(&mut events).await;
        let decision = within_two_seconds(first).await.unwrap().unwrap();
        assert_eq!(decision, ApprovalChoice::Deny);
        assert!(!handler.resolve_pending(ApprovalChoice::ApproveOnce));

        let second = spawn_approval(&handler, sample_request("b"));
        let call_b = recv_call_id(&mut events).await;
        assert!(handler.resolve_pending_for_call(&call_b, ApprovalChoice::ApproveOnce));
        assert_eq!(second.await.unwrap().unwrap(), ApprovalChoice::ApproveOnce);
    }

    #[tokio::test]
    async fn driver_control_paths_cancel_and_backpressure_fail_closed_without_blocking() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        let approval_task = spawn_approval(&fixture.driver.approval, sample_request("cancel"));
        assert!(matches!(
            within_two_seconds(events.recv()).await.unwrap(),
            AgentEvent::ApprovalRequested { .. }
        ));
        fixture.driver.cancel().await.unwrap();
        let decision = within_two_seconds(approval_task).await.unwrap().unwrap();
        assert_eq!(decision, ApprovalChoice::Deny);
        assert!(matches!(
            within_two_seconds(events.recv()).await.unwrap(),
            AgentEvent::Status { ref level, ref message }
                if level == "info" && message == "Cancellation requested."
        ));

        let mut sent = 0_usize;
        while fixture
            .driver
            .event_tx
            .try_send(status_event("info", "fill"))
            .is_ok()
        {
            sent += 1;
        }
        assert_eq!(sent, EVENT_CAPACITY);
        let new_session = tokio::time::timeout(Duration::from_secs(1), async {
            fixture.driver.cancel().await.unwrap();
            fixture
                .driver
                .respond_approval(ApprovalChoice::Deny)
                .await
                .unwrap();
            fixture
                .driver
                .respond_approval_for_call("missing-call", ApprovalChoice::ApproveOnce)
                .await
                .unwrap();
            fixture
                .driver
                .set_model("bounded-model".to_owned())
                .await
                .unwrap();
            fixture.driver.new_session().await
        })
        .await
        .unwrap();
        assert!(
            matches!(new_session, Err(HermesError::Protocol(_))),
            "{new_session:?}"
        );

        // `submit_prompt` reserves the turn before reading `active_session`.
        let driver = Arc::new(fixture.driver);
        let write_guard = driver.active_session.write().await;
        let submit_driver = Arc::clone(&driver);
        let submit =
            tokio::spawn(async move { submit_driver.submit_prompt("hello".to_owned()).await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(driver.running.load(Ordering::Acquire));
        drop(write_guard);
        submit.await.unwrap().unwrap();
        while driver.running.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(!driver.running.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn driver_notices_and_approvals_report_scrub_reassembled_secrets() {
        let secret = ["opaque", "_report_", "secret_5529"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("REPORT_TEST_TOKEN", secret.as_str()).unwrap();
        let split = |at: usize, sep: char| format!("{}{sep}{}", &secret[..at], &secret[at..]);
        let provider: Arc<dyn hermes_providers::types::LlmProvider> =
            Arc::new(hermes_providers::types::MockProvider::new(vec![
                ChatResponse {
                    message: hermes_core::Message::assistant(
                        "",
                        None,
                        vec![hermes_core::ToolCall {
                            id: "gated-report-call".to_owned(),
                            name: "terminal".to_owned(),
                            arguments: json!({
                                "command": format!("sudo rm -rf /tmp/{}", split(4, '\u{200B}')),
                            }),
                        }],
                    ),
                    usage: hermes_core::TokenUsage::default(),
                    finish_reason: "tool_calls".to_owned(),
                    model: "mock-model".to_owned(),
                },
            ]));
        let fixture = make_driver_with_provider(
            false,
            secrets,
            None,
            hermes_core::HermesConfig::default(),
            provider,
        );
        let mut events = fixture.driver.subscribe_events().await.unwrap();
        let enabled = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap()
            .unwrap();
        assert!(enabled.contains("Preapproved-only enabled"), "{enabled}");
        fixture
            .driver
            .submit_prompt("run the gated command".to_owned())
            .await
            .unwrap();
        loop {
            if matches!(
                within_two_seconds(events.recv()).await.unwrap(),
                AgentEvent::TurnCompleted { .. } | AgentEvent::TurnFailed { .. }
            ) {
                break;
            }
        }
        while fixture.driver.running.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
        let skipped = fixture
            .driver
            .agent
            .preapproved_skipped_report(&fixture.session_id)
            .expect("skipped report must exist");
        assert!(skipped.total >= 1, "expected at least one skipped action");
        let message = fixture
            .driver
            .approvals(ApprovalsCommand::Off)
            .await
            .unwrap()
            .unwrap();
        assert!(
            message.contains("Skipped while preapproved-only") && message.contains("[REDACTED]"),
            "{message}"
        );
        assert!(
            !message.contains(&secret) && !message.contains('\u{200B}'),
            "{message}"
        );
        assert_eq!(unsafe_inline_count(&message), 0, "{message}");

        // `steer` and `fork_session` notices scrub ids and inherited titles.
        *fixture.driver.active_session.write().await =
            SessionId(format!("session-{}", split(3, '\u{200B}')));
        fixture
            .driver
            .steer("focus on verification".to_owned())
            .await
            .unwrap();
        let AgentEvent::Status { message, .. } = within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected steer status notice");
        };
        assert!(message.contains("[REDACTED]"), "{message}");
        assert!(
            !message.contains(&secret) && !message.contains('\u{200B}'),
            "{message}"
        );

        *fixture.driver.active_session.write().await = fixture.session_id.clone();
        fixture
            .driver
            .fork_session(Some(format!("branch-{secret}")))
            .await
            .unwrap();
        let child_id = fixture.driver.active_session.read().await.clone();
        let AgentEvent::Status { message, .. } = within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected fork status notice");
        };
        assert!(message.contains(child_id.as_str()), "{message}");
        assert_eq!(unsafe_inline_count(&message), 0, "{message}");
        let AgentEvent::SessionSwitched { title, .. } =
            within_two_seconds(events.recv()).await.unwrap()
        else {
            panic!("expected SessionSwitched");
        };
        assert!(title.contains("[REDACTED]"), "{title}");
        assert!(
            !title.contains(&secret) && !title.contains('\u{200B}'),
            "{title}"
        );
    }

    #[test]
    fn unicode_format_and_invisible_characters_are_stripped_and_redacted() {
        let format_chars = [
            '\u{00AD}',
            '\u{0600}',
            '\u{0605}',
            '\u{061C}',
            '\u{06DD}',
            '\u{070F}',
            '\u{0890}',
            '\u{0891}',
            '\u{08E2}',
            '\u{180E}',
            '\u{200B}',
            '\u{200F}',
            '\u{202A}',
            '\u{202E}',
            '\u{2060}',
            '\u{2064}',
            '\u{2066}',
            '\u{206F}',
            '\u{FEFF}',
            '\u{FFF9}',
            '\u{FFFB}',
            '\u{110BD}',
            '\u{110CD}',
            '\u{13430}',
            '\u{1343F}',
            '\u{1BCA0}',
            '\u{1BCA3}',
            '\u{1D173}',
            '\u{1D17A}',
            '\u{E0001}',
            '\u{E0020}',
            '\u{E007F}',
        ];
        let all_formats: String = format_chars.iter().copied().collect();
        assert_eq!(sanitize_inline(&all_formats), "");
        for ch in format_chars {
            assert!(is_unicode_format_char(ch), "U+{:04X}", ch as u32);
            assert!(is_unsafe_inline_char(ch), "U+{:04X}", ch as u32);
        }

        let invisible_extras = [
            '\u{034F}',
            '\u{115F}',
            '\u{1160}',
            '\u{17B4}',
            '\u{17B5}',
            '\u{2028}',
            '\u{2029}',
            '\u{3164}',
            '\u{FFA0}',
            '\u{E0000}',
        ];
        let all_extras: String = invisible_extras.iter().copied().collect();
        assert_eq!(sanitize_inline(&all_extras), "");
        for ch in invisible_extras {
            assert!(!is_unicode_format_char(ch), "U+{:04X}", ch as u32);
            assert!(is_unsafe_inline_char(ch), "U+{:04X}", ch as u32);
        }
        assert!(!is_unicode_format_char('A'));
        assert!(!is_unicode_format_char(' '));

        let secret = ["format", "_split_", "secret_7319"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("FORMAT_SPLIT_TEST_TOKEN", secret.as_str())
            .unwrap();
        for splitter in [
            '\u{0600}',
            '\u{06DD}',
            '\u{070F}',
            '\u{17B4}',
            '\u{1D173}',
            '\u{E0020}',
        ] {
            let input = format!("prefix {}{splitter}{} suffix", &secret[..4], &secret[4..]);
            let scrubbed = scrub_inline_text(&input, &secrets, MAX_SCRUB_INPUT_CHARS);
            assert!(!scrubbed.contains(&secret), "{scrubbed}");
            assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
            assert_eq!(unsafe_inline_count(&scrubbed), 0, "{scrubbed}");
        }
    }

    #[test]
    fn oversized_approval_preview_keeps_tail_payload_and_isolates_metadata() {
        let mut secrets = SecretScope::in_memory();
        let secret = "opaque-oversized-secret-9911";
        secrets.set("OVERSIZED_TEST_TOKEN", secret).unwrap();
        let payload = "rm -rf /srv/critical-data";
        let padding = "x".repeat(300_000);
        let mut request = sample_request("terminal");
        request.arguments = json!({
            "cmd": format!("echo {padding} && {payload}"),
        });
        request.metadata.insert(
            "note".to_owned(),
            json!(format!("{} {secret}", "m".repeat(300_000))),
        );

        let preview = format_approval_preview(&request, &secrets);
        assert!(
            preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS,
            "{preview}"
        );
        assert!(preview.contains(payload), "{preview}");
        assert!(preview.contains("truncated"), "{preview}");
        assert!(preview.contains("approval:"), "{preview}");
        assert!(!preview.contains(secret), "{preview}");
        assert!(!preview.contains("\n\n"), "{preview:?}");
        assert_inline_safe(&preview);
    }

    #[test]
    fn inline_head_tail_truncation_uses_safe_marker() {
        let input = format!("head\n\n{}\n\ntail", "x".repeat(200));
        let truncated = truncate_inline_head_tail(&input, 96);
        assert!(truncated.chars().count() <= 96, "{truncated:?}");
        assert!(!truncated.contains('\n'), "{truncated:?}");
        assert!(!truncated.contains("\n\n"), "{truncated:?}");
        assert_inline_safe(&truncated);

        let head_tail =
            truncate_inline_head_tail(&format!("{} {}", "a".repeat(200), "b".repeat(200)), 64);
        assert!(head_tail.contains(INLINE_TRUNCATION_MARKER), "{head_tail}");
        assert_inline_safe(&head_tail);
    }

    #[tokio::test]
    async fn redaction_runs_before_inline_truncation_at_head_and_tail_boundaries() {
        let secret = "boundary_secret_abcdefghijklmnopqrstuvwxyz_0123456789";
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_TEST_TOKEN", secret).unwrap();
        let fixture = make_driver(false, secrets);
        let secret_len = secret.chars().count();
        let placeholder_len = "[REDACTED]".chars().count();

        let (head_len, tail_len) = inline_truncation_bounds(MAX_SCRUB_INPUT_CHARS);

        // Head seam of `scrub_inline`: the raw secret spans the head cut while
        // its redacted placeholder fits inside the retained head.
        let head_prefix = "a".repeat(head_len - placeholder_len);
        let head_input = format!("{head_prefix}{secret}{}", "b".repeat(tail_len + 128));
        assert!(head_input.chars().count() > MAX_SCRUB_INPUT_CHARS);
        let scrubbed = fixture.driver.scrub_inline(&head_input);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        // Tail seam of `scrub_inline`: the raw tail cut starts inside the secret.
        let tail_input = format!(
            "{}{secret}{}",
            "c".repeat(3000),
            "d".repeat(tail_len - secret_len + 5)
        );
        assert!(tail_input.chars().count() > MAX_SCRUB_INPUT_CHARS);
        let scrubbed = fixture.driver.scrub_inline(&tail_input);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains("[REDACTED]"), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        let (preview_head_len, preview_tail_len) =
            inline_truncation_bounds(APPROVAL_PREVIEW_MAX_CHARS);
        let mut request = sample_request("terminal");

        let head_arguments = format!(
            "{}{secret}{}",
            "a".repeat(preview_head_len - placeholder_len - 1),
            "b".repeat(4000)
        );
        request.arguments = json!(head_arguments);
        let preview = format_approval_preview(&request, fixture.driver.secrets.as_ref());
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);

        let tail_arguments = format!(
            "{}{secret}{}",
            "c".repeat(2000),
            "d".repeat(preview_tail_len - secret_len + 4)
        );
        request.arguments = json!(tail_arguments);
        let preview = format_approval_preview(&request, fixture.driver.secrets.as_ref());
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains("[REDACTED]"), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);
    }

    #[test]
    fn oversized_inputs_trim_partial_secret_tokens_before_redaction() {
        let secret = "seam_secret_abcdefghijklmnopqrstuvwxyz_0123456789";
        let mut secrets = SecretScope::in_memory();
        secrets.set("SEAM_TEST_TOKEN", secret).unwrap();
        let payload = "rm -rf /srv/oversized-seam";

        let head_prefix_len = APPROVAL_SERIALIZE_HEAD_BYTES.saturating_sub(11);
        let oversized = format!(
            "echo {}{}{} {payload}",
            "a".repeat(head_prefix_len),
            secret,
            "b".repeat(APPROVAL_SERIALIZE_FULL_MAX_BYTES),
        );
        let scrubbed = scrub_inline_text(&oversized, &secrets, MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.contains(payload), "{scrubbed}");
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);

        let mut request = sample_request("terminal");
        request.arguments = json!(oversized);
        let preview = format_approval_preview(&request, &secrets);
        assert!(preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS);
        assert!(preview.contains(payload), "{preview}");
        assert_no_secret_fragments(&preview, secret);
        assert_inline_safe(&preview);

        let tail_seam_input = format!(
            "echo {}{}{}",
            "a".repeat(APPROVAL_SERIALIZE_FULL_MAX_BYTES),
            secret,
            "b".repeat(APPROVAL_SERIALIZE_TAIL_BYTES - secret.len() + 5)
        );
        let scrubbed = scrub_inline_text(&tail_seam_input, &secrets, MAX_SCRUB_INPUT_CHARS);
        assert!(scrubbed.chars().count() <= MAX_SCRUB_INPUT_CHARS);
        assert_no_secret_fragments(&scrubbed, secret);
        assert_inline_safe(&scrubbed);
    }

    #[test]
    fn oversized_json_object_keeps_head_and_tail_operations_visible() {
        let mut secrets = SecretScope::in_memory();
        let secret = "object-secret-7741";
        secrets.set("OBJECT_TEST_TOKEN", secret).unwrap();
        let command = "rm -rf /srv/object-operation";
        let mut request = sample_request("terminal");
        request.arguments = json!({
            "head_command": command,
            "padding": format!("{} {} {}", "x".repeat(300_000), secret, "y".repeat(300_000)),
            "z_after_padding": command,
        });

        let preview = format_approval_preview(&request, &secrets);
        assert!(
            preview.chars().count() <= APPROVAL_PREVIEW_MAX_CHARS,
            "{preview}"
        );
        assert!(preview.contains("head_command"), "{preview}");
        assert!(preview.contains(command), "{preview}");
        assert!(!preview.contains(secret), "{preview}");
        assert_inline_safe(&preview);
    }

    #[tokio::test]
    async fn full_event_channel_rolls_back_session_switches() {
        let fixture = make_driver(false, SecretScope::in_memory());
        let _events = fixture.driver.subscribe_events().await.unwrap();
        let prior_session = fixture.session_id.clone();
        let target = fixture
            .driver
            .agent
            .new_session("Switch target", "tui")
            .unwrap();
        *fixture.driver.active_model.write().await = "prior-model".to_owned();
        assert_eq!(fill_event_channel(&fixture.driver), EVENT_CAPACITY);
        let _ = fixture
            .driver
            .approvals(ApprovalsCommand::Preapproved)
            .await
            .unwrap();
        assert!(fixture.driver.agent.is_preapproved_active(&prior_session));

        let error = fixture
            .driver
            .switch_session(target.id.0.clone())
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let error = fixture.driver.new_session().await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));

        let error = fixture.driver.fork_session(None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert_eq!(
            fixture.driver.active_session.read().await.as_str(),
            prior_session.as_str()
        );
        assert_eq!(
            fixture.driver.active_model.read().await.as_str(),
            "prior-model"
        );
        assert!(!fixture.driver.running.load(Ordering::Acquire));
        assert!(fixture.driver.agent.is_preapproved_active(&prior_session));
    }
}
