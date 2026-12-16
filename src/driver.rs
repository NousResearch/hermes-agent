//! In-process `AIAgent` adapter for the `mad-core-ux` terminal driver.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use hermes_agent::{AIAgent, ApprovalHandler, ApprovalRequest};
use hermes_core::{
    AgentEvent, ApprovalChoice, HermesError, HermesResult, SecretScope, SessionId, TokenUsage,
    truncate_head_tail,
};
use hermes_security::{Redactor, RiskLevel};
use hermes_storage::StateStore;
use hermes_tui::{DriverFuture, TuiDriver, TuiEventReceiver};
use tokio::sync::{RwLock as AsyncRwLock, broadcast, mpsc, oneshot, watch};
use tokio::task::JoinHandle;

use crate::app::status_event;

const EVENT_CAPACITY: usize = 256;

/// Maximum characters of the redacted command preview in approval prompts.
const APPROVAL_PREVIEW_MAX_CHARS: usize = 200;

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
        let preview = truncate_head_tail(
            &Redactor::redact_text(&request.arguments.to_string(), Some(self.secrets.as_ref())),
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
        _secrets: Arc<SecretScope>,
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
            if self.running.load(Ordering::Acquire) {
                return Err(HermesError::Validation(
                    "cancel the active turn before creating a session".to_owned(),
                ));
            }
            let session = self.agent.new_session("TUI session", "tui")?;
            let title = session.title;
            let usage = session.usage;
            *self.active_model.write().await = session.model;
            let id = session.id;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            let notice = format!("Started session {id}.");
            self.announce_session_switch(id, title, usage, notice).await
        })
    }

    fn switch_session(&self, session_id: String) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            if self.running.load(Ordering::Acquire) {
                return Err(HermesError::Validation(
                    "cancel the active turn before switching sessions".to_owned(),
                ));
            }
            let id = SessionId(session_id);
            let session = self
                .store
                .get_session(&id)?
                .ok_or_else(|| HermesError::NotFound(format!("session {id}")))?;
            let title = session.title;
            let usage = session.usage;
            let message_count = session.message_count;
            *self.active_model.write().await = session.model;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            let notice = format!("Switched to session {id} ({message_count} messages).");
            self.announce_session_switch(id, title, usage, notice).await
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
            self.agent.set_model(model.clone())?;
            *self.active_model.write().await = model.clone();
            let message = format!("Active model set to {model}.");
            self.event_tx
                .send(status_event("info", &message))
                .await
                .map_err(|error| HermesError::Protocol(error.to_string()))
        })
    }

    fn subscribe_events(&self) -> DriverFuture<'_, TuiEventReceiver> {
        Box::pin(async move {
            self.event_rx.write().await.take().ok_or_else(|| {
                HermesError::Protocol("the TUI event stream is already subscribed".to_owned())
            })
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn sample_request(tool: &str) -> ApprovalRequest {
        ApprovalRequest {
            session_id: SessionId("session-1".to_owned()),
            tool_name: tool.to_owned(),
            arguments: json!({ "cmd": "ls" }),
            reason: "gated".to_owned(),
            risk: RiskLevel::High,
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
}
