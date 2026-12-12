//! In-process `AIAgent` adapter for the `mad-core-ux` terminal driver.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, ApprovalChoice, HermesError, HermesResult, SessionId};
use hermes_security::Redactor;
use hermes_storage::StateStore;
use hermes_tui::{DriverFuture, TuiDriver, TuiEventReceiver};
use tokio::sync::{RwLock as AsyncRwLock, broadcast, mpsc, watch};
use tokio::task::JoinHandle;

use crate::app::status_event;

const EVENT_CAPACITY: usize = 256;

/// Object-safe TUI driver backed by an in-process [`AIAgent`].
///
/// The driver owns the active session, cooperative cancellation, and the bridge
/// from the agent's broadcast stream to the TUI's bounded MPSC receiver.
pub struct AgentTuiDriver {
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
    active_session: AsyncRwLock<SessionId>,
    cancel_tx: watch::Sender<bool>,
    event_rx: AsyncRwLock<Option<mpsc::Receiver<AgentEvent>>>,
    event_tx: mpsc::Sender<AgentEvent>,
    event_bridge: JoinHandle<()>,
    running: Arc<AtomicBool>,
}

impl AgentTuiDriver {
    /// Wrap an agent and immediately begin forwarding its live event stream.
    pub fn new(agent: Arc<AIAgent>, store: Arc<StateStore>, active_session: SessionId) -> Self {
        let (event_tx, event_rx) = mpsc::channel(EVENT_CAPACITY);
        let mut broadcast_rx = agent.subscribe();
        let bridge_tx = event_tx.clone();
        let event_bridge = tokio::spawn(async move {
            forward_events(&mut broadcast_rx, &bridge_tx).await;
        });
        let (cancel_tx, _cancel_rx) = watch::channel(false);
        Self {
            agent,
            store,
            active_session: AsyncRwLock::new(active_session),
            cancel_tx,
            event_rx: AsyncRwLock::new(Some(event_rx)),
            event_tx,
            event_bridge,
            running: Arc::new(AtomicBool::new(false)),
        }
    }

    fn reserve_turn(&self) -> HermesResult<()> {
        self.running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| {
                HermesError::Validation("a turn is already running; steer or cancel it".to_owned())
            })
    }

    fn session_is_available(&self, id: &SessionId) -> HermesResult<bool> {
        Ok(self.store.get_session(id)?.is_some())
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
            let events = self.event_tx.clone();
            let cancel = self.cancel_tx.clone();
            let running = Arc::clone(&self.running);
            tokio::spawn(async move {
                let result = agent
                    .run_turn(&session_id, &prompt, cancel.subscribe())
                    .await;
                if let Err(error) = result {
                    let message = Redactor::redact_text(&error.to_string(), None);
                    let _ = events.send(status_event("error", &message)).await;
                }
                running.store(false, Ordering::Release);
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
            self.agent.queue_steer(prompt);
            Ok(())
        })
    }

    fn cancel(&self) -> DriverFuture<'_, ()> {
        Box::pin(async move {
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
            let id = session.id;
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            self.event_tx
                .send(status_event("info", &format!("Started session {id}.")))
                .await
                .map_err(|error| HermesError::Protocol(error.to_string()))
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
            if !self.session_is_available(&id)? {
                return Err(HermesError::NotFound(format!("session {id}")));
            }
            *self.active_session.write().await = id.clone();
            self.cancel_tx.send_replace(false);
            self.event_tx
                .send(status_event("info", &format!("Switched to session {id}.")))
                .await
                .map_err(|error| HermesError::Protocol(error.to_string()))
        })
    }

    fn respond_approval(&self, choice: ApprovalChoice) -> DriverFuture<'_, ()> {
        Box::pin(async move {
            let label = match choice {
                ApprovalChoice::ApproveOnce => "approve_once",
                ApprovalChoice::ApproveSession => "approve_session",
                ApprovalChoice::Deny => "deny",
            };
            Err(HermesError::Validation(format!(
                "no pending approval can accept the '{label}' response"
            )))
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
    }
}

async fn forward_events(
    source: &mut broadcast::Receiver<AgentEvent>,
    destination: &mpsc::Sender<AgentEvent>,
) {
    loop {
        match source.recv().await {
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
