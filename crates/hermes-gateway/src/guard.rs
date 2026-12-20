#![forbid(unsafe_code)]

//! Two-layer message guarding for gateway sessions.
//!
//! Layer 1 is the **control plane**: slash commands such as `/stop`,
//! `/approve`, `/deny`, and `/status` are parsed by [`parse_control_command`]
//! and dispatched synchronously by [`SessionTurnCoordinator`].  These operations
//! never wait for an agent turn and therefore bypass Layer 2 turn queues.
//!
//! Layer 2 is the **turn data plane**.  A session may have at most one active
//! turn; [`SessionTurnCoordinator::begin_turn`] enforces that lock and hands the
//! worker a cancellation channel, while [`SessionTurnCoordinator::request_approval`]
//! creates a one-shot approval response channel that a Layer-1 command can
//! resolve immediately.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_core::ApprovalChoice;
use tokio::sync::{oneshot, watch};

use crate::protocol::{GatewayError, GatewayResult};

/// Maximum accepted session identifier length, in bytes.
const MAX_SESSION_ID_LEN: usize = 256;

/// A Layer-1 slash command that controls a session without joining its turn
/// queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlCommand {
    /// Cancel the active turn while preserving the session.
    Stop,

    /// Abandon the active turn and start a fresh session state.
    New,

    /// Return an immediate snapshot of the session's turn state.
    Status,

    /// Inspect whether work is currently active or queued.
    Queue,

    /// Approve the pending request for this invocation only.
    ApproveOnce,

    /// Approve the pending request for the remainder of the session.
    ApproveSession,

    /// Deny the pending request.
    Deny,
}

/// Parse a Layer-1 slash command from a chat message.
///
/// Parsing is case-insensitive, ignores surrounding whitespace, and accepts a
/// Telegram-style `@botname` suffix on the command token.  `/approve` defaults
/// to one-shot approval; `/approve once` and `/approve session` select the
/// explicit variants.  Non-control text and malformed commands return `None`.
///
/// # Examples
///
/// ```
/// # use hermes_gateway::guard::{parse_control_command, ControlCommand};
/// assert_eq!(parse_control_command("  /STOP  "), Some(ControlCommand::Stop));
/// assert_eq!(
///     parse_control_command("/approve@hermes_bot session"),
///     Some(ControlCommand::ApproveSession),
/// );
/// assert_eq!(parse_control_command("hello"), None);
/// ```
pub fn parse_control_command(text: &str) -> Option<ControlCommand> {
    let trimmed = text.trim();
    let raw = trimmed.strip_prefix('/')?;
    if raw.is_empty() || raw.starts_with('/') {
        return None;
    }

    let mut parts = raw.split_whitespace();
    let command_token = parts.next()?;
    let command = command_token.split('@').next()?.to_ascii_lowercase();
    if command.is_empty() {
        return None;
    }

    let arguments: Vec<String> = parts.map(str::to_ascii_lowercase).collect();

    match command.as_str() {
        "stop" | "cancel" if arguments.is_empty() => Some(ControlCommand::Stop),
        "new" | "reset" if arguments.is_empty() => Some(ControlCommand::New),
        "status" if arguments.is_empty() => Some(ControlCommand::Status),
        "queue" if arguments.is_empty() => Some(ControlCommand::Queue),
        "deny" | "reject" => Some(ControlCommand::Deny),
        "approve" | "approve-once" | "approve_once" => match arguments.as_slice() {
            [] => Some(ControlCommand::ApproveOnce),
            [once] if once == "once" || once == "1" => Some(ControlCommand::ApproveOnce),
            [session] if session == "session" || session == "always" => {
                Some(ControlCommand::ApproveSession)
            }
            _ => None,
        },
        "approve-session" | "approve_session" if arguments.is_empty() => {
            Some(ControlCommand::ApproveSession)
        }
        _ => None,
    }
}

/// Maximum UTF-8 byte length of a Telegram inline-approval request identifier.
///
/// Telegram caps `callback_data` at 64 bytes; the longest action prefix
/// (`approve_session:`) consumes 16 of them, leaving 48 bytes for the request
/// identifier.
pub const MAX_APPROVAL_CALLBACK_REQUEST_BYTES: usize = 48;

/// Maximum UTF-8 byte length accepted for one Telegram inline-approval
/// `callback_data` value.
pub const MAX_APPROVAL_CALLBACK_DATA_BYTES: usize = 64;

/// Parse bounded inline-keyboard approval data into an [`ApprovalChoice`].
///
/// Accepted forms are exactly `approve_once:<request_id>`,
/// `approve_session:<request_id>`, `approve_always:<request_id>`, and
/// `deny:<request_id>`.  The request
/// identifier must be non-empty ASCII alphanumeric, `-`, or `_`, and at most
/// [`MAX_APPROVAL_CALLBACK_REQUEST_BYTES`] bytes.  The complete callback value
/// must be at most [`MAX_APPROVAL_CALLBACK_DATA_BYTES`] bytes.  Anything else
/// returns `None` fail-closed.
pub fn parse_approval_callback_data(data: &str) -> Option<(ApprovalChoice, &str)> {
    if data.is_empty() || data.len() > MAX_APPROVAL_CALLBACK_DATA_BYTES {
        return None;
    }
    let (action, request_id) = data.split_once(':')?;
    if request_id.is_empty()
        || request_id.len() > MAX_APPROVAL_CALLBACK_REQUEST_BYTES
        || !request_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return None;
    }
    let choice = match action {
        "approve_once" => ApprovalChoice::ApproveOnce,
        "approve_session" => ApprovalChoice::ApproveSession,
        "approve_always" => ApprovalChoice::ApproveAlways,
        "deny" => ApprovalChoice::Deny,
        _ => return None,
    };
    Some((choice, request_id))
}

/// Lifecycle state of one session's active turn slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TurnState {
    /// No turn is active.
    #[default]
    Idle,

    /// A turn is executing normally.
    Running,

    /// A turn is paused waiting for an approval decision.
    AwaitingApproval,

    /// Cancellation was requested and the worker has not acknowledged it yet.
    Stopping,
}

impl TurnState {
    /// Whether this state represents a turn that still owns the session lock.
    pub fn is_active(self) -> bool {
        !matches!(self, Self::Idle)
    }

    /// Stable lowercase label suitable for status payloads.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::AwaitingApproval => "awaiting_approval",
            Self::Stopping => "stopping",
        }
    }
}

/// Point-in-time status of a session's turn slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionTurnSnapshot {
    /// Session identifier this snapshot describes.
    pub session_id: String,

    /// Current turn lifecycle state.
    pub state: TurnState,

    /// Whether the session currently owns an active turn lock.
    pub active: bool,

    /// Whether cancellation has been requested through the watch channel.
    pub cancelled: bool,

    /// Whether an approval decision is currently pending.
    pub has_pending_approval: bool,

    /// Monotonic turn generation; incremented when a new turn starts.
    pub generation: u64,
}

impl SessionTurnSnapshot {
    /// Whether the session currently owns an active turn lock.
    pub fn is_active(&self) -> bool {
        self.active
    }
}

/// Result of applying a Layer-1 control command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlOutcome {
    /// `/stop` was applied.
    Stopped {
        /// Whether a turn lock was active when cancellation was requested.
        was_active: bool,
    },

    /// `/new` was applied.
    NewSession {
        /// Whether an existing turn lock was cancelled and discarded.
        cancelled_active: bool,
    },

    /// `/status` returned the current snapshot.
    Status {
        /// Current session status.
        snapshot: SessionTurnSnapshot,
    },

    /// `/queue` returned the current turn snapshot without blocking.
    Queue {
        /// Current session status.
        snapshot: SessionTurnSnapshot,
    },

    /// An approval command was applied.
    ApprovalResolved {
        /// Decision forwarded to the pending approval receiver.
        choice: ApprovalChoice,

        /// Whether a live pending approval receiver accepted the decision.
        delivered: bool,
    },
}

/// Per-session turn lock, cancellation channel, and pending approval slot.
struct SessionSlot {
    /// Current turn state.
    state: TurnState,

    /// Generation counter used to distinguish successive turns.
    generation: u64,

    /// Broadcast cancellation signal observed by the active turn worker.
    cancel_tx: watch::Sender<bool>,

    /// One-shot approval decision sender, present only while approval is pending.
    approval_tx: Option<oneshot::Sender<ApprovalChoice>>,
}

/// Coordinates turn locks, cancellation, and approvals across gateway sessions.
///
/// The coordinator is cheaply cloneable: all clones share the same session map.
/// Its mutex guards are held only for short bookkeeping operations and never
/// across `.await`, so Layer-1 control operations can run while a Layer-2 turn
/// is blocked on model output or tool execution.
#[derive(Debug, Clone)]
pub struct SessionTurnCoordinator {
    /// Shared per-session state for active sessions.
    sessions: Arc<Mutex<HashMap<String, SessionSlot>>>,
    /// Monotonic generation counter preserved across idle-slot pruning so
    /// restarting a session never reuses an earlier turn's generation.
    next_generation: Arc<AtomicU64>,
}

impl Default for SessionTurnCoordinator {
    fn default() -> Self {
        Self {
            sessions: Arc::new(Mutex::new(HashMap::new())),
            next_generation: Arc::new(AtomicU64::new(1)),
        }
    }
}

impl SessionTurnCoordinator {
    /// Create an empty session coordinator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquire the active-turn lock for `session_id` and return both a fresh
    /// cancellation receiver and the slot's monotonic generation counter.
    pub fn begin_turn_with_generation(
        &self,
        session_id: impl Into<String>,
    ) -> GatewayResult<(watch::Receiver<bool>, u64)> {
        let session_id = session_id.into();
        validate_session_id(&session_id)?;

        let mut sessions = self.lock_sessions();
        if sessions
            .get(&session_id)
            .is_some_and(|slot| slot.state.is_active())
        {
            return Err(GatewayError::Protocol(format!(
                "session '{session_id}' already has an active turn"
            )));
        }

        let generation = self.allocate_generation(sessions.get(&session_id));
        let (cancel_tx, cancel_rx) = watch::channel(false);
        sessions.insert(
            session_id,
            SessionSlot {
                state: TurnState::Running,
                generation,
                cancel_tx,
                approval_tx: None,
            },
        );
        Ok((cancel_rx, generation))
    }

    /// Acquire the active-turn lock for `session_id` and return a fresh
    /// cancellation receiver.
    ///
    /// Starting a turn resets the cancellation flag to `false`.  If another turn
    /// already owns this session, a [`GatewayError::Protocol`] is returned; the
    /// caller should queue the work in Layer 2 and retry later.
    pub fn begin_turn(
        &self,
        session_id: impl Into<String>,
    ) -> GatewayResult<watch::Receiver<bool>> {
        self.begin_turn_with_generation(session_id)
            .map(|(cancel_rx, _)| cancel_rx)
    }

    /// Alias for [`SessionTurnCoordinator::begin_turn`].
    pub fn start_turn(
        &self,
        session_id: impl Into<String>,
    ) -> GatewayResult<watch::Receiver<bool>> {
        self.begin_turn(session_id)
    }

    /// Release a session's turn lock only if its generation matches `generation`,
    /// preventing a late-exiting turn from resetting a newer turn's active slot.
    pub fn finish_turn_for_generation(&self, session_id: &str, generation: u64) -> bool {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return false;
        };
        if slot.generation != generation {
            return false;
        }
        let was_active = slot.state.is_active();
        slot.state = TurnState::Idle;
        slot.approval_tx = None;
        let _ = slot.cancel_tx.send_replace(false);
        prune_idle_slot(&mut sessions, session_id);
        was_active
    }

    /// Release a session's turn lock.
    ///
    /// Returns `true` when an active turn lock existed.  Any still-pending
    /// approval receiver is dropped, which closes that one-shot channel.
    pub fn finish_turn(&self, session_id: &str) -> bool {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return false;
        };
        let was_active = slot.state.is_active();
        slot.state = TurnState::Idle;
        slot.approval_tx = None;
        let _ = slot.cancel_tx.send_replace(false);
        prune_idle_slot(&mut sessions, session_id);
        was_active
    }

    /// Alias for [`SessionTurnCoordinator::finish_turn`].
    pub fn end_turn(&self, session_id: &str) -> bool {
        self.finish_turn(session_id)
    }

    /// Request immediate cancellation of the active turn.
    ///
    /// This is the Layer-1 `/stop` operation: it does not wait for the turn
    /// worker, and it denies any approval that was awaiting a response.  Returns
    /// `true` when an active turn existed.
    pub fn stop(&self, session_id: &str) -> bool {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return false;
        };
        if !slot.state.is_active() {
            return false;
        }

        let _ = slot.cancel_tx.send_replace(true);
        if let Some(approval_tx) = slot.approval_tx.take() {
            let _ = approval_tx.send(ApprovalChoice::Deny);
        }
        slot.state = TurnState::Stopping;
        true
    }

    /// Alias for [`SessionTurnCoordinator::stop`].
    pub fn cancel(&self, session_id: &str) -> bool {
        self.stop(session_id)
    }

    /// Discard the current turn (if any) and reset the session to idle.
    ///
    /// This is the Layer-1 `/new` operation.  Returns `true` when an active turn
    /// was cancelled.
    pub fn new_session(&self, session_id: &str) -> bool {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return false;
        };
        let was_active = slot.state.is_active();
        let _ = slot.cancel_tx.send_replace(true);
        slot.approval_tx = None;
        slot.state = TurnState::Idle;
        if was_active {
            slot.generation = slot.generation.saturating_add(1);
        }
        prune_idle_slot(&mut sessions, session_id);
        was_active
    }

    /// Subscribe to the cancellation channel for `session_id`.
    ///
    /// The subscription is immediate and does not touch any turn queue.  An
    /// unknown session is a protocol error; call [`Self::begin_turn`] first.
    pub fn subscribe(&self, session_id: &str) -> GatewayResult<watch::Receiver<bool>> {
        let sessions = self.lock_sessions();
        sessions
            .get(session_id)
            .map(|slot| slot.cancel_tx.subscribe())
            .ok_or_else(|| GatewayError::Protocol(format!("unknown session '{session_id}'")))
    }

    /// Alias for [`SessionTurnCoordinator::subscribe`].
    pub fn cancellation_receiver(&self, session_id: &str) -> GatewayResult<watch::Receiver<bool>> {
        self.subscribe(session_id)
    }

    /// Create a one-shot approval request for an active turn.
    ///
    /// The returned receiver is resolved by a Layer-1 [`ControlCommand::ApproveOnce`],
    /// [`ControlCommand::ApproveSession`], [`ControlCommand::Deny`], or
    /// [`ControlCommand::Stop`] command.  Only one approval may be pending per
    /// session at a time.
    pub fn request_approval(
        &self,
        session_id: &str,
    ) -> GatewayResult<oneshot::Receiver<ApprovalChoice>> {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return Err(GatewayError::Protocol(format!(
                "unknown session '{session_id}'"
            )));
        };
        match slot.state {
            TurnState::Running => {}
            TurnState::AwaitingApproval => {
                return Err(GatewayError::Protocol(format!(
                    "session '{session_id}' already has a pending approval"
                )));
            }
            TurnState::Idle | TurnState::Stopping => {
                return Err(GatewayError::Protocol(format!(
                    "session '{session_id}' has no running turn to approve"
                )));
            }
        }

        let (approval_tx, approval_rx) = oneshot::channel();
        slot.approval_tx = Some(approval_tx);
        slot.state = TurnState::AwaitingApproval;
        Ok(approval_rx)
    }

    /// Deliver an approval choice to the session's pending receiver.
    ///
    /// Returns `true` only when a pending receiver existed and accepted the
    /// decision.  Missing or already-closed approvals return `false` rather than
    /// blocking, which makes repeated control commands idempotent.
    pub fn resolve_approval(
        &self,
        session_id: &str,
        choice: ApprovalChoice,
    ) -> GatewayResult<bool> {
        let mut sessions = self.lock_sessions();
        let Some(slot) = sessions.get_mut(session_id) else {
            return Ok(false);
        };
        if slot.state != TurnState::AwaitingApproval {
            return Ok(false);
        }
        let Some(approval_tx) = slot.approval_tx.take() else {
            slot.state = TurnState::Running;
            return Ok(false);
        };
        let delivered = approval_tx.send(choice).is_ok();
        slot.state = TurnState::Running;
        if !delivered {
            slot.state = TurnState::Stopping;
        }
        Ok(delivered)
    }

    /// Alias for [`SessionTurnCoordinator::resolve_approval`].
    pub fn submit_approval(&self, session_id: &str, choice: ApprovalChoice) -> GatewayResult<bool> {
        self.resolve_approval(session_id, choice)
    }

    /// Approve the pending request once.
    pub fn approve_once(&self, session_id: &str) -> GatewayResult<bool> {
        self.resolve_approval(session_id, ApprovalChoice::ApproveOnce)
    }

    /// Approve matching requests for the rest of the session.
    pub fn approve_session(&self, session_id: &str) -> GatewayResult<bool> {
        self.resolve_approval(session_id, ApprovalChoice::ApproveSession)
    }

    /// Deny the pending request.
    pub fn deny(&self, session_id: &str) -> GatewayResult<bool> {
        self.resolve_approval(session_id, ApprovalChoice::Deny)
    }

    /// Return the current turn state for `session_id`.
    pub fn state(&self, session_id: &str) -> Option<TurnState> {
        self.lock_sessions().get(session_id).map(|slot| slot.state)
    }

    /// Return a status snapshot without waiting for the active turn.
    ///
    /// Unknown sessions report an idle, zero-generation snapshot.
    pub fn snapshot(&self, session_id: &str) -> SessionTurnSnapshot {
        let sessions = self.lock_sessions();
        match sessions.get(session_id) {
            Some(slot) => SessionTurnSnapshot {
                session_id: session_id.to_owned(),
                state: slot.state,
                active: slot.state.is_active(),
                cancelled: *slot.cancel_tx.borrow(),
                has_pending_approval: slot.approval_tx.is_some(),
                generation: slot.generation,
            },
            None => SessionTurnSnapshot {
                session_id: session_id.to_owned(),
                state: TurnState::Idle,
                active: false,
                cancelled: false,
                has_pending_approval: false,
                generation: 0,
            },
        }
    }

    /// Return whether any tracked session is currently running a turn or awaiting approval.
    ///
    /// Fails closed (returns `true`) if the internal session map mutex is poisoned.
    pub fn has_any_active_turn(&self) -> bool {
        let Ok(sessions) = self.sessions.lock() else {
            return true;
        };
        sessions.values().any(|slot| slot.state.is_active())
    }

    /// Apply a parsed Layer-1 control command immediately.
    ///
    /// No method on this path awaits a turn lock, model response, or Layer-2
    /// queue; the session state mutex is the only synchronization involved.
    pub fn handle_control_command(
        &self,
        session_id: &str,
        command: ControlCommand,
    ) -> GatewayResult<ControlOutcome> {
        match command {
            ControlCommand::Stop => Ok(ControlOutcome::Stopped {
                was_active: self.stop(session_id),
            }),
            ControlCommand::New => Ok(ControlOutcome::NewSession {
                cancelled_active: self.new_session(session_id),
            }),
            ControlCommand::Status => Ok(ControlOutcome::Status {
                snapshot: self.snapshot(session_id),
            }),
            ControlCommand::Queue => Ok(ControlOutcome::Queue {
                snapshot: self.snapshot(session_id),
            }),
            ControlCommand::ApproveOnce => {
                let delivered = self.approve_once(session_id)?;
                Ok(ControlOutcome::ApprovalResolved {
                    choice: ApprovalChoice::ApproveOnce,
                    delivered,
                })
            }
            ControlCommand::ApproveSession => {
                let delivered = self.approve_session(session_id)?;
                Ok(ControlOutcome::ApprovalResolved {
                    choice: ApprovalChoice::ApproveSession,
                    delivered,
                })
            }
            ControlCommand::Deny => {
                let delivered = self.deny(session_id)?;
                Ok(ControlOutcome::ApprovalResolved {
                    choice: ApprovalChoice::Deny,
                    delivered,
                })
            }
        }
    }

    /// Parse and apply a Layer-1 control command from message text.
    ///
    /// Returns `None` when the text is ordinary message content.  A parsed
    /// command is applied synchronously and never enters a turn queue.
    pub fn handle_control_text(
        &self,
        session_id: &str,
        text: &str,
    ) -> Option<GatewayResult<ControlOutcome>> {
        parse_control_command(text).map(|command| self.handle_control_command(session_id, command))
    }

    /// Number of sessions currently tracked by this coordinator.
    pub fn session_count(&self) -> usize {
        self.lock_sessions().len()
    }

    /// Allocate a non-zero generation strictly greater than any previously issued
    /// generation (and strictly greater than `existing`, if present).
    fn allocate_generation(&self, existing: Option<&SessionSlot>) -> u64 {
        let candidate = self.next_generation.fetch_add(1, Ordering::Relaxed).max(1);
        existing.map_or(candidate, |slot| {
            candidate.max(slot.generation.saturating_add(1))
        })
    }

    /// Lock the shared session map, recovering the state after a panic in a
    /// previous holder rather than propagating mutex poisoning.
    fn lock_sessions(&self) -> MutexGuard<'_, HashMap<String, SessionSlot>> {
        match self.sessions.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

/// Remove `session_id` once its slot is idle and has no pending approval.
fn prune_idle_slot(sessions: &mut HashMap<String, SessionSlot>, session_id: &str) {
    if sessions
        .get(session_id)
        .is_some_and(|slot| !slot.state.is_active() && slot.approval_tx.is_none())
    {
        sessions.remove(session_id);
        if sessions.capacity() > 64 && sessions.len().saturating_mul(4) < sessions.capacity() {
            sessions.shrink_to_fit();
        }
    }
}

impl fmt::Debug for SessionSlot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SessionSlot")
            .field("state", &self.state)
            .field("generation", &self.generation)
            .field("cancelled", &*self.cancel_tx.borrow())
            .field("has_pending_approval", &self.approval_tx.is_some())
            .finish()
    }
}

/// Validate a session identifier before storing it in the coordinator.
fn validate_session_id(session_id: &str) -> GatewayResult<()> {
    if session_id.is_empty() {
        return Err(GatewayError::Protocol(
            "session id must not be empty".to_owned(),
        ));
    }
    if session_id.len() > MAX_SESSION_ID_LEN {
        return Err(GatewayError::Protocol(format!(
            "session id must be at most {MAX_SESSION_ID_LEN} bytes"
        )));
    }
    if session_id.chars().any(char::is_control) {
        return Err(GatewayError::Protocol(
            "session id must not contain control characters".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn prunes_idle_slots_without_reusing_generations_or_dropping_active_turns() {
        let coordinator = SessionTurnCoordinator::new();
        assert_eq!(coordinator.session_count(), 0);

        let (_rx1, gen1) = coordinator.begin_turn_with_generation("s1").unwrap();
        assert_eq!(coordinator.session_count(), 1);
        assert!(coordinator.finish_turn("s1"));
        assert_eq!(coordinator.session_count(), 0);
        assert_eq!(coordinator.snapshot("s1").state, TurnState::Idle);
        assert!(!coordinator.finish_turn("s1"));

        let (_rx2, gen2) = coordinator.begin_turn_with_generation("s1").unwrap();
        assert!(gen2 > gen1);
        // Stale generation must not prune or clear the active slot.
        assert!(!coordinator.finish_turn_for_generation("s1", gen1));
        assert_eq!(coordinator.session_count(), 1);
        assert!(coordinator.snapshot("s1").is_active());
        assert!(coordinator.finish_turn_for_generation("s1", gen2));
        assert_eq!(coordinator.session_count(), 0);

        // `new_session` notifies cancellation, closes pending approval, and prunes.
        let (mut rx3, gen3) = coordinator.begin_turn_with_generation("s1").unwrap();
        let approval_rx = coordinator.request_approval("s1").unwrap();
        assert!(coordinator.new_session("s1"));
        assert_eq!(coordinator.session_count(), 0);
        assert!(*rx3.borrow_and_update());
        assert!(approval_rx.await.is_err());

        let (_rx4, gen4) = coordinator.begin_turn_with_generation("s1").unwrap();
        assert!(gen4 > gen3);
        assert!(coordinator.finish_turn_for_generation("s1", gen4));
        assert_eq!(coordinator.session_count(), 0);

        // Many transient sessions do not accumulate in the map.
        for idx in 0..200 {
            let id = format!("ephemeral-{idx}");
            let _ = coordinator.begin_turn(&id).unwrap();
            assert!(coordinator.finish_turn(&id));
        }
        assert_eq!(coordinator.session_count(), 0);
    }

    #[tokio::test]
    async fn reports_any_active_turn_across_sessions_and_states() {
        let coordinator = SessionTurnCoordinator::new();
        assert!(!coordinator.has_any_active_turn());

        let (_first_rx, first_generation) =
            coordinator.begin_turn_with_generation("first").unwrap();
        assert!(coordinator.has_any_active_turn());

        let approval_rx = coordinator.request_approval("first").unwrap();
        assert!(coordinator.has_any_active_turn());

        let (_second_rx, second_generation) =
            coordinator.begin_turn_with_generation("second").unwrap();
        assert!(coordinator.has_any_active_turn());

        assert!(coordinator.finish_turn_for_generation("first", first_generation));
        assert!(coordinator.has_any_active_turn());
        assert!(approval_rx.await.is_err());

        assert!(coordinator.finish_turn_for_generation("second", second_generation));
        assert!(!coordinator.has_any_active_turn());
    }

    #[test]
    fn parses_only_bounded_strict_approval_callback_data() {
        assert_eq!(
            parse_approval_callback_data("approve_once:call-1"),
            Some((ApprovalChoice::ApproveOnce, "call-1"))
        );
        assert_eq!(
            parse_approval_callback_data("approve_session:session_2"),
            Some((ApprovalChoice::ApproveSession, "session_2"))
        );
        assert_eq!(
            parse_approval_callback_data("approve_always:session_2"),
            Some((ApprovalChoice::ApproveAlways, "session_2"))
        );
        assert_eq!(
            parse_approval_callback_data("deny:call_3"),
            Some((ApprovalChoice::Deny, "call_3"))
        );

        for malformed in [
            "",
            "approve_once",
            "approve_once:",
            "approve_once:bad id",
            "approve_once:bad/id",
            "approve_once:bad:extra",
            "approve:call-1",
            "APPROVE_ONCE:call-1",
            "deny:call\n1",
            "deny:callé",
        ] {
            assert_eq!(
                parse_approval_callback_data(malformed),
                None,
                "{malformed:?}"
            );
        }

        let max_request = "a".repeat(MAX_APPROVAL_CALLBACK_REQUEST_BYTES);
        let max_data = format!("approve_session:{max_request}");
        assert_eq!(
            max_data.len(),
            MAX_APPROVAL_CALLBACK_DATA_BYTES,
            "{max_data}"
        );
        assert_eq!(
            parse_approval_callback_data(&max_data),
            Some((ApprovalChoice::ApproveSession, max_request.as_str()))
        );

        let oversized_request = format!("approve_once:{}", "a".repeat(49));
        assert_eq!(parse_approval_callback_data(&oversized_request), None);
        let oversized_data = format!("deny:{}", "a".repeat(60));
        assert_eq!(parse_approval_callback_data(&oversized_data), None);
    }
}
