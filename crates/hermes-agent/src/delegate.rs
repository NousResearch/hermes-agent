//! Depth-bounded subagent delegation with explicit parent/child session lineage.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use hermes_core::{
    AgentEvent, HermesError, HermesResult, Message, Role, SecretScope, SessionId, TokenUsage,
    truncate_head_tail,
};
use hermes_security::Redactor;
use hermes_storage::SessionStop;
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

use crate::engine::AIAgent;

/// Maximum number of subagent tasks accepted by one parallel delegation batch.
pub const MAX_PARALLEL_SUBAGENTS: usize = 8;

/// Maximum number of characters returned in a delegated summary.
const MAX_SUMMARY_CHARS: usize = 4_000;

/// Maximum number of characters used in a generated child-session title.
const MAX_TITLE_CHARS: usize = 120;

/// Maximum number of subagent delegations running concurrently per agent.
const MAX_CONCURRENT_SUBAGENTS_GLOBAL: usize = 32;

/// Maximum number of direct subagent delegations running concurrently per parent session.
const MAX_CONCURRENT_SUBAGENTS_PER_PARENT: usize = 8;

/// Cooperative, first-write-wins cancellation shared by one delegated run.
///
/// Cloning a token keeps the same stop reason and watch channel. Cancelling it
/// repeatedly or under a changed retry policy cannot clear the original stop.
#[derive(Clone)]
pub struct DelegateCancelToken {
    sender: watch::Sender<bool>,
    stop_reason: Arc<Mutex<Option<String>>>,
}

impl DelegateCancelToken {
    /// Construct an active token with no stop recorded.
    #[must_use]
    pub fn new() -> Self {
        let (sender, _receiver) = watch::channel(false);
        Self {
            sender,
            stop_reason: Arc::new(Mutex::new(None)),
        }
    }

    /// Record cancellation and notify all child-turn receivers.
    ///
    /// Returns `true` only for the call which recorded the first stop. Later
    /// calls preserve the first reason and return `false`.
    pub fn cancel(&self, reason: impl Into<String>) -> bool {
        let mut stop_reason = lock_unpoisoned(&self.stop_reason);
        if stop_reason.is_some() {
            return false;
        }
        let reason = reason.into();
        *stop_reason = Some(if reason.trim().is_empty() {
            "parent session stopped".to_owned()
        } else {
            reason
        });
        self.sender.send_replace(true);
        true
    }

    /// Whether this delegation has been stopped.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        *self.sender.borrow()
    }

    /// Return the first recorded stop reason, if cancelled.
    #[must_use]
    pub fn stop_reason(&self) -> Option<String> {
        lock_unpoisoned(&self.stop_reason).clone()
    }

    /// Subscribe a child turn to this delegation's cancellation signal.
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.sender.subscribe()
    }
}

impl Default for DelegateCancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DelegateCancelToken {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DelegateCancelToken")
            .field("cancelled", &self.is_cancelled())
            .field("stop_reason", &self.stop_reason())
            .finish()
    }
}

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

/// Result of committing one parent-session stop and interrupting its descendants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationStop {
    /// Durable first-write-wins parent stop.
    pub stop: SessionStop,
    /// Number of running descendant tokens newly interrupted by this stop call.
    pub interrupted_children: usize,
}

#[derive(Debug)]
struct ActiveDelegation {
    child_session_id: SessionId,
    token: DelegateCancelToken,
}

/// Per-parent delivery lock paired with a monotonic stop epoch.
///
/// `stop_session` advances the epoch while holding the lock after committing a
/// durable stop so an entering root turn can detect a racing stop even before
/// its cooperative cancellation watch is signalled.
#[derive(Debug, Default)]
pub(crate) struct DeliveryGate {
    lock: Mutex<()>,
    stop_epoch: AtomicU64,
}

impl DeliveryGate {
    pub(crate) fn lock(&self) -> MutexGuard<'_, ()> {
        lock_unpoisoned(&self.lock)
    }

    pub(crate) fn stop_epoch(&self) -> u64 {
        self.stop_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn bump_stop_epoch(&self) {
        self.stop_epoch.fetch_add(1, Ordering::AcqRel);
    }
}

/// Live child lineage and per-parent delivery synchronization for one agent.
#[derive(Debug)]
pub(crate) struct DelegateRegistry {
    next_generation: AtomicU64,
    running: Mutex<HashMap<SessionId, HashMap<u64, ActiveDelegation>>>,
    delivery_gates: Mutex<HashMap<SessionId, Weak<DeliveryGate>>>,
    max_concurrent_global: usize,
    max_concurrent_per_parent: usize,
}

impl Default for DelegateRegistry {
    fn default() -> Self {
        Self {
            next_generation: AtomicU64::new(0),
            running: Mutex::new(HashMap::new()),
            delivery_gates: Mutex::new(HashMap::new()),
            max_concurrent_global: MAX_CONCURRENT_SUBAGENTS_GLOBAL,
            max_concurrent_per_parent: MAX_CONCURRENT_SUBAGENTS_PER_PARENT,
        }
    }
}

impl DelegateRegistry {
    #[cfg(test)]
    fn with_limits(max_concurrent_global: usize, max_concurrent_per_parent: usize) -> Self {
        Self {
            max_concurrent_global,
            max_concurrent_per_parent,
            ..Self::default()
        }
    }

    pub(crate) fn delivery_gate(&self, parent_session_id: &SessionId) -> Arc<DeliveryGate> {
        let mut gates = lock_unpoisoned(&self.delivery_gates);
        gates.retain(|_, gate| gate.strong_count() > 0);
        if let Some(gate) = gates.get(parent_session_id).and_then(Weak::upgrade) {
            return gate;
        }
        let gate = Arc::new(DeliveryGate::default());
        gates.insert(parent_session_id.clone(), Arc::downgrade(&gate));
        gate
    }

    fn ensure_capacity(
        &self,
        running: &HashMap<SessionId, HashMap<u64, ActiveDelegation>>,
        parent_session_id: &SessionId,
    ) -> HermesResult<()> {
        let parent_active = running.get(parent_session_id).map_or(0, HashMap::len);
        if parent_active >= self.max_concurrent_per_parent {
            return Err(HermesError::Validation(format!(
                "concurrent subagent limit reached for parent session ({parent_active}/{})",
                self.max_concurrent_per_parent
            )));
        }
        let total_active: usize = running.values().map(HashMap::len).sum();
        if total_active >= self.max_concurrent_global {
            return Err(HermesError::Validation(format!(
                "global concurrent subagent limit reached ({total_active}/{})",
                self.max_concurrent_global
            )));
        }
        Ok(())
    }

    fn check_capacity(&self, parent_session_id: &SessionId) -> HermesResult<()> {
        let running = lock_unpoisoned(&self.running);
        self.ensure_capacity(&running, parent_session_id)
    }

    fn register(
        self: &Arc<Self>,
        parent_session_id: SessionId,
        child_session_id: SessionId,
    ) -> HermesResult<(DelegateCancelToken, DelegateRegistration)> {
        let mut running = lock_unpoisoned(&self.running);
        self.ensure_capacity(&running, &parent_session_id)?;
        let previous = self
            .next_generation
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |generation| {
                generation.checked_add(1)
            })
            .map_err(|_| HermesError::Storage("delegation generation exhausted".to_owned()))?;
        let generation = previous.saturating_add(1);
        let token = DelegateCancelToken::new();
        running
            .entry(parent_session_id.clone())
            .or_default()
            .insert(
                generation,
                ActiveDelegation {
                    child_session_id: child_session_id.clone(),
                    token: token.clone(),
                },
            );
        drop(running);
        Ok((
            token,
            DelegateRegistration {
                registry: Arc::clone(self),
                parent_session_id,
                child_session_id,
                generation,
            },
        ))
    }

    pub(crate) fn cancel_for_parent(&self, parent_session_id: &SessionId, reason: &str) -> usize {
        let tokens = {
            let running = lock_unpoisoned(&self.running);
            let mut queue = VecDeque::new();
            let mut visited = HashSet::new();
            let mut seen_generations = HashSet::new();
            let mut tokens = Vec::new();
            visited.insert(parent_session_id.clone());
            queue.push_back(parent_session_id.clone());
            while let Some(current_parent) = queue.pop_front() {
                if let Some(children) = running.get(&current_parent) {
                    for (&generation, active) in children {
                        if seen_generations.insert(generation) {
                            tokens.push(active.token.clone());
                        }
                        if visited.insert(active.child_session_id.clone()) {
                            queue.push_back(active.child_session_id.clone());
                        }
                    }
                }
            }
            tokens
        };
        tokens
            .into_iter()
            .filter(|token| token.cancel(reason.to_owned()))
            .count()
    }
}

/// Generation-owned live registration removed on every return and future drop.
pub(crate) struct DelegateRegistration {
    registry: Arc<DelegateRegistry>,
    parent_session_id: SessionId,
    child_session_id: SessionId,
    generation: u64,
}

impl Drop for DelegateRegistration {
    fn drop(&mut self) {
        let mut running = lock_unpoisoned(&self.registry.running);
        let should_remove_parent =
            running
                .get_mut(&self.parent_session_id)
                .is_some_and(|children| {
                    let removed = children
                        .get(&self.generation)
                        .is_some_and(|active| active.child_session_id == self.child_session_id);
                    if removed {
                        children.remove(&self.generation);
                    }
                    children.is_empty()
                });
        if should_remove_parent {
            running.remove(&self.parent_session_id);
        }
    }
}

/// Persists an interrupted child outcome if the delegation future is dropped.
struct SubagentRunGuard {
    agent: AIAgent,
    child_session_id: SessionId,
    prompt: String,
    _registration: DelegateRegistration,
    armed: bool,
}

impl SubagentRunGuard {
    fn new(
        agent: &AIAgent,
        child_session_id: SessionId,
        prompt: String,
        registration: DelegateRegistration,
    ) -> Self {
        Self {
            agent: agent.clone(),
            child_session_id,
            prompt,
            _registration: registration,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SubagentRunGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let summary = "Delegated turn interrupted before producing a terminal outcome.";
        if let Err(error) =
            record_failure_transcript(&self.agent, &self.child_session_id, &self.prompt, summary)
        {
            tracing::warn!(
                child_session_id = %self.child_session_id,
                %error,
                "failed to persist dropped subagent outcome"
            );
        }
    }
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

/// Run a bounded batch of delegated subagents without applying an extra secret scope.
///
/// Results retain the input specification order. An individual child failure is
/// returned in its corresponding slot without discarding sibling outcomes.
///
/// # Errors
///
/// Returns an outer error when the batch is empty or oversized, the depth cap
/// is reached, cancellation was already signalled, an ancestor was stopped, or
/// durable stop state cannot be read. Individual child failures occupy their
/// original result slots.
pub async fn run_subagents_parallel(
    agent: Arc<AIAgent>,
    parent_session_id: impl IntoSessionId,
    specs: Vec<SubagentSpec>,
    depth: usize,
    max_depth: usize,
    cancel: watch::Receiver<bool>,
) -> HermesResult<Vec<HermesResult<SubagentOutcome>>> {
    run_subagents_parallel_with_secrets(
        agent,
        parent_session_id,
        specs,
        depth,
        max_depth,
        cancel,
        None,
    )
    .await
}

/// Run a bounded batch of delegated subagents with summary redaction scoped to `secrets`.
///
/// Every task delegates to [`run_subagent_with_secrets`], preserving registry
/// capacity checks, lineage, cancellation propagation, and child evidence. The
/// semaphore bounds scheduling, while results are restored to input order.
///
/// # Errors
///
/// Returns an outer error when the batch is empty or oversized, the depth cap
/// is reached, cancellation was already signalled, an ancestor was stopped, or
/// durable stop state cannot be read. Individual child failures occupy their
/// original result slots.
pub async fn run_subagents_parallel_with_secrets(
    agent: Arc<AIAgent>,
    parent_session_id: impl IntoSessionId,
    specs: Vec<SubagentSpec>,
    depth: usize,
    max_depth: usize,
    cancel: watch::Receiver<bool>,
    secrets: Option<Arc<SecretScope>>,
) -> HermesResult<Vec<HermesResult<SubagentOutcome>>> {
    if specs.is_empty() {
        return Err(HermesError::Validation(
            "parallel delegation requires at least one subagent spec".to_owned(),
        ));
    }
    if specs.len() > MAX_PARALLEL_SUBAGENTS {
        return Err(HermesError::Validation(format!(
            "parallel delegation accepts at most {MAX_PARALLEL_SUBAGENTS} subagent specs (got {})",
            specs.len()
        )));
    }
    if depth >= max_depth {
        return Err(HermesError::Validation(format!(
            "delegation depth {depth} would reach max_depth {max_depth}"
        )));
    }
    if *cancel.borrow() {
        return Err(cancelled_before_start());
    }
    let parent_session_id = parent_session_id.into_session_id();
    if ancestor_session_stopped(agent.store_handle(), &parent_session_id)? {
        return Err(cancelled_before_start());
    }

    let result_count = specs.len();
    let semaphore = Arc::new(Semaphore::new(MAX_PARALLEL_SUBAGENTS));
    let mut tasks = JoinSet::new();
    let mut task_indices = HashMap::with_capacity(result_count);
    for (index, spec) in specs.into_iter().enumerate() {
        let agent = Arc::clone(&agent);
        let parent_session_id = parent_session_id.clone();
        let cancel = cancel.clone();
        let secrets = secrets.clone();
        let semaphore = Arc::clone(&semaphore);
        let abort_handle = tasks.spawn(async move {
            let Ok(_permit) = semaphore.acquire_owned().await else {
                return (
                    index,
                    Err(HermesError::Cancelled(
                        "parallel subagent scheduling cancelled".to_owned(),
                    )),
                );
            };
            let result = run_subagent_with_secrets(
                agent,
                parent_session_id,
                spec,
                depth,
                max_depth,
                cancel,
                secrets.as_deref(),
            )
            .await;
            (index, result)
        });
        task_indices.insert(abort_handle.id(), index);
    }
    Ok(collect_subagent_tasks(tasks, &task_indices, result_count).await)
}

/// Join every child task and restore result slots without panicking on task failure.
async fn collect_subagent_tasks(
    mut tasks: JoinSet<(usize, HermesResult<SubagentOutcome>)>,
    task_indices: &HashMap<tokio::task::Id, usize>,
    result_count: usize,
) -> Vec<HermesResult<SubagentOutcome>> {
    let mut results: Vec<Option<HermesResult<SubagentOutcome>>> =
        (0..result_count).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((index, result)) => {
                if let Some(slot) = results.get_mut(index) {
                    *slot = Some(result);
                }
            }
            Err(error) => {
                let result = if error.is_cancelled() {
                    Err(HermesError::Cancelled(
                        "delegated subagent task cancelled".to_owned(),
                    ))
                } else {
                    Err(HermesError::Tool(
                        "delegated subagent task failed".to_owned(),
                    ))
                };
                if let Some(slot) = task_indices
                    .get(&error.id())
                    .and_then(|index| results.get_mut(*index))
                {
                    *slot = Some(result);
                }
            }
        }
    }
    results
        .into_iter()
        .map(|result| {
            result.unwrap_or_else(|| {
                Err(HermesError::Cancelled(
                    "delegated subagent task returned no result".to_owned(),
                ))
            })
        })
        .collect()
}

/// Run a delegated subagent inside a new child session linked to its parent.
///
/// The function enforces `depth < max_depth`, persists the child session and
/// transcript in the shared [`hermes_storage::StateStore`], emits
/// [`AgentEvent::SubagentUpdated`] with `running`, then `completed` or `failed`,
/// and returns a bounded summary. Turn-level failures are reported through
/// [`SubagentOutcome::ok`] after the failed transcript has been recorded.
///
/// A durable parent stop prevents new delegation admission, interrupts every
/// registered descendant, and revokes terminal parent delivery. Child evidence
/// is still retained, including when this future itself is dropped. A later new
/// parent turn cannot reactivate an older delegation's cancellation token.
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
    run_subagent_with_secrets(
        agent,
        parent_session_id,
        spec,
        depth,
        max_depth,
        cancel,
        None,
    )
    .await
}

/// Run a delegated subagent inside a new child session, scrubbing both built-in
/// secret shapes and any explicit [`SecretScope`] entries from child summaries
/// and error messages before truncation.
#[allow(clippy::too_many_lines)]
pub async fn run_subagent_with_secrets<A, P>(
    agent: A,
    parent_session_id: P,
    spec: SubagentSpec,
    depth: usize,
    max_depth: usize,
    cancel: watch::Receiver<bool>,
    secrets: Option<&SecretScope>,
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
        return Err(cancelled_before_start());
    }

    // Admission, lineage registration, and the running notice are serialized
    // with session stop. A child that starts first is therefore visible to the
    // stop; a stop that commits first refuses the child instead.
    let delivery_gate = agent.delegations().delivery_gate(&parent_session_id);
    let (token, child_session_id, mut run_guard) = {
        let _delivery = delivery_gate.lock();
        if ancestor_session_stopped(agent.store_handle(), &parent_session_id)? {
            return Err(cancelled_before_start());
        }
        agent.delegations().check_capacity(&parent_session_id)?;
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
        let (token, registration) = match agent
            .delegations()
            .register(parent_session_id.clone(), child.id.clone())
        {
            Ok(pair) => pair,
            Err(error) => {
                let _ = agent.store_handle().delete_session(&child.id);
                return Err(error);
            }
        };
        let run_guard =
            SubagentRunGuard::new(agent, child.id.clone(), spec.prompt.clone(), registration);
        if *cancel.borrow()
            || token.is_cancelled()
            || ancestor_session_stopped(agent.store_handle(), &parent_session_id)?
        {
            token.cancel("parent session stopped before child start");
            return Err(cancelled_before_start());
        }
        agent.emit_for_session(
            &parent_session_id,
            AgentEvent::SubagentUpdated {
                child_id: child.id.clone(),
                label: spec.role.clone(),
                state: "running".to_owned(),
            },
        );
        (token, child.id, run_guard)
    };

    let result = await_child_turn(
        agent.run_turn_with_delegation_limit(
            &child_session_id,
            &spec.prompt,
            token.subscribe(),
            spec.max_iterations.max(1),
            depth.saturating_add(1),
            max_depth,
        ),
        cancel.clone(),
        &token,
    )
    .await;

    let stopped = parent_delivery_revoked(agent, &parent_session_id, &cancel, &token);
    match result {
        Ok(outcome) => {
            let summary = if outcome.final_response.trim().is_empty() {
                "Subagent completed without producing a textual summary.".to_owned()
            } else {
                format_subagent_summary(&outcome.final_response, secrets)
            };
            run_guard.disarm();
            if stopped {
                return Err(HermesError::Cancelled(
                    "subagent outcome retained after parent session stop".to_owned(),
                ));
            }
            // Recheck while holding the same gate used by stop so a terminal
            // event is ordered wholly before or wholly after the stop commit.
            let _delivery = delivery_gate.lock();
            if parent_delivery_revoked(agent, &parent_session_id, &cancel, &token) {
                return Err(HermesError::Cancelled(
                    "subagent outcome retained after parent session stop".to_owned(),
                ));
            }
            agent.emit_for_session(
                &parent_session_id,
                AgentEvent::SubagentUpdated {
                    child_id: child_session_id.clone(),
                    label: spec.role.clone(),
                    state: "completed".to_owned(),
                },
            );
            Ok(SubagentOutcome {
                child_session_id,
                summary,
                usage: outcome.usage,
                ok: true,
            })
        }
        Err(error) => {
            let summary = format_subagent_summary(&error.to_string(), secrets);
            if let Err(record_error) =
                record_failure_transcript(agent, &child_session_id, &spec.prompt, &summary)
            {
                tracing::warn!(
                    child_session_id = %child_session_id,
                    %record_error,
                    "failed to persist subagent failure transcript"
                );
            }
            run_guard.disarm();
            if stopped {
                return Err(HermesError::Cancelled(
                    "subagent failure retained after parent session stop".to_owned(),
                ));
            }
            let _delivery = delivery_gate.lock();
            if parent_delivery_revoked(agent, &parent_session_id, &cancel, &token) {
                return Err(HermesError::Cancelled(
                    "subagent failure retained after parent session stop".to_owned(),
                ));
            }
            agent.emit_for_session(
                &parent_session_id,
                AgentEvent::SubagentUpdated {
                    child_id: child_session_id.clone(),
                    label: spec.role.clone(),
                    state: "failed".to_owned(),
                },
            );
            Ok(SubagentOutcome {
                child_session_id,
                summary,
                usage: TokenUsage::default(),
                ok: false,
            })
        }
    }
}

/// Drive a child to a retained terminal outcome while linking its token to the
/// parent's cooperative watch. A dropped, still-false parent sender simply
/// removes the optional parent link; it does not fabricate cancellation.
async fn await_child_turn<T>(
    child_turn: impl Future<Output = T>,
    mut parent_cancel: watch::Receiver<bool>,
    token: &DelegateCancelToken,
) -> T {
    tokio::pin!(child_turn);
    loop {
        if *parent_cancel.borrow() {
            token.cancel("parent session stopped");
        }
        tokio::select! {
            result = &mut child_turn => break result,
            changed = parent_cancel.changed() => {
                if *parent_cancel.borrow() {
                    token.cancel("parent session stopped");
                }
                if changed.is_err() {
                    break child_turn.await;
                }
            }
        }
    }
}

fn cancelled_before_start() -> HermesError {
    HermesError::Cancelled("subagent delegation cancelled before start".to_owned())
}

/// Check durable and token-local revocation. Storage failures suppress parent
/// delivery rather than risking a late wake with incomplete stop information.
fn parent_delivery_revoked(
    agent: &AIAgent,
    parent_session_id: &SessionId,
    parent_cancel: &watch::Receiver<bool>,
    token: &DelegateCancelToken,
) -> bool {
    if token.is_cancelled() || *parent_cancel.borrow() {
        return true;
    }
    match ancestor_session_stopped(agent.store_handle(), parent_session_id) {
        Ok(stopped) => stopped,
        Err(error) => {
            tracing::warn!(
                parent_session_id = %parent_session_id,
                %error,
                "could not verify parent delivery state; suppressing subagent notice"
            );
            true
        }
    }
}

/// Check whether `session_id` or any persisted ancestor has a durable stop.
fn ancestor_session_stopped(
    store: &hermes_storage::StateStore,
    session_id: &SessionId,
) -> HermesResult<bool> {
    let mut current = Some(session_id.clone());
    let mut visited = HashSet::new();
    while let Some(id) = current {
        if !visited.insert(id.clone()) {
            break;
        }
        if store.session_stop(&id)?.is_some() {
            return Ok(true);
        }
        current = store
            .get_session(&id)?
            .and_then(|session| session.parent_session_id);
    }
    Ok(false)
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

/// Redact secrets before head/tail truncation so a secret straddling a
/// truncation boundary cannot leak partial fragments.
fn format_subagent_summary(text: &str, secrets: Option<&SecretScope>) -> String {
    let redacted = Redactor::redact_text(text, secrets);
    truncate_head_tail(&redacted, MAX_SUMMARY_CHARS)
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

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
    use hermes_skills::SkillManager;
    use hermes_terminal::{BackgroundProcessRegistry, ExecOutput, ExecRequest, TerminalBackend};
    use hermes_tools::registry::ToolRegistry;

    use super::*;
    use crate::engine::AgentConfig;
    use crate::interceptor::AllowAllApprovalHandler;

    struct EchoProvider;

    #[async_trait::async_trait]
    impl LlmProvider for EchoProvider {
        fn name(&self) -> &'static str {
            "parallel-echo"
        }

        async fn complete(
            &self,
            request: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            let prompt = request
                .messages
                .iter()
                .rev()
                .find(|message| message.role == Role::User)
                .map_or("missing prompt", |message| message.content.as_str())
                .to_owned();
            let delay_ms = if prompt.ends_with('0') { 30 } else { 5 };
            tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
            Ok(ChatResponse {
                message: Message::assistant(prompt, None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: request.model.clone(),
            })
        }
    }

    struct TestTerminal;

    #[async_trait::async_trait]
    impl TerminalBackend for TestTerminal {
        fn kind(&self) -> hermes_core::TerminalBackendKind {
            hermes_core::TerminalBackendKind::Local
        }

        async fn execute(&self, _request: &ExecRequest) -> HermesResult<ExecOutput> {
            Ok(ExecOutput {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    struct ParallelHarness {
        _dir: tempfile::TempDir,
        agent: Arc<AIAgent>,
        store: Arc<hermes_storage::StateStore>,
    }

    fn parallel_harness() -> ParallelHarness {
        let dir = tempfile::tempdir().unwrap();
        let home = hermes_core::HermesHome::new(dir.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(hermes_storage::StateStore::open_in_memory().unwrap());
        let skills = Arc::new(SkillManager::new(&home, Vec::new()));
        let provider: Arc<dyn LlmProvider> = Arc::new(EchoProvider);
        let terminal: Arc<dyn TerminalBackend> = Arc::new(TestTerminal);
        let background = Arc::new(BackgroundProcessRegistry::new(&workspace));
        let agent = Arc::new(
            AIAgent::new(
                AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 128_000,
                    workspace_root: workspace,
                    home: home.clone(),
                },
                provider,
                Arc::new(ToolRegistry::new()),
                Arc::clone(&store),
                skills,
                Arc::new(SecretScope::in_memory()),
                Arc::new(AllowAllApprovalHandler),
                terminal,
                background,
                Vec::new(),
            )
            .unwrap(),
        );
        ParallelHarness {
            _dir: dir,
            agent,
            store,
        }
    }

    fn parallel_spec(index: usize) -> SubagentSpec {
        SubagentSpec {
            role: format!("role-{index}"),
            prompt: format!("parallel-task-{index}"),
            max_iterations: 2,
        }
    }

    #[tokio::test]
    async fn parallel_delegation_rejects_invalid_batches_before_spawning() {
        let harness = parallel_harness();
        let parent = harness.agent.new_session("Parallel parent", "cli").unwrap();

        let empty = run_subagents_parallel(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            Vec::new(),
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(empty, HermesError::Validation(_)), "{empty}");

        let oversized = run_subagents_parallel(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            (0..=MAX_PARALLEL_SUBAGENTS).map(parallel_spec).collect(),
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(oversized, HermesError::Validation(_)),
            "{oversized}"
        );

        let depth = run_subagents_parallel(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            vec![parallel_spec(0)],
            2,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap_err();
        assert!(matches!(depth, HermesError::Validation(_)), "{depth}");

        let cancelled = run_subagents_parallel(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            vec![parallel_spec(0)],
            0,
            2,
            watch::channel(true).1,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(cancelled, HermesError::Cancelled(_)),
            "{cancelled}"
        );
        assert_eq!(
            harness.store.list_child_sessions(&parent.id).unwrap().len(),
            0
        );
    }

    #[tokio::test]
    async fn parallel_delegation_preserves_input_order() {
        let harness = parallel_harness();
        let parent = harness.agent.new_session("Ordered parent", "cli").unwrap();
        let results = run_subagents_parallel(
            Arc::clone(&harness.agent),
            parent.id.clone(),
            (0..3).map(parallel_spec).collect(),
            0,
            2,
            watch::channel(false).1,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 3);
        for (index, result) in results.into_iter().enumerate() {
            let outcome = result.unwrap();
            assert!(outcome.ok);
            assert_eq!(outcome.summary, format!("parallel-task-{index}"));
        }
    }

    #[tokio::test]
    async fn parallel_result_collection_restores_order_and_captures_error_slots() {
        let mut tasks = JoinSet::new();
        let mut task_indices = HashMap::new();
        let mut abort_middle = None;
        for index in 0..3 {
            let abort_handle = tasks.spawn(async move {
                let delay_ms = if index == 0 { 30 } else { 5 };
                tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                (
                    index,
                    Ok(SubagentOutcome {
                        child_session_id: SessionId(format!("child-{index}")),
                        summary: format!("result-{index}"),
                        usage: TokenUsage::default(),
                        ok: true,
                    }),
                )
            });
            task_indices.insert(abort_handle.id(), index);
            if index == 1 {
                abort_middle = Some(abort_handle);
            }
        }
        if let Some(handle) = abort_middle {
            handle.abort();
        }

        let results = collect_subagent_tasks(tasks, &task_indices, 3).await;
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].as_ref().unwrap().summary, "result-0");
        assert!(matches!(
            results[1].as_ref().unwrap_err(),
            HermesError::Cancelled(_)
        ));
        assert_eq!(results[2].as_ref().unwrap().summary, "result-2");
    }

    #[test]
    fn delivery_gates_prunes_expired_weak_entries() {
        let registry = DelegateRegistry::default();
        let active_session = SessionId("active-parent".to_owned());
        let active_gate = registry.delivery_gate(&active_session);

        for index in 0..64 {
            let ephemeral = SessionId(format!("ephemeral-parent-{index}"));
            let gate = registry.delivery_gate(&ephemeral);
            gate.bump_stop_epoch();
            drop(gate);
        }

        let probe_session = SessionId("probe-parent".to_owned());
        let probe_gate = registry.delivery_gate(&probe_session);
        assert_eq!(lock_unpoisoned(&registry.delivery_gates).len(), 2);

        let same_active = registry.delivery_gate(&active_session);
        assert!(Arc::ptr_eq(&active_gate, &same_active));
        drop(same_active);
        drop(active_gate);
        drop(probe_gate);

        let final_gate = registry.delivery_gate(&SessionId("final-parent".to_owned()));
        assert_eq!(lock_unpoisoned(&registry.delivery_gates).len(), 1);
        drop(final_gate);
    }

    #[test]
    fn cancel_for_parent_traverses_transitive_descendants_and_cycles() {
        let registry = Arc::new(DelegateRegistry::default());
        let parent = SessionId("parent".to_owned());
        let child = SessionId("child".to_owned());
        let grandchild = SessionId("grandchild".to_owned());
        let sibling = SessionId("sibling".to_owned());

        let (child_token, _child_reg) = registry.register(parent.clone(), child.clone()).unwrap();
        let (grandchild_token, _grandchild_reg) = registry
            .register(child.clone(), grandchild.clone())
            .unwrap();
        let (cycle_token, _cycle_reg) = registry.register(grandchild, parent.clone()).unwrap();
        let (sibling_token, _sibling_reg) = registry
            .register(SessionId("other-parent".to_owned()), sibling)
            .unwrap();

        assert_eq!(registry.cancel_for_parent(&parent, "stop-root"), 3);
        assert!(child_token.is_cancelled());
        assert!(grandchild_token.is_cancelled());
        assert!(cycle_token.is_cancelled());
        assert!(!sibling_token.is_cancelled());
        assert_eq!(child_token.stop_reason().as_deref(), Some("stop-root"));
        assert_eq!(grandchild_token.stop_reason().as_deref(), Some("stop-root"));
        assert_eq!(registry.cancel_for_parent(&parent, "stop-again"), 0);
    }

    #[test]
    fn format_subagent_summary_redacts_secrets_before_truncation() {
        let mut scope = SecretScope::in_memory();
        let scoped_secret = "scoped_subagent_secret_token_xyz";
        scope.set("SUBAGENT_SECRET", scoped_secret).unwrap();

        // Place both a scoped secret (32 chars) and a pattern-matched key (34 chars)
        // straddling the 65% head cut so a raw prefix would leak if truncation ran first,
        // while the 10-char `[REDACTED]` replacement fits intact before the cut.
        let head_cut = MAX_SUMMARY_CHARS.saturating_sub(48).saturating_mul(65) / 100;
        let scoped_payload = format!(
            "{}{scoped_secret}{}",
            "a".repeat(head_cut.saturating_sub(12)),
            "b".repeat(5_000)
        );
        let scoped_summary = format_subagent_summary(&scoped_payload, Some(&scope));
        assert!(!scoped_summary.contains("scoped_sub"), "{scoped_summary}");
        assert!(!scoped_summary.contains("token_xyz"), "{scoped_summary}");
        assert!(scoped_summary.contains("[REDACTED]"));

        // Pattern-based redaction also runs even when `secrets` is `None` (e.g. error strings).
        let pattern_secret = "sk-proj-1234567890abcdefghijklmnop";
        let err_payload = format!(
            "provider failed: {}{pattern_secret}{}",
            "e".repeat(head_cut.saturating_sub(29)),
            "z".repeat(5_000)
        );
        let err_summary = format_subagent_summary(&err_payload, None);
        assert!(!err_summary.contains("sk-proj-1234"), "{err_summary}");
        assert!(!err_summary.contains("ghijklmnop"), "{err_summary}");
        assert!(err_summary.contains("[REDACTED]"));
    }

    #[test]
    fn registry_enforces_per_parent_and_global_concurrency_caps_and_releases_on_drop() {
        let registry = Arc::new(DelegateRegistry::with_limits(3, 2));
        let p1 = SessionId("parent-1".to_owned());
        let p2 = SessionId("parent-2".to_owned());

        let (_t1, r1) = registry
            .register(p1.clone(), SessionId("c1".to_owned()))
            .unwrap();
        let (_t2, r2) = registry
            .register(p1.clone(), SessionId("c2".to_owned()))
            .unwrap();

        // 3rd child for p1 hits the per-parent cap (2).
        let per_parent_err = registry
            .register(p1.clone(), SessionId("c3".to_owned()))
            .err()
            .unwrap();
        assert!(
            matches!(per_parent_err, HermesError::Validation(_)),
            "{per_parent_err:?}"
        );

        // p2 can still claim the 3rd global slot, then hits the global cap (3).
        let (_t3, r3) = registry
            .register(p2.clone(), SessionId("c4".to_owned()))
            .unwrap();
        let global_err = registry
            .register(p2.clone(), SessionId("c5".to_owned()))
            .err()
            .unwrap();
        assert!(
            matches!(global_err, HermesError::Validation(_)),
            "{global_err:?}"
        );

        // Dropping r1 frees both a p1 slot and a global slot.
        drop(r1);
        let (_t4, r4) = registry
            .register(p1.clone(), SessionId("c6".to_owned()))
            .unwrap();
        assert!(registry.register(p1, SessionId("c7".to_owned())).is_err());

        drop(r2);
        drop(r3);
        drop(r4);
        assert_eq!(lock_unpoisoned(&registry.running).len(), 0);
    }
}
