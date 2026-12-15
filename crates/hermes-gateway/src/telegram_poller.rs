#![forbid(unsafe_code)]

//! Outbound-only Telegram Bot API long-polling with fail-closed authorization.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use hermes_agent::AIAgent;
use hermes_core::{AgentEvent, ApprovalChoice, HermesError, HermesResult, SessionId};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use tokio::sync::{Mutex as AsyncMutex, OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio::task::JoinSet;

use crate::adapters::{
    TELEGRAM_PLATFORM, TelegramAdapter, TelegramIncomingMessage, TelegramUpdate,
};
use crate::server::{
    GatewayAgent, GatewayApprovalBroker, TurnControls, cancel_session,
    run_controlled_turn_with_broker,
};

const INITIAL_BACKOFF: Duration = Duration::from_secs(1);
const DEFAULT_BACKOFF_CAP: Duration = Duration::from_secs(30);
const MAX_UPDATE_TASKS: usize = 32;

/// Validated Telegram polling and authorization configuration.
#[derive(Debug, Clone)]
pub struct TelegramPollerConfig {
    /// Pre-authorized numeric Telegram user IDs. An empty set requires pairing.
    pub allowed_users: BTreeSet<String>,
    /// Optional chat allowlist. An empty set accepts every chat.
    pub allowed_chats: BTreeSet<String>,
    /// Telegram long-poll timeout, capped at 50 seconds.
    pub poll_timeout_secs: u16,
    /// Maximum sleep between retries after transient polling errors.
    pub max_backoff: Duration,
}

impl Default for TelegramPollerConfig {
    fn default() -> Self {
        Self {
            allowed_users: BTreeSet::new(),
            allowed_chats: BTreeSet::new(),
            poll_timeout_secs: 30,
            max_backoff: DEFAULT_BACKOFF_CAP,
        }
    }
}

impl TelegramPollerConfig {
    /// Parse comma-separated numeric user and chat allowlists fail-closed.
    pub fn from_lists(users: &str, chats: &str) -> HermesResult<Self> {
        Ok(Self {
            allowed_users: parse_id_list(users, "TELEGRAM_ALLOWED_USERS", true)?,
            allowed_chats: parse_id_list(chats, "TELEGRAM_ALLOWED_CHATS", false)?,
            ..Self::default()
        })
    }
}

fn parse_id_list(raw: &str, setting: &str, positive: bool) -> HermesResult<BTreeSet<String>> {
    let mut ids = BTreeSet::new();
    for item in raw
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let id = item.parse::<i64>().map_err(|_| {
            HermesError::Validation(format!(
                "{setting} entries must be numeric Telegram IDs; invalid entry '{item}'"
            ))
        })?;
        if positive && id <= 0 {
            return Err(HermesError::Validation(format!(
                "{setting} user IDs must be positive; invalid entry '{item}'"
            )));
        }
        ids.insert(id.to_string());
    }
    if ids.is_empty() && !raw.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{setting} must contain at least one numeric Telegram ID"
        )));
    }
    Ok(ids)
}

/// Supervised outbound-only Telegram worker.
pub struct TelegramPoller {
    adapter: Arc<TelegramAdapter>,
    agent: Arc<dyn GatewayAgent>,
    store: Arc<StateStore>,
    pairing: Arc<Mutex<PairingGate>>,
    approval_broker: Arc<GatewayApprovalBroker>,
    controls: Arc<TurnControls>,
    chat_locks: Arc<Mutex<HashMap<i64, Arc<AsyncMutex<()>>>>>,
    chat_queues: Mutex<HashMap<i64, mpsc::UnboundedSender<TelegramUpdate>>>,
    task_limit: Arc<Semaphore>,
    config: TelegramPollerConfig,
}

impl TelegramPoller {
    /// Construct a worker over the gateway's real agent, database, pairing gate,
    /// and approval broker.
    pub fn new(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self::from_backend(adapter, agent, store, pairing, approval_broker, config)
    }

    #[cfg(test)]
    fn new_for_test(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<dyn GatewayAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self::from_backend(adapter, agent, store, pairing, approval_broker, config)
    }

    fn from_backend(
        adapter: Arc<TelegramAdapter>,
        agent: Arc<dyn GatewayAgent>,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        approval_broker: Arc<GatewayApprovalBroker>,
        config: TelegramPollerConfig,
    ) -> Self {
        Self {
            adapter,
            agent,
            store,
            pairing,
            approval_broker,
            controls: Arc::new(TurnControls::default()),
            chat_locks: Arc::new(Mutex::new(HashMap::new())),
            chat_queues: Mutex::new(HashMap::new()),
            task_limit: Arc::new(Semaphore::new(MAX_UPDATE_TASKS)),
            config,
        }
    }

    /// Run until `shutdown` becomes true or its sender is dropped.
    ///
    /// Every accepted update advances the offset exactly once, including denied,
    /// malformed, and non-text updates, so retrying a transient error cannot
    /// repeatedly execute the same command. Long polls and backoff sleeps are
    /// cancelled immediately by the shutdown watch.
    pub async fn run(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) -> HermesResult<()> {
        let mut offset = None;
        let mut backoff = INITIAL_BACKOFF;
        let mut tasks = JoinSet::new();
        'poll: loop {
            if *shutdown.borrow_and_update() {
                break;
            }
            tokio::select! {
                () = wait_for_shutdown(&mut shutdown) => break,
                completed = tasks.join_next(), if !tasks.is_empty() => {
                    if let Some(Err(error)) = completed {
                        tracing::warn!(%error, "Telegram update task failed");
                    }
                }
                result = self.adapter.get_updates(offset, self.config.poll_timeout_secs) => {
                    match result {
                        Ok(updates) => {
                            backoff = INITIAL_BACKOFF;
                            for update in updates {
                                if let Some(next) = update.update_id.checked_add(1) {
                                    offset = Some(offset.map_or(next, |current: i64| current.max(next)));
                                }
                                let out_of_band = is_out_of_band_update(&update);
                                let queued = if out_of_band {
                                    None
                                } else {
                                    self.enqueue_chat_update(update.clone())
                                };
                                if !out_of_band && queued.is_none() {
                                    continue;
                                }
                                let Some(permit) = self.acquire_task_permit(&mut shutdown).await else {
                                    break 'poll;
                                };
                                if let Some((chat, receiver)) = queued {
                                    let worker = Arc::clone(&self);
                                    tasks.spawn(async move {
                                        let _permit = permit;
                                        worker.process_chat_queue(chat, receiver).await;
                                    });
                                } else {
                                    let worker = Arc::clone(&self);
                                    tasks.spawn(async move {
                                        let _permit = permit;
                                        if let Err(error) = worker.process_update(&update).await {
                                            tracing::warn!(%error, "Telegram control update failed");
                                        }
                                    });
                                }
                            }
                        }
                        Err(error) => {
                            tracing::warn!(%error, backoff_ms = backoff.as_millis(), "Telegram polling failed; retrying");
                            let sleep = tokio::time::sleep(backoff);
                            tokio::pin!(sleep);
                            tokio::select! {
                                () = &mut sleep => {}
                                () = wait_for_shutdown(&mut shutdown) => break,
                            }
                            backoff = backoff
                                .checked_mul(2)
                                .unwrap_or(self.config.max_backoff)
                                .min(self.config.max_backoff);
                        }
                    }
                }
            }
        }
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
        Ok(())
    }

    async fn acquire_task_permit(
        &self,
        shutdown: &mut watch::Receiver<bool>,
    ) -> Option<OwnedSemaphorePermit> {
        tokio::select! {
            () = wait_for_shutdown(shutdown) => None,
            permit = Arc::clone(&self.task_limit).acquire_owned() => permit.ok(),
        }
    }

    fn enqueue_chat_update(
        &self,
        mut update: TelegramUpdate,
    ) -> Option<(i64, mpsc::UnboundedReceiver<TelegramUpdate>)> {
        let chat = update.message.as_ref()?.chat.id;
        let mut queues = match self.chat_queues.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(sender) = queues.get(&chat) {
            match sender.send(update) {
                Ok(()) => return None,
                Err(error) => {
                    update = error.0;
                    queues.remove(&chat);
                }
            }
        }
        let (sender, receiver) = mpsc::unbounded_channel();
        if sender.send(update).is_err() {
            return None;
        }
        queues.insert(chat, sender);
        Some((chat, receiver))
    }

    async fn process_chat_queue(
        &self,
        chat: i64,
        mut receiver: mpsc::UnboundedReceiver<TelegramUpdate>,
    ) {
        while let Some(update) = receiver.recv().await {
            if let Err(error) = self.process_update(&update).await {
                tracing::warn!(%error, chat_id = chat, "Telegram turn update failed");
            }
            let queue_empty = {
                let mut queues = match self.chat_queues.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if receiver.is_empty() {
                    queues.remove(&chat);
                    true
                } else {
                    false
                }
            };
            if queue_empty {
                break;
            }
        }
    }

    /// Authorize and process one already-received update.
    pub async fn process_update(&self, update: &TelegramUpdate) -> HermesResult<()> {
        let Some(message) = update.message.as_ref() else {
            return Ok(());
        };
        let Some(sender) = message.from.as_ref().filter(|sender| !sender.is_bot) else {
            return Ok(());
        };
        let Some(text) = message
            .text
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
        else {
            return Ok(());
        };
        let chat_id = message.chat.id.to_string();
        let user_id = sender.id.to_string();
        if !self.config.allowed_chats.is_empty() && !self.config.allowed_chats.contains(&chat_id) {
            tracing::warn!(chat_id = %chat_id, "Telegram message refused by chat allowlist");
            return Ok(());
        }

        if command(text).is_some_and(|(name, _)| name == "pair") {
            return self.handle_pair(message, text).await;
        }
        if !self.is_authorized(&user_id) {
            tracing::warn!("Telegram sender refused by user allowlist/pairing policy");
            return Ok(());
        }
        self.process_authorized(message, text, &chat_id).await
    }

    fn pairing_lock(&self) -> MutexGuard<'_, PairingGate> {
        match self.pairing.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn is_authorized(&self, user_id: &str) -> bool {
        self.config.allowed_users.contains(user_id)
            || self
                .pairing_lock()
                .is_authorized(TELEGRAM_PLATFORM, user_id)
    }

    async fn handle_pair(&self, message: &TelegramIncomingMessage, text: &str) -> HermesResult<()> {
        let chat_id = message.chat.id.to_string();
        let Some(user) = message.from.as_ref() else {
            return Ok(());
        };
        let user_id = user.id.to_string();
        let Some((_, code)) = command(text).filter(|(_, code)| !code.is_empty()) else {
            return self
                .adapter
                .send_chunked(&chat_id, "Usage: /pair <single-use-code>")
                .await;
        };
        let result = self.pairing_lock().pair(TELEGRAM_PLATFORM, &user_id, code);
        match result {
            Ok(()) => {
                self.adapter
                    .send_chunked(&chat_id, "Pairing accepted. You may now use Hermes.")
                    .await
            }
            Err(_) => {
                self.adapter
                    .send_chunked(&chat_id, "Pairing refused: invalid or expired code.")
                    .await
            }
        }
    }

    async fn process_authorized(
        &self,
        message: &TelegramIncomingMessage,
        text: &str,
        chat_id: &str,
    ) -> HermesResult<()> {
        let session_id = telegram_session_id(message.chat.id);
        if let Some((operator, argument)) = command(text) {
            match operator {
                "start" | "help" if argument.is_empty() => {
                    return self.adapter.send_chunked(chat_id, HELP_TEXT).await;
                }
                "status" if argument.is_empty() => return self.send_status(&session_id).await,
                "stop" if argument.is_empty() => {
                    return self.stop_session_turn(&session_id, chat_id).await;
                }
                "new" if argument.is_empty() => return self.reset_session(&session_id).await,
                "approve" | "deny" if !argument.is_empty() => {
                    return self.resolve_approval(chat_id, operator, argument).await;
                }
                _ if is_operator_name(operator) => {
                    return self
                        .adapter
                        .send_chunked(chat_id, "Invalid operator command. Use /help for usage.")
                        .await;
                }
                _ => {}
            }
        }
        self.run_agent_turn(&session_id, chat_id, text).await
    }

    async fn send_status(&self, session_id: &SessionId) -> HermesResult<()> {
        let chat_id = session_id
            .as_str()
            .strip_prefix("telegram-")
            .unwrap_or(session_id.as_str());
        let messages = self
            .store
            .get_session(session_id)?
            .map_or(0, |session| session.message_count);
        self.store.check_ready()?;
        self.adapter
            .send_chunked(
                chat_id,
                &format!(
                    "Hermes status: ok\nSQLite: ready\nSession: {session_id}\nMessages: {messages}\nPending approvals: {}\nMCP/tools: ready",
                    self.approval_broker.pending_count()
                ),
            )
            .await
    }

    async fn stop_session_turn(&self, session_id: &SessionId, chat_id: &str) -> HermesResult<()> {
        let stopped_result = cancel_session(&self.agent, &self.controls, session_id);
        let denied = self.approval_broker.deny_for_session(session_id.as_str());
        let stopped = stopped_result?;
        self.adapter
            .send_chunked(
                chat_id,
                if stopped || denied {
                    "Active turn stopped."
                } else {
                    "No active turn is running."
                },
            )
            .await
    }

    async fn reset_session(&self, session_id: &SessionId) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        cancel_session(&self.agent, &self.controls, session_id)?;
        let _ = self.approval_broker.deny_for_session(session_id.as_str());
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        let _ = self.store.delete_session(session_id)?;
        self.agent
            .create_session(session_id, TELEGRAM_PLATFORM)
            .await?;
        self.adapter
            .send_chunked(
                &chat.to_string(),
                "Conversation reset. Send a new message to begin.",
            )
            .await
    }

    async fn resolve_approval(
        &self,
        chat_id: &str,
        operator: &str,
        approval_id: &str,
    ) -> HermesResult<()> {
        if approval_id.len() > 128
            || !approval_id.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.' | ':')
            })
        {
            return self
                .adapter
                .send_chunked(chat_id, "Invalid approval ID.")
                .await;
        }
        let choice = if operator == "approve" {
            ApprovalChoice::ApproveOnce
        } else {
            ApprovalChoice::Deny
        };
        let accepted = self.approval_broker.respond_for_session(
            telegram_session_id(
                chat_id
                    .parse::<i64>()
                    .map_err(|_| HermesError::Validation("invalid Telegram chat ID".to_owned()))?,
            )
            .as_str(),
            approval_id,
            choice,
        );
        self.adapter
            .send_chunked(
                chat_id,
                if accepted {
                    "Approval decision recorded."
                } else {
                    "No matching approval prompt is pending."
                },
            )
            .await
    }

    fn chat_lock(&self, chat: i64) -> Arc<AsyncMutex<()>> {
        let mut locks = match self.chat_locks.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        Arc::clone(
            locks
                .entry(chat)
                .or_insert_with(|| Arc::new(AsyncMutex::new(()))),
        )
    }

    async fn run_agent_turn(
        &self,
        session_id: &SessionId,
        chat_id: &str,
        text: &str,
    ) -> HermesResult<()> {
        let chat = session_chat_id(session_id)?;
        let chat_mutex = self.chat_lock(chat);
        let _guard = chat_mutex.lock().await;
        self.agent
            .create_session(session_id, TELEGRAM_PLATFORM)
            .await?;
        let _ = self.adapter.send_chat_action(chat_id, "typing").await;
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let event_task = tokio::spawn(forward_telegram_approvals(
            Arc::clone(&self.adapter),
            Arc::clone(&self.approval_broker),
            session_id.clone(),
            chat_id.to_owned(),
            events_rx,
        ));
        let result = run_controlled_turn_with_broker(
            Arc::clone(&self.agent),
            Arc::clone(&self.controls),
            Some(Arc::clone(&self.approval_broker)),
            session_id.clone(),
            text.to_owned(),
            Some(events_tx),
        )
        .await;
        let _ = event_task.await;
        match result {
            Ok(output) => self.adapter.send_chunked(chat_id, &output.content).await,
            Err(error) => {
                tracing::warn!(%error, "Telegram agent turn failed");
                self.adapter
                    .send_chunked(chat_id, "The Hermes turn failed safely; please retry.")
                    .await
            }
        }
    }
}

const HELP_TEXT: &str = "Hermes operator commands:\n/start, /help — this help\n/status — readiness and session status\n/stop — stop the active turn\n/new — reset this chat's conversation\n/pair <code> — redeem a single-use pairing code\n/approve <id> — approve one pending tool action\n/deny <id> — deny one pending tool action\n\nSend any other text to run a Hermes turn.";

fn command(text: &str) -> Option<(&str, &str)> {
    let trimmed = text.trim();
    let remainder = trimmed.strip_prefix('/')?;
    let (head, argument) = remainder
        .split_once(char::is_whitespace)
        .unwrap_or((remainder, ""));
    let operator = head
        .split_once('@')
        .map_or(head, |(operator, _)| operator)
        .trim();
    if operator.is_empty()
        || !operator
            .chars()
            .all(|character| character.is_ascii_alphabetic() || character == '_')
    {
        return None;
    }
    Some((operator, argument.trim()))
}

fn is_operator_name(operator: &str) -> bool {
    matches!(
        operator,
        "start" | "help" | "status" | "stop" | "new" | "pair" | "approve" | "deny"
    )
}

fn is_out_of_band_update(update: &TelegramUpdate) -> bool {
    update
        .message
        .as_ref()
        .and_then(|message| message.text.as_deref())
        .and_then(command)
        .is_some_and(|(operator, _)| is_operator_name(operator))
}

fn telegram_session_id(chat: i64) -> SessionId {
    SessionId(format!("telegram-{chat}"))
}

fn session_chat_id(session_id: &SessionId) -> HermesResult<i64> {
    session_id
        .as_str()
        .strip_prefix("telegram-")
        .ok_or_else(|| HermesError::Validation("not a Telegram session ID".to_owned()))?
        .parse::<i64>()
        .map_err(|_| HermesError::Validation("invalid Telegram chat ID in session".to_owned()))
}

async fn forward_telegram_approvals(
    adapter: Arc<TelegramAdapter>,
    broker: Arc<GatewayApprovalBroker>,
    session_id: SessionId,
    chat_id: String,
    mut events: mpsc::UnboundedReceiver<AgentEvent>,
) {
    while let Some(event) = events.recv().await {
        if let AgentEvent::ApprovalRequested {
            call_id,
            tool,
            command_preview,
            reason,
            ..
        } = event
        {
            broker.associate_call_id(&call_id, session_id.as_str());
            let message = format!(
                "Approval required for {tool}.\n{reason}\n{command_preview}\n\n/approve {call_id}\n/deny {call_id}"
            );
            let _ = adapter.send_chunked(&chat_id, &message).await;
        }
    }
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow_and_update() {
        return;
    }
    let _ = shutdown.changed().await;
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, Ordering};

    use axum::body::Body;
    use axum::extract::{Path, State};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use axum::{Json, Router};
    use hermes_agent::{AgentConfig, ApprovalHandler};
    use hermes_core::{HermesConfig, HermesHome};
    use serde_json::{Value, json};
    use tempfile::{TempDir, tempdir};

    use super::*;
    use crate::adapters::{TelegramChat, TelegramUser};

    const TEST_TOKEN: &str = "synthetic-telegram-token-738291";

    #[derive(Clone, Default)]
    struct MockApi {
        calls: Arc<Mutex<Vec<(String, Value)>>>,
        updates: Arc<Mutex<VecDeque<Value>>>,
        oversized: Arc<AtomicBool>,
    }

    impl MockApi {
        fn push_update(&self, update: &TelegramUpdate) {
            self.updates.lock().unwrap().push_back(json!([update]));
        }

        fn sent_texts(&self) -> Vec<String> {
            self.calls
                .lock()
                .unwrap()
                .iter()
                .filter(|(method, _)| method == "sendMessage")
                .filter_map(|(_, payload)| {
                    payload
                        .get("text")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .collect()
        }
    }

    async fn bot_request(
        State(api): State<MockApi>,
        Path((_token, method)): Path<(String, String)>,
        Json(payload): Json<Value>,
    ) -> Response {
        api.calls.lock().unwrap().push((method.clone(), payload));
        if method == "getUpdates" && api.oversized.swap(false, Ordering::SeqCst) {
            return Response::new(Body::from(format!(
                "{{\"result\": \"{}\"}}",
                "a".repeat(crate::adapters::TELEGRAM_MAX_RESPONSE_BYTES + 1)
            )));
        }
        let result = if method == "getUpdates" {
            api.updates
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| json!([]))
        } else {
            json!({})
        };
        Json(json!({"ok": true, "result": result})).into_response()
    }

    async fn spawn_api() -> (MockApi, String, tokio::task::JoinHandle<()>) {
        let api = MockApi::default();
        let app = Router::new()
            .route("/bot{token}/{method}", post(bot_request))
            .with_state(api.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (api, format!("http://{address}"), task)
    }

    struct Fixture {
        poller: Arc<TelegramPoller>,
        adapter: Arc<TelegramAdapter>,
        api: MockApi,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        broker: Arc<GatewayApprovalBroker>,
        server: tokio::task::JoinHandle<()>,
        _directory: TempDir,
    }

    impl Fixture {
        async fn new(users: &str, chats: &str) -> Self {
            let directory = tempdir().unwrap();
            let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
            home.ensure_layout().unwrap();
            let workspace = directory.path().join("workspace");
            std::fs::create_dir_all(&workspace).unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            let agent = Arc::new(
                AIAgent::new_scripted(
                    AgentConfig {
                        config: HermesConfig::default(),
                        context_window: 128_000,
                        workspace_root: workspace,
                        home,
                    },
                    Arc::clone(&store),
                    (0..16).map(|_| "mock agent reply".to_owned()).collect(),
                )
                .unwrap(),
            );
            Self::finish(
                users,
                chats,
                agent,
                store,
                Arc::new(GatewayApprovalBroker::new()),
                directory,
            )
            .await
        }

        async fn with_agent(users: &str, chats: &str, agent: Arc<dyn GatewayAgent>) -> Self {
            Self::with_agent_and_broker(users, chats, agent, Arc::new(GatewayApprovalBroker::new()))
                .await
        }

        async fn with_agent_and_broker(
            users: &str,
            chats: &str,
            agent: Arc<dyn GatewayAgent>,
            broker: Arc<GatewayApprovalBroker>,
        ) -> Self {
            let directory = tempdir().unwrap();
            let store = Arc::new(StateStore::open_in_memory().unwrap());
            Self::finish(users, chats, agent, store, broker, directory).await
        }

        async fn finish(
            users: &str,
            chats: &str,
            agent: Arc<dyn GatewayAgent>,
            store: Arc<StateStore>,
            broker: Arc<GatewayApprovalBroker>,
            directory: TempDir,
        ) -> Self {
            let (api, base, server) = spawn_api().await;
            let adapter = Arc::new(
                TelegramAdapter::with_loopback_api_base(TEST_TOKEN, base, "unused-adapter-gate")
                    .unwrap(),
            );
            let pairing = Arc::new(Mutex::new(PairingGate::new(b"poller-pairing-key").unwrap()));
            let mut config = TelegramPollerConfig::from_lists(users, chats).unwrap();
            config.poll_timeout_secs = 0;
            config.max_backoff = Duration::from_millis(10);
            let poller = Arc::new(TelegramPoller::new_for_test(
                Arc::clone(&adapter),
                agent,
                Arc::clone(&store),
                Arc::clone(&pairing),
                Arc::clone(&broker),
                config,
            ));
            Self {
                poller,
                adapter,
                api,
                store,
                pairing,
                broker,
                server,
                _directory: directory,
            }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn update(update_id: i64, user_id: i64, chat_id: i64, text: &str) -> TelegramUpdate {
        TelegramUpdate {
            update_id,
            message: Some(TelegramIncomingMessage {
                message_id: update_id,
                from: Some(TelegramUser {
                    id: user_id,
                    is_bot: false,
                }),
                chat: TelegramChat { id: chat_id },
                text: Some(text.to_owned()),
            }),
        }
    }

    struct FifoAgent {
        prompts: Arc<Mutex<Vec<String>>>,
        release_first: watch::Sender<bool>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for FifoAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<mpsc::UnboundedSender<AgentEvent>>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            self.prompts.lock().unwrap().push(prompt.to_owned());
            if prompt == "first" {
                let mut released = self.release_first.subscribe();
                tokio::select! {
                    changed = released.changed() => {
                        if changed.is_err() {
                            return Err(HermesError::Cancelled("test release dropped".to_owned()));
                        }
                    }
                    _ = cancel.changed() => {
                        return Err(HermesError::Cancelled("test turn cancelled".to_owned()));
                    }
                }
            }
            Ok(crate::server::TurnOutput {
                content: prompt.to_owned(),
                usage: hermes_core::TokenUsage::default(),
            })
        }
    }

    struct ParkingApprovalAgent {
        broker: Arc<GatewayApprovalBroker>,
        denied: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl GatewayAgent for ParkingApprovalAgent {
        async fn execute_turn(
            &self,
            session_id: &SessionId,
            _prompt: &str,
            _events: Option<mpsc::UnboundedSender<AgentEvent>>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<crate::server::TurnOutput> {
            let approval = self
                .broker
                .request_approval(hermes_agent::ApprovalRequest::new(
                    session_id.clone(),
                    "terminal".to_owned(),
                    json!({"command": "sudo id"}),
                    "test approval".to_owned(),
                    hermes_security::RiskLevel::High,
                ));
            tokio::pin!(approval);
            tokio::select! {
                biased;
                choice = &mut approval => {
                    let choice = choice?;
                    self.denied.store(choice == ApprovalChoice::Deny, Ordering::SeqCst);
                    Ok(crate::server::TurnOutput {
                        content: "approval completed".to_owned(),
                        usage: hermes_core::TokenUsage::default(),
                    })
                }
                _ = cancel.changed() => {
                    Err(HermesError::Cancelled("parked turn cancelled".to_owned()))
                }
            }
        }
    }

    async fn wait_for_texts(api: &MockApi, count: usize) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while api.sent_texts().len() < count {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn allowlist_and_chat_policy_are_fail_closed() {
        let fixture = Fixture::new("42", "-100").await;
        fixture
            .poller
            .process_update(&update(1, 42, -100, "hello"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts(), vec!["mock agent reply"]);

        fixture
            .poller
            .process_update(&update(2, 99, -100, "/status"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, -200, "/status"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 1);
        assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn pair_redemption_admits_sender_without_an_allowlist() {
        let fixture = Fixture::new("", "-100").await;
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        fixture
            .poller
            .process_update(&update(1, 51, -100, &format!("/pair {code}")))
            .await
            .unwrap();
        assert!(
            fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized(TELEGRAM_PLATFORM, "51")
        );
        fixture
            .poller
            .process_update(&update(2, 51, -100, "hello"))
            .await
            .unwrap();
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "mock agent reply")
        );

        fixture
            .poller
            .process_update(&update(3, 52, -100, "/help"))
            .await
            .unwrap();
        assert_eq!(fixture.api.sent_texts().len(), 2);
    }

    #[tokio::test]
    async fn status_new_and_approval_commands_use_real_gateway_state() {
        let fixture = Fixture::new("42", "").await;
        fixture
            .poller
            .process_update(&update(1, 42, 7, "/status"))
            .await
            .unwrap();
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text.contains("SQLite: ready"))
        );

        fixture
            .poller
            .process_update(&update(2, 42, 7, "hello"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(3, 42, 7, "/new"))
            .await
            .unwrap();
        let messages = fixture
            .store
            .load_messages(&SessionId("telegram-7".to_owned()))
            .unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, hermes_core::Role::System);

        let approved = fixture.broker.register("telegram-7");
        fixture
            .poller
            .process_update(&update(4, 42, 7, "/approve telegram-7"))
            .await
            .unwrap();
        assert_eq!(approved.await.unwrap(), ApprovalChoice::ApproveOnce);
        fixture
            .broker
            .associate_call_id("approval-deny", "telegram-7");
        let denied = fixture.broker.register("telegram-7");
        fixture
            .poller
            .process_update(&update(5, 42, 7, "/deny approval-deny"))
            .await
            .unwrap();
        assert_eq!(denied.await.unwrap(), ApprovalChoice::Deny);
    }

    #[tokio::test]
    async fn approvals_are_scoped_to_their_telegram_chat_and_aliases() {
        let fixture = Fixture::new("42", "").await;
        let chat_b = fixture.broker.register("telegram-8");
        fixture
            .broker
            .associate_call_id("chat-b-call", "telegram-8");
        let websocket = fixture.broker.register("ws-session-9");

        for (update_id, approval_id) in [
            (10, "current"),
            (11, "telegram-8"),
            (12, "chat-b-call"),
            (13, "ws-session-9"),
        ] {
            fixture
                .poller
                .process_update(&update(
                    update_id,
                    42,
                    7,
                    &format!("/approve {approval_id}"),
                ))
                .await
                .unwrap();
            assert_eq!(fixture.broker.pending_count(), 2, "{approval_id}");
        }
        assert_eq!(
            fixture.api.sent_texts(),
            vec!["No matching approval prompt is pending."; 4]
        );

        fixture
            .poller
            .process_update(&update(14, 42, 8, "/approve chat-b-call"))
            .await
            .unwrap();
        assert_eq!(chat_b.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert_eq!(fixture.broker.pending_count(), 1);

        let own_session = fixture.broker.register("telegram-8");
        fixture
            .poller
            .process_update(&update(15, 42, 8, "/approve telegram-8"))
            .await
            .unwrap();
        assert_eq!(own_session.await.unwrap(), ApprovalChoice::ApproveOnce);
        assert!(!fixture.broker.respond_for_session(
            "telegram-7",
            "ws-session-9",
            ApprovalChoice::Deny
        ));
        assert!(fixture.broker.deny_for_session("ws-session-9"));
        assert_eq!(websocket.await.unwrap(), ApprovalChoice::Deny);
        assert_eq!(fixture.broker.pending_count(), 0);
    }

    #[tokio::test]
    async fn new_denies_and_cancels_a_parked_turn_before_resetting() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let denied = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(ParkingApprovalAgent {
            broker: Arc::clone(&broker),
            denied: Arc::clone(&denied),
        });
        let fixture = Fixture::with_agent_and_broker("42", "", agent, broker).await;
        let poller = Arc::clone(&fixture.poller);
        let turn = tokio::spawn(async move {
            poller
                .process_update(&update(20, 42, 7, "needs approval"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while fixture.broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        fixture.broker.associate_call_id("reset-call", "telegram-7");

        tokio::time::timeout(
            Duration::from_secs(1),
            fixture.poller.process_update(&update(21, 42, 7, "/new")),
        )
        .await
        .unwrap()
        .unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(denied.load(Ordering::SeqCst));
        assert_eq!(fixture.broker.pending_count(), 0);
        assert!(!fixture.broker.respond_for_session(
            "telegram-7",
            "reset-call",
            ApprovalChoice::ApproveOnce
        ));
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text.starts_with("Conversation reset."))
        );
    }

    #[tokio::test]
    async fn same_batch_turns_are_fifo_while_approval_runs_out_of_band() {
        let (release_first, _release_receiver) = watch::channel(false);
        let agent = Arc::new(FifoAgent {
            prompts: Arc::new(Mutex::new(Vec::new())),
            release_first,
        });
        let prompts = Arc::clone(&agent.prompts);
        let release_first = agent.release_first.clone();
        let fixture = Fixture::with_agent("42", "", agent).await;
        let approved = fixture.broker.register("telegram-7");
        fixture.broker.associate_call_id("live-call", "telegram-7");
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(30, 42, 7, "first"),
            update(31, 42, 7, "second"),
            update(32, 42, 7, "/approve live-call")
        ]));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(1), async {
            while prompts.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert_eq!(*prompts.lock().unwrap(), vec!["first"]);
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(1), approved)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(*prompts.lock().unwrap(), vec!["first"]);
        release_first.send(true).unwrap();
        wait_for_texts(&fixture.api, 3).await;
        let turn_replies: Vec<String> = fixture
            .api
            .sent_texts()
            .into_iter()
            .filter(|text| matches!(text.as_str(), "first" | "second"))
            .collect();
        assert_eq!(turn_replies, vec!["first", "second"]);
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn stop_runs_out_of_band_to_cancel_active_turn_in_poller_loop() {
        let (release_first, _release_receiver) = watch::channel(false);
        let agent = Arc::new(FifoAgent {
            prompts: Arc::new(Mutex::new(Vec::new())),
            release_first,
        });
        let prompts = Arc::clone(&agent.prompts);
        let fixture = Fixture::with_agent("42", "", agent).await;
        fixture.api.push_update(&update(40, 42, 7, "first"));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let poller = Arc::clone(&fixture.poller);
        let run = tokio::spawn(async move { poller.run(shutdown_rx).await });

        tokio::time::timeout(Duration::from_secs(1), async {
            while prompts.lock().unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        // Queue a follow-up turn and /stop together while "first" is still blocked.
        // /stop must bypass the per-chat queue and interrupt "first" out-of-band.
        fixture.api.updates.lock().unwrap().push_back(json!([
            update(41, 42, 7, "second"),
            update(42, 42, 7, "/stop")
        ]));

        wait_for_texts(&fixture.api, 3).await;
        let texts = fixture.api.sent_texts();
        assert!(texts.iter().any(|text| text == "Active turn stopped."));
        assert!(texts.iter().any(|text| text == "second"));
        assert!(!texts.iter().any(|text| text == "first"));
        assert_eq!(*prompts.lock().unwrap(), vec!["first", "second"]);

        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn stop_denies_parked_turn_preserves_session_and_enforces_authorization() {
        let broker = Arc::new(GatewayApprovalBroker::new());
        let denied = Arc::new(AtomicBool::new(false));
        let agent = Arc::new(ParkingApprovalAgent {
            broker: Arc::clone(&broker),
            denied: Arc::clone(&denied),
        });
        let fixture = Fixture::with_agent_and_broker("42", "7", agent, broker).await;
        let session_id = SessionId("telegram-7".to_owned());
        let now = chrono::Utc::now();
        let session = hermes_core::SessionMetadata {
            id: session_id.clone(),
            title: "Telegram chat".to_owned(),
            platform: TELEGRAM_PLATFORM.to_owned(),
            provider: "mock".to_owned(),
            model: "mock-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: hermes_core::TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        fixture.store.create_session(&session).unwrap();
        fixture
            .store
            .append_message(&session_id, &hermes_core::Message::user("keep transcript"))
            .unwrap();

        let poller = Arc::clone(&fixture.poller);
        let turn = tokio::spawn(async move {
            poller
                .process_update(&update(50, 42, 7, "needs approval"))
                .await
        });
        tokio::time::timeout(Duration::from_secs(1), async {
            while fixture.broker.pending_count() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        // Unauthorized sender and disallowed chat cannot stop the active turn.
        fixture
            .poller
            .process_update(&update(51, 99, 7, "/stop"))
            .await
            .unwrap();
        fixture
            .poller
            .process_update(&update(52, 42, 8, "/stop"))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(fixture.api.sent_texts().len(), 0);

        // Unexpected arguments fail closed as an invalid operator command.
        fixture
            .poller
            .process_update(&update(53, 42, 7, "/stop extra"))
            .await
            .unwrap();
        assert_eq!(fixture.broker.pending_count(), 1);
        assert_eq!(
            fixture.api.sent_texts(),
            vec!["Invalid operator command. Use /help for usage."]
        );

        // Authorized /stop cancels the parked turn and preserves the session.
        tokio::time::timeout(
            Duration::from_secs(1),
            fixture.poller.process_update(&update(54, 42, 7, "/stop")),
        )
        .await
        .unwrap()
        .unwrap();
        tokio::time::timeout(Duration::from_secs(1), turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(denied.load(Ordering::SeqCst));
        assert_eq!(fixture.broker.pending_count(), 0);
        assert!(
            fixture
                .api
                .sent_texts()
                .iter()
                .any(|text| text == "Active turn stopped.")
        );
        let messages = fixture.store.load_messages(&session_id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "keep transcript");

        // Stopping an idle chat reports that no active turn is running.
        fixture
            .poller
            .process_update(&update(55, 42, 7, "/stop"))
            .await
            .unwrap();
        assert_eq!(
            fixture.api.sent_texts().last().map(String::as_str),
            Some("No active turn is running.")
        );
    }

    #[tokio::test]
    async fn get_updates_parses_real_api_envelopes_and_enforces_body_cap() {
        let fixture = Fixture::new("42", "").await;
        fixture.api.push_update(&update(90, 42, 7, "/help"));
        let updates = fixture.adapter.get_updates(Some(89), 0).await.unwrap();
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].update_id, 90);
        assert_eq!(updates[0].message.as_ref().unwrap().chat.id, 7);

        fixture.api.oversized.store(true, Ordering::SeqCst);
        let error = fixture.adapter.get_updates(None, 0).await.unwrap_err();
        assert!(error.to_string().contains("exceeds"));
        assert!(!error.to_string().contains(TEST_TOKEN));
    }

    #[tokio::test]
    async fn delivery_preserves_utf8_and_errors_never_expose_the_token() {
        let fixture = Fixture::new("42", "").await;
        let text = "🦀".repeat(5_000);
        fixture.adapter.send_chunked("7", &text).await.unwrap();
        let chunks = fixture.api.sent_texts();
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 4_096));
        assert_eq!(chunks.concat(), text);
        assert!(!format!("{:?}", fixture.adapter).contains(TEST_TOKEN));

        fixture.server.abort();
        let error = fixture.adapter.get_updates(None, 0).await.unwrap_err();
        assert!(!error.to_string().contains(TEST_TOKEN), "{error}");
    }

    #[tokio::test]
    async fn polling_offsets_are_monotonic_and_shutdown_is_graceful() {
        let fixture = Fixture::new("42", "").await;
        fixture.api.push_update(&update(7, 42, 7, "/help"));
        fixture.api.push_update(&update(8, 99, 7, "denied"));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let worker = Arc::clone(&fixture.poller);
        let task = tokio::spawn(async move { worker.run(shutdown_rx).await });
        wait_for_texts(&fixture.api, 1).await;
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let next_poll_started =
                    fixture
                        .api
                        .calls
                        .lock()
                        .unwrap()
                        .iter()
                        .any(|(method, payload)| {
                            method == "getUpdates"
                                && payload.get("offset").and_then(Value::as_i64) == Some(9)
                        });
                if next_poll_started {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        shutdown_tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let offsets: Vec<Option<i64>> = fixture
            .api
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(method, _)| method == "getUpdates")
            .map(|(_, payload)| payload.get("offset").and_then(Value::as_i64))
            .collect();
        assert!(offsets.len() >= 2);
        assert_eq!(offsets[0], None);
        assert_eq!(*offsets.last().unwrap(), Some(9));
        assert!(offsets.windows(2).all(|pair| {
            pair[0].is_none_or(|previous| pair[1].is_some_and(|next| next >= previous))
        }));
        assert!(!fixture.api.sent_texts().iter().any(|text| text == "denied"));
    }

    #[test]
    fn allowlist_parsing_rejects_non_numeric_and_nonpositive_user_ids() {
        assert!(TelegramPollerConfig::from_lists("not-a-user", "").is_err());
        assert!(TelegramPollerConfig::from_lists("0", "").is_err());
        assert!(TelegramPollerConfig::from_lists("42", ", ,").is_err());
        let config = TelegramPollerConfig::from_lists(" 42, 42 ", " -100, 7 ").unwrap();
        assert_eq!(config.allowed_users.len(), 1);
        assert!(config.allowed_chats.contains("-100"));
        assert!(config.allowed_chats.contains("7"));
    }

    #[tokio::test]
    async fn telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed() {
        const CHILD: &str = "HERMES_TEST_TELEGRAM_CHATS_FILE_CHILD";
        if let Some(mode) = std::env::var_os(CHILD) {
            let home = std::env::var_os("HERMES_TEST_HOME").unwrap();
            let scope =
                hermes_core::SecretScope::load(&std::path::PathBuf::from(home).join(".env"), true);
            if mode != "valid" {
                assert!(scope.is_err(), "{mode:?} chat file unexpectedly loaded");
                return;
            }
            let allowed_chats = scope
                .unwrap()
                .get("TELEGRAM_ALLOWED_CHATS")
                .unwrap()
                .as_str()
                .to_owned();
            assert_eq!(allowed_chats, "7,-100");
            let fixture = Fixture::new("42", &allowed_chats).await;
            fixture
                .poller
                .process_update(&update(1, 42, 8, "hello"))
                .await
                .unwrap();
            assert_eq!(fixture.api.sent_texts().len(), 0);
            assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 0);

            fixture
                .poller
                .process_update(&update(2, 42, 7, "hello"))
                .await
                .unwrap();
            assert_eq!(fixture.api.sent_texts().len(), 1);
            assert_eq!(fixture.store.list_sessions(10, 0).unwrap().len(), 1);
            return;
        }

        let directory = tempdir().unwrap();
        let valid = directory.path().join("valid-chats");
        let empty = directory.path().join("empty-chats");
        let comma = directory.path().join("comma-chats");
        let comma_spaces = directory.path().join("comma-spaces-chats");
        let missing = directory.path().join("missing-chats");
        std::fs::write(&valid, "7,-100\n").unwrap();
        std::fs::write(&empty, "  \r\n").unwrap();
        std::fs::write(&comma, ",").unwrap();
        std::fs::write(&comma_spaces, ", ,").unwrap();
        for (mode, path) in [
            ("valid", &valid),
            ("empty", &empty),
            ("comma", &comma),
            ("comma-spaces", &comma_spaces),
            ("missing", &missing),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("telegram_poller::tests::telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed")
                .arg("--exact")
                .arg("--nocapture")
                .env_clear()
                .env(CHILD, mode)
                .env("HERMES_TEST_HOME", directory.path())
                .env("TELEGRAM_ALLOWED_CHATS_FILE", path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode} child failed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        for (mode, value) in [
            ("env-empty", ""),
            ("env-blank", "   "),
            ("env-comma", ","),
            ("env-comma-spaces", ", ,"),
        ] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("telegram_poller::tests::telegram_allowed_chats_file_loads_and_restricts_inbound_fail_closed")
                .arg("--exact")
                .arg("--nocapture")
                .env_clear()
                .env(CHILD, mode)
                .env("HERMES_TEST_HOME", directory.path())
                .env("TELEGRAM_ALLOWED_CHATS", value)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{mode} child failed\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
