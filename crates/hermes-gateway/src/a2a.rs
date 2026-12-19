#![forbid(unsafe_code)]

//! Bounded and authenticated Agent-to-Agent (A2A) protocol adapter.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use axum::Router;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_LENGTH, WWW_AUTHENTICATE};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use hermes_core::{A2AConfig, HermesError, HermesResult};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::OffsetDateTime;
use zeroize::Zeroizing;

/// Maximum JSON request body accepted by `POST /a2a`.
pub const MAX_A2A_REQUEST_BYTES: usize = 64 * 1024;
/// Maximum UTF-8 byte length of an A2A task prompt.
pub const MAX_A2A_PROMPT_BYTES: usize = 32 * 1024;
/// Maximum UTF-8 byte length of a backend response retained in the task store.
pub const MAX_A2A_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum byte length of an A2A task identifier.
pub const MAX_A2A_TASK_ID_BYTES: usize = 128;
/// Maximum number of tasks retained by one adapter instance.
pub const MAX_A2A_TASKS: usize = 512;
/// Default deadline for one backend task execution.
pub const DEFAULT_A2A_TASK_TIMEOUT: Duration = Duration::from_secs(30);

const MAX_A2A_ERROR_BYTES: usize = 1024;
const MAX_JSON_RPC_ID_BYTES: usize = 256;
const JSON_RPC_PARSE_ERROR: i64 = -32700;
const JSON_RPC_INVALID_REQUEST: i64 = -32600;
const JSON_RPC_METHOD_NOT_FOUND: i64 = -32601;
const JSON_RPC_INVALID_PARAMS: i64 = -32602;
const JSON_RPC_INTERNAL_ERROR: i64 = -32603;
const A2A_TASK_NOT_FOUND: i64 = -32001;
const A2A_TASK_ACTIVE: i64 = -32003;
const A2A_TASK_STORE_FULL: i64 = -32004;

/// A skill advertised by an A2A agent card.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct A2ASkill {
    /// Stable skill identifier.
    pub id: String,
    /// Human-readable skill name.
    pub name: String,
    /// Human-readable description of the skill.
    pub description: String,
}

/// Authentication schemes advertised by an A2A agent card.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct A2AAuthScheme {
    /// Authentication scheme names understood by the agent.
    pub schemes: Vec<String>,
}

impl A2AAuthScheme {
    /// Advertise bearer-token authentication without disclosing a credential.
    pub fn bearer() -> Self {
        Self {
            schemes: vec!["Bearer".to_owned()],
        }
    }
}

/// Public metadata used by A2A peers to discover an agent.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct A2AAgentCard {
    /// Human-readable agent name.
    pub name: String,
    /// Human-readable agent description.
    pub description: String,
    /// Absolute URL of the A2A endpoint.
    pub url: String,
    /// Agent implementation version.
    pub version: String,
    /// Skills exposed by the agent.
    pub skills: Vec<A2ASkill>,
    /// Authentication required by the A2A endpoint.
    pub authentication: A2AAuthScheme,
}

/// Lifecycle state of an A2A task.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum A2ATaskState {
    /// The task has been accepted but execution has not started.
    Submitted,
    /// The backend is executing the task.
    Working,
    /// The task completed successfully.
    Completed,
    /// The task failed or exceeded its deadline.
    Failed,
    /// The task was canceled.
    Canceled,
}

impl A2ATaskState {
    /// Whether no further backend result may change this state.
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Canceled)
    }
}

/// An A2A task and its redacted execution result.
#[derive(Clone, Deserialize, Eq, PartialEq, Serialize)]
pub struct A2ATask {
    /// Caller-supplied task identifier.
    pub id: String,
    /// Current lifecycle state.
    pub state: A2ATaskState,
    /// Validated task prompt.
    pub prompt: String,
    /// Redacted backend output when execution completed.
    pub output: Option<String>,
    /// Redacted error when execution failed.
    pub error: Option<String>,
    /// Task creation time as Unix seconds.
    pub created_at_unix_secs: i64,
}

impl fmt::Debug for A2ATask {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("A2ATask")
            .field("id", &self.id)
            .field("state", &self.state)
            .field("prompt", &"[REDACTED]")
            .field("output", &self.output.as_ref().map(|_| "[REDACTED]"))
            .field("error", &self.error.as_ref().map(|_| "[REDACTED]"))
            .field("created_at_unix_secs", &self.created_at_unix_secs)
            .finish()
    }
}

/// Fail-closed bearer authentication for the A2A endpoint.
#[derive(Clone)]
pub struct A2AAuthConfig {
    bearer_token: Zeroizing<String>,
}

impl A2AAuthConfig {
    /// Construct an authentication configuration, rejecting weak or invalid credentials.
    pub fn new(token: impl Into<String>) -> HermesResult<Self> {
        let token = Zeroizing::new(token.into());
        if token.len() < 16 {
            return Err(HermesError::Security(
                "A2A bearer token must contain at least 16 bytes".to_owned(),
            ));
        }
        if !token.bytes().all(|byte| byte.is_ascii_graphic())
            || HeaderValue::from_str(token.as_str()).is_err()
        {
            return Err(HermesError::Security(
                "A2A bearer token must contain only visible ASCII without whitespace".to_owned(),
            ));
        }
        Ok(Self {
            bearer_token: token,
        })
    }
}

impl fmt::Debug for A2AAuthConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("A2AAuthConfig")
            .field("bearer_token", &"[REDACTED]")
            .finish()
    }
}

/// Validated A2A metadata and authentication ready for a gateway listener.
#[derive(Clone, Debug)]
pub struct A2ARuntimeConfig {
    /// Public agent card served at `/.well-known/agent.json`.
    pub card: A2AAgentCard,
    /// Independent bearer authentication for `POST /a2a`.
    pub auth: A2AAuthConfig,
}

/// Resolve opt-in A2A settings into validated startup metadata.
///
/// Returns `None` when A2A is disabled. Once enabled, a strong
/// `HERMES_A2A_BEARER_TOKEN` and an absolute, credential-free HTTP(S)
/// `public_url` are mandatory so startup fails closed instead of exposing an
/// unauthenticated or unusable endpoint.
pub fn resolve_a2a_runtime_config(
    config: &A2AConfig,
    bearer_token: Option<&str>,
) -> HermesResult<Option<A2ARuntimeConfig>> {
    if !config.enabled {
        return Ok(None);
    }
    let bearer_token = bearer_token
        .filter(|token| !token.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Security(
                "A2A is enabled but HERMES_A2A_BEARER_TOKEN is not configured".to_owned(),
            )
        })?;
    let public_url = config
        .public_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .ok_or_else(|| {
            HermesError::Config("gateway.a2a.public_url is required when A2A is enabled".to_owned())
        })?;
    let public_url = validate_a2a_public_url(public_url)?;
    let agent_name = config.agent_name.trim();
    if agent_name.is_empty() {
        return Err(HermesError::Config(
            "gateway.a2a.agent_name must not be empty".to_owned(),
        ));
    }
    let agent_description = config.agent_description.trim();
    if agent_description.is_empty() {
        return Err(HermesError::Config(
            "gateway.a2a.agent_description must not be empty".to_owned(),
        ));
    }
    let auth = A2AAuthConfig::new(bearer_token)?;
    Ok(Some(A2ARuntimeConfig {
        card: A2AAgentCard {
            name: agent_name.to_owned(),
            description: agent_description.to_owned(),
            url: public_url,
            version: crate::CRATE_VERSION.to_owned(),
            skills: vec![A2ASkill {
                id: "chat".to_owned(),
                name: "Chat".to_owned(),
                description: "Execute conversational agent prompts".to_owned(),
            }],
            authentication: A2AAuthScheme::bearer(),
        },
        auth,
    }))
}

fn validate_a2a_public_url(raw: &str) -> HermesResult<String> {
    let parsed = reqwest::Url::parse(raw).map_err(|error| {
        HermesError::Config(format!("gateway.a2a.public_url is invalid: {error}"))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(HermesError::Config(
            "gateway.a2a.public_url must be an absolute http(s) URL".to_owned(),
        ));
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(HermesError::Config(
            "gateway.a2a.public_url must not contain credentials".to_owned(),
        ));
    }
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(HermesError::Config(
            "gateway.a2a.public_url must not contain a query or fragment".to_owned(),
        ));
    }
    Ok(parsed.to_string())
}

/// Backend capable of executing validated A2A prompts.
#[async_trait::async_trait]
pub trait A2AExecutionBackend: Send + Sync {
    /// Execute a validated A2A task prompt and return its bounded UTF-8 response.
    async fn execute_task(&self, task_id: &str, prompt: &str) -> HermesResult<String>;
}

#[derive(Clone, Copy, Debug)]
struct A2ARpcError {
    code: i64,
    message: &'static str,
}

const INVALID_PARAMS: A2ARpcError = A2ARpcError {
    code: JSON_RPC_INVALID_PARAMS,
    message: "Invalid params",
};
const TASK_NOT_FOUND: A2ARpcError = A2ARpcError {
    code: A2A_TASK_NOT_FOUND,
    message: "Task not found",
};

struct A2ATaskEntry {
    task: A2ATask,
    sequence: u64,
    in_flight: bool,
    cancel_tx: Option<tokio::sync::watch::Sender<bool>>,
}

#[derive(Default)]
struct A2ATaskStore {
    entries: HashMap<String, A2ATaskEntry>,
    next_sequence: u64,
    in_flight: usize,
}

impl fmt::Debug for A2ATaskStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("A2ATaskStore")
            .field("task_count", &self.entries.len())
            .field("in_flight", &self.in_flight)
            .finish_non_exhaustive()
    }
}

struct A2AState {
    card: A2AAgentCard,
    auth: A2AAuthConfig,
    backend: Arc<dyn A2AExecutionBackend>,
    tasks: Mutex<A2ATaskStore>,
    max_tasks: usize,
    task_timeout: Duration,
}

impl fmt::Debug for A2AState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let store = self.lock_tasks();
        formatter
            .debug_struct("A2AState")
            .field("card", &self.card)
            .field("auth", &self.auth)
            .field("backend", &"<dyn A2AExecutionBackend>")
            .field("task_count", &store.entries.len())
            .field("in_flight", &store.in_flight)
            .field("max_tasks", &self.max_tasks)
            .field("task_timeout", &self.task_timeout)
            .finish_non_exhaustive()
    }
}

impl A2AState {
    fn lock_tasks(&self) -> MutexGuard<'_, A2ATaskStore> {
        self.tasks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn admit_task(
        &self,
        task: A2ATask,
    ) -> Result<(u64, tokio::sync::watch::Receiver<bool>), A2ARpcError> {
        let mut store = self.lock_tasks();
        if store
            .entries
            .get(&task.id)
            .is_some_and(|entry| entry.in_flight || !entry.task.state.is_terminal())
        {
            return Err(A2ARpcError {
                code: A2A_TASK_ACTIVE,
                message: "Task id is already active",
            });
        }
        if store.in_flight >= self.max_tasks {
            return Err(A2ARpcError {
                code: A2A_TASK_STORE_FULL,
                message: "Task store has too many in-flight tasks",
            });
        }
        store.entries.remove(&task.id);

        if store.entries.len() >= self.max_tasks {
            let oldest_terminal = store
                .entries
                .iter()
                .filter(|(_, entry)| !entry.in_flight && entry.task.state.is_terminal())
                .min_by_key(|(_, entry)| entry.sequence)
                .map(|(id, _)| id.clone());
            let Some(oldest_terminal) = oldest_terminal else {
                return Err(A2ARpcError {
                    code: A2A_TASK_STORE_FULL,
                    message: "Task store is full of active tasks",
                });
            };
            store.entries.remove(&oldest_terminal);
        }

        let sequence = store.next_sequence;
        store.next_sequence = store.next_sequence.wrapping_add(1);
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        store.in_flight = store.in_flight.saturating_add(1);
        store.entries.insert(
            task.id.clone(),
            A2ATaskEntry {
                task,
                sequence,
                in_flight: true,
                cancel_tx: Some(cancel_tx),
            },
        );
        Ok((sequence, cancel_rx))
    }

    fn get_task(&self, id: &str) -> Result<A2ATask, A2ARpcError> {
        self.lock_tasks()
            .entries
            .get(id)
            .map(|entry| entry.task.clone())
            .ok_or(TASK_NOT_FOUND)
    }

    fn cancel_task(&self, id: &str) -> Result<A2ATask, A2ARpcError> {
        let mut store = self.lock_tasks();
        let Some(entry) = store.entries.get_mut(id) else {
            return Err(TASK_NOT_FOUND);
        };
        if !entry.task.state.is_terminal() {
            entry.task.state = A2ATaskState::Canceled;
            entry.task.output = None;
            entry.task.error = None;
            if let Some(cancel_tx) = &entry.cancel_tx {
                let _ = cancel_tx.send(true);
            }
        }
        Ok(entry.task.clone())
    }

    fn finish_task(
        &self,
        id: &str,
        sequence: u64,
        completed: A2ATask,
        cancel_rx: &tokio::sync::watch::Receiver<bool>,
    ) -> FinishTaskResult {
        let mut store = self.lock_tasks();
        let Some(entry) = store.entries.get_mut(id) else {
            return FinishTaskResult::Stale;
        };
        if entry.sequence != sequence {
            return FinishTaskResult::Stale;
        }
        if *cancel_rx.borrow() || entry.task.state == A2ATaskState::Canceled {
            entry.task.state = A2ATaskState::Canceled;
            entry.task.output = None;
            entry.task.error = None;
        } else if entry.task.state == A2ATaskState::Working {
            entry.task = completed;
        }
        entry.in_flight = false;
        entry.cancel_tx = None;
        let task = entry.task.clone();
        store.in_flight = store.in_flight.saturating_sub(1);
        FinishTaskResult::Finished(task)
    }
}

enum FinishTaskResult {
    Finished(A2ATask),
    Stale,
}

struct InFlightTaskGuard {
    state: Arc<A2AState>,
    task_id: String,
    sequence: u64,
    armed: bool,
}

impl InFlightTaskGuard {
    fn new(state: Arc<A2AState>, task_id: String, sequence: u64) -> Self {
        Self {
            state,
            task_id,
            sequence,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for InFlightTaskGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut store = self.state.lock_tasks();
        store.in_flight = store.in_flight.saturating_sub(1);
        let Some(entry) = store.entries.get_mut(&self.task_id) else {
            return;
        };
        if entry.sequence != self.sequence {
            return;
        }
        entry.in_flight = false;
        entry.cancel_tx = None;
        if entry.task.state == A2ATaskState::Working {
            entry.task.state = A2ATaskState::Canceled;
            entry.task.output = None;
            entry.task.error = None;
        }
    }
}

/// Build public agent-card discovery and authenticated A2A JSON-RPC routes.
pub fn build_a2a_router(
    card: A2AAgentCard,
    auth: A2AAuthConfig,
    backend: Arc<dyn A2AExecutionBackend>,
) -> Router {
    build_a2a_router_with_limits(card, auth, backend, MAX_A2A_TASKS, DEFAULT_A2A_TASK_TIMEOUT)
}

fn build_a2a_router_with_limits(
    card: A2AAgentCard,
    auth: A2AAuthConfig,
    backend: Arc<dyn A2AExecutionBackend>,
    max_tasks: usize,
    task_timeout: Duration,
) -> Router {
    let state = Arc::new(A2AState {
        card,
        auth,
        backend,
        tasks: Mutex::new(A2ATaskStore::default()),
        max_tasks,
        task_timeout,
    });
    let rpc_routes = Router::new()
        .route("/a2a", post(handle_a2a_rpc))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            a2a_request_guard,
        ))
        .layer(DefaultBodyLimit::max(MAX_A2A_REQUEST_BYTES));
    Router::new()
        .route("/.well-known/agent.json", get(agent_card))
        .merge(rpc_routes)
        .with_state(state)
}

async fn a2a_request_guard(
    State(state): State<Arc<A2AState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(status) = validate_content_length(request.headers()) {
        let message = if status == StatusCode::PAYLOAD_TOO_LARGE {
            "Request body too large"
        } else {
            "Invalid Content-Length"
        };
        return secured_json(status, json!({ "error": message }));
    }
    if !crate::server::bearer_authorized(request.headers(), Some(&state.auth.bearer_token)) {
        return secured_json(StatusCode::UNAUTHORIZED, json!({ "error": "Unauthorized" }));
    }
    next.run(request).await
}

fn validate_content_length(headers: &HeaderMap) -> Result<(), StatusCode> {
    let mut values = headers.get_all(CONTENT_LENGTH).iter();
    let Some(value) = values.next() else {
        return Ok(());
    };
    if values.next().is_some() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let length = value
        .to_str()
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .ok_or(StatusCode::BAD_REQUEST)?;
    if length > MAX_A2A_REQUEST_BYTES {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    Ok(())
}

async fn agent_card(State(state): State<Arc<A2AState>>) -> Response {
    secured_json(StatusCode::OK, state.card.clone())
}

async fn handle_a2a_rpc(State(state): State<Arc<A2AState>>, body: Bytes) -> Response {
    if body.len() > MAX_A2A_REQUEST_BYTES {
        return secured_json(
            StatusCode::PAYLOAD_TOO_LARGE,
            json!({ "error": "Request body too large" }),
        );
    }
    let Ok(request) = serde_json::from_slice::<Value>(&body) else {
        return secured_json(
            StatusCode::OK,
            rpc_error(&Value::Null, JSON_RPC_PARSE_ERROR, "Parse error"),
        );
    };
    let response = dispatch_rpc(&state, request).await;
    secured_json(StatusCode::OK, response)
}

async fn dispatch_rpc(state: &Arc<A2AState>, request: Value) -> Value {
    let Some(object) = request.as_object() else {
        return rpc_error(&Value::Null, JSON_RPC_INVALID_REQUEST, "Invalid Request");
    };
    let id = object.get("id").cloned().unwrap_or(Value::Null);
    if !valid_json_rpc_id(&id) || object.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return rpc_error(&Value::Null, JSON_RPC_INVALID_REQUEST, "Invalid Request");
    }
    let Some(method) = object.get("method").and_then(Value::as_str) else {
        return rpc_error(&Value::Null, JSON_RPC_INVALID_REQUEST, "Invalid Request");
    };
    let params = object.get("params");
    match method {
        "tasks/send" => rpc_task_result(&id, send_task(state, params).await),
        "tasks/get" => rpc_task_result(
            &id,
            task_id_param(params).and_then(|task_id| state.get_task(task_id)),
        ),
        "tasks/cancel" => rpc_task_result(
            &id,
            task_id_param(params).and_then(|task_id| state.cancel_task(task_id)),
        ),
        _ => rpc_error(&id, JSON_RPC_METHOD_NOT_FOUND, "Method not found"),
    }
}

fn valid_json_rpc_id(id: &Value) -> bool {
    match id {
        Value::Null | Value::Number(_) => true,
        Value::String(text) => text.len() <= MAX_JSON_RPC_ID_BYTES,
        Value::Bool(_) | Value::Array(_) | Value::Object(_) => false,
    }
}

fn task_id_param(params: Option<&Value>) -> Result<&str, A2ARpcError> {
    let id = params
        .and_then(Value::as_object)
        .and_then(|params| params.get("id"))
        .and_then(Value::as_str)
        .ok_or(INVALID_PARAMS)?;
    if valid_task_id(id) {
        Ok(id)
    } else {
        Err(INVALID_PARAMS)
    }
}

fn valid_task_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_A2A_TASK_ID_BYTES
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn valid_prompt(prompt: &str) -> bool {
    !prompt.trim().is_empty()
        && prompt.len() <= MAX_A2A_PROMPT_BYTES
        && prompt
            .chars()
            .all(|character| !character.is_control() || matches!(character, '\n' | '\r' | '\t'))
}

async fn send_task(state: &Arc<A2AState>, params: Option<&Value>) -> Result<A2ATask, A2ARpcError> {
    let id = task_id_param(params)?;
    let prompt = params
        .and_then(Value::as_object)
        .and_then(|params| params.get("prompt"))
        .and_then(Value::as_str)
        .ok_or(INVALID_PARAMS)?;
    if !valid_prompt(prompt) {
        return Err(INVALID_PARAMS);
    }
    let task = A2ATask {
        id: id.to_owned(),
        state: A2ATaskState::Working,
        prompt: prompt.to_owned(),
        output: None,
        error: None,
        created_at_unix_secs: OffsetDateTime::now_utc().unix_timestamp(),
    };
    let (sequence, mut cancel_rx) = state.admit_task(task.clone())?;
    let mut in_flight_guard = InFlightTaskGuard::new(Arc::clone(state), task.id.clone(), sequence);
    let execution = tokio::select! {
        result = tokio::time::timeout(
            state.task_timeout,
            state.backend.execute_task(&task.id, &task.prompt),
        ) => Some(result),
        () = wait_for_cancellation(&mut cancel_rx) => None,
    };
    let mut completed = task.clone();
    match execution {
        Some(Ok(Ok(output))) => {
            completed.state = A2ATaskState::Completed;
            completed.output = Some(scrub_bounded(
                &output,
                &state.auth.bearer_token,
                MAX_A2A_OUTPUT_BYTES,
            ));
            completed.error = None;
        }
        Some(Ok(Err(error))) => {
            completed.state = A2ATaskState::Failed;
            completed.output = None;
            completed.error = Some(scrub_bounded(
                &error.to_string(),
                &state.auth.bearer_token,
                MAX_A2A_ERROR_BYTES,
            ));
        }
        Some(Err(_)) => {
            completed.state = A2ATaskState::Failed;
            completed.output = None;
            completed.error = Some("A2A task execution timed out".to_owned());
        }
        None => {
            completed = canceled_task(&task);
        }
    }
    let finish = state.finish_task(&task.id, sequence, completed, &cancel_rx);
    let (returned, finished) = resolve_finish_result(&task, finish);
    if finished {
        in_flight_guard.disarm();
    }
    Ok(returned)
}

async fn wait_for_cancellation(cancel_rx: &mut tokio::sync::watch::Receiver<bool>) {
    loop {
        if *cancel_rx.borrow_and_update() {
            return;
        }
        if cancel_rx.changed().await.is_err() {
            return;
        }
    }
}

fn canceled_task(task: &A2ATask) -> A2ATask {
    let mut canceled = task.clone();
    canceled.state = A2ATaskState::Canceled;
    canceled.output = None;
    canceled.error = None;
    canceled
}

fn resolve_finish_result(original: &A2ATask, result: FinishTaskResult) -> (A2ATask, bool) {
    match result {
        FinishTaskResult::Finished(task) => (task, true),
        FinishTaskResult::Stale => (canceled_task(original), false),
    }
}

fn truncate_utf8(text: &str, max_bytes: usize) -> &str {
    let mut end = text.len().min(max_bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn scrub_bounded(raw: &str, bearer_token: &str, max_bytes: usize) -> String {
    let pre_redaction_limit = max_bytes
        .saturating_mul(2)
        .saturating_add(bearer_token.len().saturating_add(128))
        .min(256 * 1024);
    let bounded = truncate_utf8(raw, pre_redaction_limit);
    let pre_redacted = bounded.replace(bearer_token, "[REDACTED]");
    let redacted = Redactor::redact_text(&pre_redacted, None);
    if redacted.contains(bearer_token) {
        return truncate_utf8("[REDACTED]", max_bytes).to_owned();
    }
    truncate_utf8(&redacted, max_bytes).to_owned()
}

fn rpc_task_result(id: &Value, result: Result<A2ATask, A2ARpcError>) -> Value {
    match result {
        Ok(task) => match serde_json::to_value(task) {
            Ok(task) => rpc_success(id, &task),
            Err(_) => rpc_error(id, JSON_RPC_INTERNAL_ERROR, "Internal error"),
        },
        Err(error) => rpc_error(id, error.code, error.message),
    }
}

fn rpc_success(id: &Value, result: &Value) -> Value {
    json!({ "jsonrpc": "2.0", "id": id, "result": result })
}

fn rpc_error(id: &Value, code: i64, message: &'static str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn secured_json(status: StatusCode, value: impl Serialize) -> Response {
    let mut response = (status, axum::Json(value)).into_response();
    let headers = response.headers_mut();
    headers.insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if status == StatusCode::UNAUTHORIZED {
        headers.insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    }
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );
    response
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use axum::http::header::AUTHORIZATION;
    use serde_json::Value;
    use tokio::net::TcpListener;
    use tokio::sync::Notify;
    use tokio::task::JoinHandle;

    use super::*;

    const TEST_TOKEN: &str = "a2a-test-token-that-must-stay-secret";
    const TEST_SECRET: &str = "sk-abcdefghijklmnop";

    struct TestBackend {
        outcome: Result<String, String>,
        delay: Duration,
        calls: Arc<AtomicUsize>,
        dropped: Arc<AtomicBool>,
        started: Option<Arc<Notify>>,
        release: Option<Arc<Notify>>,
    }

    impl TestBackend {
        fn responding(output: &str) -> Self {
            Self {
                outcome: Ok(output.to_owned()),
                delay: Duration::ZERO,
                calls: Arc::new(AtomicUsize::new(0)),
                dropped: Arc::new(AtomicBool::new(false)),
                started: None,
                release: None,
            }
        }

        fn failing(error: &str) -> Self {
            Self {
                outcome: Err(error.to_owned()),
                ..Self::responding("unused")
            }
        }

        fn blocking(started: Arc<Notify>, release: Arc<Notify>) -> Self {
            Self {
                started: Some(started),
                release: Some(release),
                ..Self::responding("released")
            }
        }
    }

    struct ExecutionDropGuard(Arc<AtomicBool>);

    impl Drop for ExecutionDropGuard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[async_trait::async_trait]
    impl A2AExecutionBackend for TestBackend {
        async fn execute_task(&self, _task_id: &str, _prompt: &str) -> HermesResult<String> {
            let _drop_guard = ExecutionDropGuard(Arc::clone(&self.dropped));
            self.calls.fetch_add(1, Ordering::SeqCst);
            if let Some(started) = &self.started {
                started.notify_one();
            }
            if let Some(release) = &self.release {
                release.notified().await;
            } else if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            self.outcome.clone().map_err(HermesError::Protocol)
        }
    }

    fn card() -> A2AAgentCard {
        A2AAgentCard {
            name: "Hermes Test".to_owned(),
            description: "A2A adapter test agent".to_owned(),
            url: "https://agent.example.invalid/a2a".to_owned(),
            version: "1.0.0".to_owned(),
            skills: vec![A2ASkill {
                id: "chat".to_owned(),
                name: "Chat".to_owned(),
                description: "Execute prompts".to_owned(),
            }],
            authentication: A2AAuthScheme::bearer(),
        }
    }

    fn router(backend: Arc<TestBackend>) -> Router {
        build_a2a_router(card(), A2AAuthConfig::new(TEST_TOKEN).unwrap(), backend)
    }

    fn router_with_limits(
        backend: Arc<TestBackend>,
        max_tasks: usize,
        timeout: Duration,
    ) -> Router {
        build_a2a_router_with_limits(
            card(),
            A2AAuthConfig::new(TEST_TOKEN).unwrap(),
            backend,
            max_tasks,
            timeout,
        )
    }

    fn state_with_limits(
        backend: Arc<TestBackend>,
        max_tasks: usize,
        timeout: Duration,
    ) -> Arc<A2AState> {
        state_with_limits_and_token(backend, TEST_TOKEN, max_tasks, timeout)
    }

    fn state_with_limits_and_token(
        backend: Arc<TestBackend>,
        token: &str,
        max_tasks: usize,
        timeout: Duration,
    ) -> Arc<A2AState> {
        Arc::new(A2AState {
            card: card(),
            auth: A2AAuthConfig::new(token).unwrap(),
            backend,
            tasks: Mutex::new(A2ATaskStore::default()),
            max_tasks,
            task_timeout: timeout,
        })
    }

    fn working_task(id: &str) -> A2ATask {
        A2ATask {
            id: id.to_owned(),
            state: A2ATaskState::Working,
            prompt: "private-prompt".to_owned(),
            output: None,
            error: None,
            created_at_unix_secs: 0,
        }
    }

    async fn send_on_state(state: &Arc<A2AState>, id: &str) -> A2ATask {
        let params = json!({ "id": id, "prompt": "work" });
        send_task(state, Some(&params)).await.unwrap()
    }

    struct TestServer {
        address: SocketAddr,
        client: reqwest::Client,
        task: JoinHandle<()>,
    }

    impl TestServer {
        async fn new(router: Router) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let task = tokio::spawn(async move {
                axum::serve(listener, router).await.unwrap();
            });
            Self {
                address,
                client: reqwest::Client::new(),
                task,
            }
        }

        fn rpc_url(&self) -> String {
            format!("http://{}/a2a", self.address)
        }

        async fn rpc(&self, method: &str, params: Value) -> Value {
            post_rpc(
                &self.client,
                &self.rpc_url(),
                json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }),
            )
            .await
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn post_rpc(client: &reqwest::Client, url: &str, request: Value) -> Value {
        client
            .post(url)
            .bearer_auth(TEST_TOKEN)
            .json(&request)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn agent_card_is_public_and_has_security_headers() {
        let server = TestServer::new(router(Arc::new(TestBackend::responding("unused")))).await;
        let response = server
            .client
            .get(format!("http://{}/.well-known/agent.json", server.address))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get("x-content-type-options"),
            Some(&HeaderValue::from_static("nosniff"))
        );
        assert_eq!(
            response.headers().get(CACHE_CONTROL),
            Some(&HeaderValue::from_static("no-store"))
        );
        let card: A2AAgentCard = response.json().await.unwrap();
        assert_eq!(card.name, "Hermes Test");
        assert_eq!(card.authentication.schemes, ["Bearer"]);
    }

    #[tokio::test]
    async fn missing_and_wrong_bearer_return_neutral_401_with_challenge() {
        let backend = Arc::new(TestBackend::responding("unused"));
        let server = TestServer::new(router(backend.clone())).await;
        let request = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tasks/get",
            "params": { "id": "missing" }
        });
        for authorization in [None, Some("Bearer wrong-token-that-must-not-be-echoed")] {
            let mut builder = server.client.post(server.rpc_url()).json(&request);
            if let Some(authorization) = authorization {
                builder = builder.header(AUTHORIZATION, authorization);
            }
            let response = builder.send().await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            assert_eq!(
                response.headers().get(WWW_AUTHENTICATE),
                Some(&HeaderValue::from_static("Bearer"))
            );
            let body = response.text().await.unwrap();
            assert!(!body.contains(TEST_TOKEN));
            assert!(!body.contains("wrong-token-that-must-not-be-echoed"));
            assert_eq!(body, r#"{"error":"Unauthorized"}"#);
        }
        assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn auth_rejects_weak_or_invalid_tokens_and_redacts_debug() {
        let invalid_tokens = [
            String::new(),
            "x".repeat(15),
            format!("{}é", "a".repeat(15)),
            format!("{}\u{0}", "a".repeat(15)),
            format!("{}\u{7f}", "a".repeat(15)),
            format!("{} ", "a".repeat(15)),
            format!("{}\n", "a".repeat(15)),
        ];
        for token in invalid_tokens {
            assert!(A2AAuthConfig::new(token).is_err());
        }
        assert!(A2AAuthConfig::new("valid!token-with-punctuation").is_ok());
        let config = A2AAuthConfig::new(TEST_TOKEN).unwrap();
        let debug = format!("{config:?}");
        assert!(debug.contains("[REDACTED]"));
        assert!(!debug.contains(TEST_TOKEN));
    }

    #[test]
    fn startup_resolution_is_opt_in_and_rejects_incomplete_settings() {
        let disabled = A2AConfig::default();
        assert!(
            resolve_a2a_runtime_config(&disabled, Some(TEST_TOKEN))
                .unwrap()
                .is_none()
        );

        let mut enabled = A2AConfig {
            enabled: true,
            public_url: Some("https://agent.example.invalid/a2a".to_owned()),
            ..A2AConfig::default()
        };
        assert!(matches!(
            resolve_a2a_runtime_config(&enabled, None).unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(resolve_a2a_runtime_config(&enabled, Some("short")).is_err());

        for invalid_url in [
            None,
            Some(String::new()),
            Some("/a2a".to_owned()),
            Some("ftp://agent.example.invalid/a2a".to_owned()),
            Some("https://user:password@agent.example.invalid/a2a".to_owned()),
            Some("https://agent.example.invalid/a2a?tenant=secret".to_owned()),
        ] {
            enabled.public_url = invalid_url;
            assert!(resolve_a2a_runtime_config(&enabled, Some(TEST_TOKEN)).is_err());
        }

        enabled.public_url = Some("https://agent.example.invalid/a2a".to_owned());
        enabled.agent_name = "  ".to_owned();
        assert!(resolve_a2a_runtime_config(&enabled, Some(TEST_TOKEN)).is_err());
        enabled.agent_name = "Hermes Startup".to_owned();
        enabled.agent_description.clear();
        assert!(resolve_a2a_runtime_config(&enabled, Some(TEST_TOKEN)).is_err());

        enabled.agent_description = "Startup wiring test".to_owned();
        let resolved = resolve_a2a_runtime_config(&enabled, Some(TEST_TOKEN))
            .unwrap()
            .unwrap();
        assert_eq!(resolved.card.name, "Hermes Startup");
        assert_eq!(resolved.card.url, "https://agent.example.invalid/a2a");
        assert_eq!(resolved.card.version, crate::CRATE_VERSION);
        assert_eq!(resolved.card.authentication.schemes, ["Bearer"]);
        assert!(!format!("{:?}", resolved.auth).contains(TEST_TOKEN));
    }

    #[tokio::test]
    async fn send_then_get_returns_redacted_output() {
        let backend = Arc::new(TestBackend::responding(&format!(
            "completed with credential {TEST_SECRET}"
        )));
        let server = TestServer::new(router(backend.clone())).await;
        let sent = server
            .rpc("tasks/send", json!({ "id": "task-1", "prompt": "hello" }))
            .await;
        assert_eq!(sent["result"]["state"], "completed");
        assert!(!sent.to_string().contains(TEST_SECRET));
        assert!(
            sent["result"]["output"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        let fetched = server.rpc("tasks/get", json!({ "id": "task-1" })).await;
        assert_eq!(fetched["result"], sent["result"]);
        assert_eq!(backend.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn invalid_ids_and_prompts_return_invalid_params() {
        let backend = Arc::new(TestBackend::responding("unused"));
        let server = TestServer::new(router(backend.clone())).await;
        let oversized_id = "x".repeat(MAX_A2A_TASK_ID_BYTES + 1);
        for id in [
            "",
            "bad id",
            "bad/slash",
            "line\nfeed",
            oversized_id.as_str(),
        ] {
            let response = server
                .rpc("tasks/send", json!({ "id": id, "prompt": "valid" }))
                .await;
            assert_eq!(response["error"]["code"], JSON_RPC_INVALID_PARAMS, "{id:?}");
        }
        let oversized_prompt = "p".repeat(MAX_A2A_PROMPT_BYTES + 1);
        for prompt in ["", " \n\t ", "bad\u{0}prompt", oversized_prompt.as_str()] {
            let response = server
                .rpc("tasks/send", json!({ "id": "valid-id", "prompt": prompt }))
                .await;
            assert_eq!(
                response["error"]["code"], JSON_RPC_INVALID_PARAMS,
                "{prompt:?}"
            );
        }
        assert_eq!(backend.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn malformed_requests_and_unknown_methods_use_exact_error_codes() {
        let server = TestServer::new(router(Arc::new(TestBackend::responding("unused")))).await;
        let malformed = server
            .client
            .post(server.rpc_url())
            .bearer_auth(TEST_TOKEN)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body("not-json")
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        assert_eq!(malformed["error"]["code"], JSON_RPC_PARSE_ERROR);

        let missing_version = post_rpc(
            &server.client,
            &server.rpc_url(),
            json!({ "id": 1, "method": "tasks/get", "params": { "id": "x" } }),
        )
        .await;
        assert_eq!(missing_version["error"]["code"], JSON_RPC_INVALID_REQUEST);

        let unknown = post_rpc(
            &server.client,
            &server.rpc_url(),
            json!({ "jsonrpc": "2.0", "id": 1, "method": "tasks/unknown" }),
        )
        .await;
        assert_eq!(unknown["error"]["code"], JSON_RPC_METHOD_NOT_FOUND);

        let invalid_params = server.rpc("tasks/send", json!({ "id": 12 })).await;
        assert_eq!(invalid_params["error"]["code"], JSON_RPC_INVALID_PARAMS);
    }

    #[tokio::test]
    async fn oversized_body_and_content_length_are_rejected() {
        let server = TestServer::new(router(Arc::new(TestBackend::responding("unused")))).await;
        let response = server
            .client
            .post(server.rpc_url())
            .bearer_auth(TEST_TOKEN)
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body(" ".repeat(MAX_A2A_REQUEST_BYTES + 1))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, HeaderValue::from_static("-1"));
        assert_eq!(
            validate_content_length(&headers),
            Err(StatusCode::BAD_REQUEST)
        );
        headers.insert(
            CONTENT_LENGTH,
            HeaderValue::from_str(&(MAX_A2A_REQUEST_BYTES + 1).to_string()).unwrap(),
        );
        assert_eq!(
            validate_content_length(&headers),
            Err(StatusCode::PAYLOAD_TOO_LARGE)
        );
    }

    #[tokio::test]
    async fn timeout_fails_task_without_leaking_backend_material() {
        let secret = "timeout-backend-secret";
        let backend = Arc::new(TestBackend {
            delay: Duration::from_secs(5),
            ..TestBackend::responding(secret)
        });
        let server = TestServer::new(router_with_limits(
            backend,
            MAX_A2A_TASKS,
            Duration::from_millis(20),
        ))
        .await;
        let response = server
            .rpc("tasks/send", json!({ "id": "slow", "prompt": "wait" }))
            .await;
        assert_eq!(response["result"]["state"], "failed");
        assert_eq!(response["result"]["error"], "A2A task execution timed out");
        assert!(!response.to_string().contains(secret));
        let fetched = server.rpc("tasks/get", json!({ "id": "slow" })).await;
        assert_eq!(fetched["result"]["state"], "failed");
    }

    #[tokio::test]
    async fn backend_errors_are_redacted_and_bounded() {
        let backend = Arc::new(TestBackend::failing(&format!(
            "backend failed with {TEST_SECRET} {}",
            "x".repeat(MAX_A2A_ERROR_BYTES * 2)
        )));
        let server = TestServer::new(router(backend)).await;
        let response = server
            .rpc("tasks/send", json!({ "id": "failure", "prompt": "work" }))
            .await;
        assert_eq!(response["result"]["state"], "failed");
        let error = response["result"]["error"].as_str().unwrap();
        assert!(error.len() <= MAX_A2A_ERROR_BYTES);
        assert!(error.contains("[REDACTED]"));
        assert!(!error.contains(TEST_SECRET));
    }

    #[tokio::test]
    async fn vastly_oversized_unicode_backend_output_is_bounded_cleanly() {
        let output = "é".repeat(MAX_A2A_OUTPUT_BYTES * 4);
        let state = state_with_limits(
            Arc::new(TestBackend::responding(&output)),
            MAX_A2A_TASKS,
            DEFAULT_A2A_TASK_TIMEOUT,
        );
        let task = send_on_state(&state, "large-output").await;
        assert_eq!(task.state, A2ATaskState::Completed);
        let output = task.output.unwrap();
        assert_eq!(output.len(), MAX_A2A_OUTPUT_BYTES);
        assert_eq!(output.chars().count(), MAX_A2A_OUTPUT_BYTES / 2);
    }

    #[tokio::test]
    async fn configured_bearer_is_scrubbed_from_output_and_error_before_patterns() {
        let token = "split!bearer-token-1234567890";
        let output_state = state_with_limits_and_token(
            Arc::new(TestBackend::responding(&format!(
                "Authorization: Bearer {token}; repeated={token}"
            ))),
            token,
            MAX_A2A_TASKS,
            DEFAULT_A2A_TASK_TIMEOUT,
        );
        let output_task = send_on_state(&output_state, "token-output").await;
        let output = output_task.output.unwrap();
        assert!(!output.contains(token));
        assert!(output.contains("[REDACTED]"));

        let error_state = state_with_limits_and_token(
            Arc::new(TestBackend::failing(&format!(
                "Authorization: Bearer {token}; repeated={token}"
            ))),
            token,
            MAX_A2A_TASKS,
            DEFAULT_A2A_TASK_TIMEOUT,
        );
        let error_task = send_on_state(&error_state, "token-error").await;
        let error = error_task.error.unwrap();
        assert!(!error.contains(token));
        assert!(error.contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn cancel_drops_backend_immediately_and_missing_is_not_found() {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let backend = Arc::new(TestBackend::blocking(started.clone(), release));
        let dropped = Arc::clone(&backend.dropped);
        let server = TestServer::new(router_with_limits(
            backend,
            MAX_A2A_TASKS,
            Duration::from_secs(5),
        ))
        .await;
        let client = server.client.clone();
        let url = server.rpc_url();
        let send = tokio::spawn(async move {
            post_rpc(
                &client,
                &url,
                json!({
                    "jsonrpc": "2.0", "id": 1, "method": "tasks/send",
                    "params": { "id": "cancel-me", "prompt": "work" }
                }),
            )
            .await
        });
        started.notified().await;
        assert!(!dropped.load(Ordering::SeqCst));
        let canceled = server
            .rpc("tasks/cancel", json!({ "id": "cancel-me" }))
            .await;
        assert_eq!(canceled["result"]["state"], "canceled");
        let send_response = tokio::time::timeout(Duration::from_millis(100), send)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(send_response["result"]["state"], "canceled");
        assert!(dropped.load(Ordering::SeqCst));

        let terminal = server
            .rpc("tasks/cancel", json!({ "id": "cancel-me" }))
            .await;
        assert_eq!(terminal["result"]["state"], "canceled");
        let missing = server
            .rpc("tasks/cancel", json!({ "id": "not-present" }))
            .await;
        assert_eq!(missing["error"]["code"], A2A_TASK_NOT_FOUND);
    }

    #[tokio::test]
    async fn aborting_send_cancels_task_and_releases_in_flight_slot() {
        let started = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let backend = Arc::new(TestBackend::blocking(started.clone(), release));
        let dropped = Arc::clone(&backend.dropped);
        let state = state_with_limits(backend, 1, Duration::from_secs(30));
        let send_state = Arc::clone(&state);
        let send = tokio::spawn(async move { send_on_state(&send_state, "aborted").await });
        started.notified().await;
        send.abort();
        assert!(send.await.unwrap_err().is_cancelled());
        assert!(dropped.load(Ordering::SeqCst));

        let task = state.get_task("aborted").unwrap();
        assert_eq!(task.state, A2ATaskState::Canceled);
        assert_ne!(task.state, A2ATaskState::Working);
        let store = state.lock_tasks();
        assert_eq!(store.in_flight, 0);
        let entry = store.entries.get("aborted").unwrap();
        assert!(!entry.in_flight);
        assert!(entry.cancel_tx.is_none());
    }

    #[test]
    fn canceled_stale_finish_never_returns_completed_after_same_id_reuse() {
        let state = state_with_limits(
            Arc::new(TestBackend::responding("replacement")),
            1,
            DEFAULT_A2A_TASK_TIMEOUT,
        );
        let original = working_task("reused-id");
        let (original_sequence, cancel_rx) = state.admit_task(original.clone()).unwrap();
        assert_eq!(
            state.cancel_task("reused-id").unwrap().state,
            A2ATaskState::Canceled
        );
        let canceled_finish = state.finish_task(
            "reused-id",
            original_sequence,
            canceled_task(&original),
            &cancel_rx,
        );
        let (canceled, finished) = resolve_finish_result(&original, canceled_finish);
        assert!(finished);
        assert_eq!(canceled.state, A2ATaskState::Canceled);

        let (replacement_sequence, _replacement_rx) =
            state.admit_task(working_task("reused-id")).unwrap();
        assert_ne!(replacement_sequence, original_sequence);
        let mut locally_completed = original.clone();
        locally_completed.state = A2ATaskState::Completed;
        locally_completed.output = Some("stale-result".to_owned());
        let finish_outcome = state.finish_task(
            "reused-id",
            original_sequence,
            locally_completed,
            &cancel_rx,
        );
        let (returned, finished) = resolve_finish_result(&original, finish_outcome);
        assert!(!finished);
        assert_eq!(returned.state, A2ATaskState::Canceled);
        assert_eq!(returned.output, None);
        assert_ne!(returned.state, A2ATaskState::Completed);
        assert_eq!(
            state.get_task("reused-id").unwrap().state,
            A2ATaskState::Working
        );
    }

    #[tokio::test]
    async fn bounded_store_evicts_oldest_terminal_task() {
        let server = TestServer::new(router_with_limits(
            Arc::new(TestBackend::responding("done")),
            2,
            DEFAULT_A2A_TASK_TIMEOUT,
        ))
        .await;
        for id in ["first", "second", "third"] {
            let response = server
                .rpc("tasks/send", json!({ "id": id, "prompt": "work" }))
                .await;
            assert_eq!(response["result"]["state"], "completed");
        }
        let evicted = server.rpc("tasks/get", json!({ "id": "first" })).await;
        assert_eq!(evicted["error"]["code"], A2A_TASK_NOT_FOUND);
        for id in ["second", "third"] {
            let retained = server.rpc("tasks/get", json!({ "id": id })).await;
            assert_eq!(retained["result"]["id"], id);
        }
    }

    #[test]
    fn active_store_cap_fails_closed_and_never_grows_unbounded() {
        let state = state_with_limits(
            Arc::new(TestBackend::responding("unused")),
            2,
            DEFAULT_A2A_TASK_TIMEOUT,
        );
        let _admissions =
            ["active-1", "active-2"].map(|id| state.admit_task(working_task(id)).unwrap());
        assert_eq!(state.lock_tasks().in_flight, 2);
        assert_eq!(
            state
                .admit_task(working_task("active-1"))
                .map(|_| ())
                .unwrap_err()
                .code,
            A2A_TASK_ACTIVE
        );
        assert_eq!(
            state
                .admit_task(working_task("overflow"))
                .map(|_| ())
                .unwrap_err()
                .code,
            A2A_TASK_STORE_FULL
        );

        assert_eq!(
            state.cancel_task("active-1").unwrap().state,
            A2ATaskState::Canceled
        );
        assert_eq!(state.lock_tasks().in_flight, 2);
        assert_eq!(
            state
                .admit_task(working_task("active-1"))
                .map(|_| ())
                .unwrap_err()
                .code,
            A2A_TASK_ACTIVE
        );
        assert_eq!(
            state
                .admit_task(working_task("after-cancel"))
                .map(|_| ())
                .unwrap_err()
                .code,
            A2A_TASK_STORE_FULL
        );
        let store = state.lock_tasks();
        assert_eq!(store.entries.len(), 2);
        assert!(store.entries.values().all(|entry| entry.in_flight));
    }

    #[test]
    fn debug_output_redacts_tokens_prompts_outputs_and_errors() {
        let state = A2AState {
            card: card(),
            auth: A2AAuthConfig::new(TEST_TOKEN).unwrap(),
            backend: Arc::new(TestBackend::responding("unused")),
            tasks: Mutex::new(A2ATaskStore::default()),
            max_tasks: 1,
            task_timeout: DEFAULT_A2A_TASK_TIMEOUT,
        };
        let task = A2ATask {
            id: "debug-task".to_owned(),
            state: A2ATaskState::Failed,
            prompt: "private-prompt-material".to_owned(),
            output: Some("private-output-material".to_owned()),
            error: Some("private-error-material".to_owned()),
            created_at_unix_secs: 0,
        };
        let task_debug = format!("{task:?}");
        state.admit_task(task).unwrap();
        let state_debug = format!("{state:?}");
        for debug in [task_debug, state_debug] {
            assert!(!debug.contains(TEST_TOKEN));
            assert!(!debug.contains("private-prompt-material"));
            assert!(!debug.contains("private-output-material"));
            assert!(!debug.contains("private-error-material"));
        }
    }

    #[test]
    fn public_types_and_backend_are_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<A2AAgentCard>();
        assert_send_sync::<A2ASkill>();
        assert_send_sync::<A2AAuthScheme>();
        assert_send_sync::<A2AAuthConfig>();
        assert_send_sync::<A2ATask>();
        assert_send_sync::<A2ATaskState>();
        assert_send_sync::<Arc<dyn A2AExecutionBackend>>();
        assert_send_sync::<A2AState>();
    }
}
