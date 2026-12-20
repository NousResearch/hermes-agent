//! Authenticated dashboard REST API and shared managed-installation write guard.
//!
//! Every route in this module uses the same bearer-token check as the existing
//! `/v1/models` and `/v1/chat/completions` endpoints. Mutating routes also call
//! [`check_managed_write_allowed`] before touching durable state.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesResult, Message, SecretScope, SessionId,
    validate_profile_name,
};
use hermes_security::Redactor;
use hermes_storage::{CronRunRecord, MemoryEntry, MemoryScope, StateStore};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::detached::{DetachedDeliveryOutcome, DetachedDeliveryRequest, DetachedDisplayKind};
use crate::server::RuntimeState;

/// Maximum JSON request body accepted by dashboard mutation routes.
const DASHBOARD_BODY_LIMIT_BYTES: usize = 16 * 1024;
/// Default number of sessions returned by `GET /api/sessions`.
const DEFAULT_SESSION_LIMIT: usize = 50;
/// Maximum number of sessions returned by `GET /api/sessions`.
const MAX_SESSION_LIMIT: usize = 200;
/// Default number of messages returned by `GET /api/sessions/{id}/messages`.
const DEFAULT_MESSAGE_LIMIT: usize = 200;
/// Maximum number of messages returned by `GET /api/sessions/{id}/messages`.
const MAX_MESSAGE_LIMIT: usize = 1_000;
/// Maximum accepted cron job identifier length in bytes.
const MAX_JOB_ID_BYTES: usize = 256;
/// Default number of cron runs returned by `GET /api/jobs/{id}/runs`.
const DEFAULT_JOB_RUN_LIMIT: usize = 20;
/// Maximum number of cron runs returned by `GET /api/jobs/{id}/runs`.
const MAX_JOB_RUN_LIMIT: usize = 100;
/// Default number of memory entries returned by `GET /api/memory`.
const DEFAULT_MEMORY_LIMIT: usize = 50;
/// Maximum number of memory entries returned by `GET /api/memory`.
const MAX_MEMORY_LIMIT: usize = 200;
/// Maximum accepted memory key length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_KEY_BYTES: usize = 128;
/// Maximum accepted memory content length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_CONTENT_BYTES: usize = 4_096;
/// Maximum number of tags accepted on one memory entry (aligned with `MemoryTool`).
const MAX_MEMORY_TAGS: usize = 16;
/// Maximum accepted memory tag length in bytes (aligned with `MemoryTool`).
const MAX_MEMORY_TAG_BYTES: usize = 48;
/// Maximum accepted memory search query length in bytes.
const MAX_MEMORY_QUERY_BYTES: usize = 256;
/// Maximum accepted model identifier length in bytes.
const MAX_MODEL_NAME_BYTES: usize = 128;
/// Maximum number of skills returned by `GET /v1/skills`.
const MAX_SKILLS_CATALOG: usize = 500;
/// Maximum characters retained per skill name or category in `GET /v1/skills`.
const MAX_SKILL_LABEL_CHARS: usize = 128;
/// Maximum characters retained per skill description in `GET /v1/skills`.
const MAX_SKILL_DESCRIPTION_CHARS: usize = 512;
/// Maximum number of MCP servers returned by `GET /api/mcp`.
const MAX_MCP_LIST_ENTRIES: usize = 256;
/// Maximum directory entries inspected when enumerating `profiles/` in `GET /api/profiles`.
const MAX_PROFILE_SCAN_ENTRIES: usize = 10_000;
/// Maximum number of profiles returned by `GET /api/profiles`.
const MAX_PROFILE_LIST_ENTRIES: usize = 1_000;

/// Refuse dashboard mutations on managed installations or pinned environment keys.
///
/// A `.managed` sentinel inside `hermes_home` blocks every write regardless of
/// whether it is a regular file, directory, or symbolic link. An unreadable
/// sentinel path also fails closed. An explicitly supplied `env_key` is refused
/// when it is blank or appears in `pinned_env_keys`.
pub fn check_managed_write_allowed<S: std::hash::BuildHasher>(
    hermes_home: &Path,
    pinned_env_keys: &HashSet<String, S>,
    env_key: Option<&str>,
) -> Result<(), (StatusCode, &'static str)> {
    match std::fs::symlink_metadata(hermes_home.join(".managed")) {
        Ok(_) => {
            return Err((
                StatusCode::CONFLICT,
                "installation is managed; write refused",
            ));
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(_) => {
            return Err((StatusCode::CONFLICT, "unable to verify managed lock state"));
        }
    }
    if let Some(raw_key) = env_key {
        let key = raw_key.trim();
        if key.is_empty() {
            return Err((StatusCode::BAD_REQUEST, "environment key must not be empty"));
        }
        if pinned_env_keys.contains(key) {
            return Err((
                StatusCode::CONFLICT,
                "environment key is pinned; write refused",
            ));
        }
    }
    Ok(())
}

/// Build the authenticated dashboard REST routes around gateway runtime state.
pub(crate) fn routes(state: Arc<RuntimeState>) -> Router<Arc<RuntimeState>> {
    Router::new()
        .route("/v1/capabilities", get(capabilities))
        .route("/v1/toolsets", get(list_toolsets))
        .route("/v1/skills", get(list_skills))
        .route("/api/status", get(api_status))
        .route("/api/sessions", get(list_sessions))
        .route(
            "/api/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/api/sessions/{id}/messages", get(session_messages))
        .route(
            "/api/sessions/{id}/detached-results",
            post(deliver_detached_result),
        )
        .route("/api/sessions/{id}/fork", post(fork_session))
        .route("/api/sessions/{id}/model", post(set_session_model))
        .route("/api/sessions/{id}/compact", post(compact_session))
        .route("/api/sessions/{id}/undo", post(undo_session))
        .route("/api/jobs", get(list_jobs).post(create_job))
        .route("/api/jobs/{id}", delete(delete_job))
        .route("/api/jobs/{id}/runs", get(job_runs))
        .route("/api/jobs/{id}/pause", post(pause_job))
        .route("/api/jobs/{id}/resume", post(resume_job))
        .route("/api/jobs/{id}/run", post(run_job))
        .route("/api/config", get(get_config))
        .route("/api/mode", get(get_mode))
        .route("/api/mcp", get(list_mcp))
        .route("/api/profiles", get(list_profiles))
        .route("/api/memory", get(list_memory).put(upsert_memory))
        .route("/api/memory/search", get(search_memory))
        .route("/api/memory/{scope}/{key}", delete(delete_memory))
        .route("/api/pairing", get(pairing_status))
        .route_layer(middleware::from_fn_with_state(state, dashboard_auth))
        .layer(DefaultBodyLimit::max(DASHBOARD_BODY_LIMIT_BYTES))
}

async fn dashboard_auth(
    State(state): State<Arc<RuntimeState>>,
    request: Request,
    next: Next,
) -> Response {
    if let Err(response) = crate::server::require_auth(&state, request.headers()) {
        return response;
    }
    if !crate::server::request_origin_allowed(request.headers(), &state) {
        return crate::server::error_response(StatusCode::FORBIDDEN, "Forbidden origin");
    }
    if matches!(*request.method(), Method::POST | Method::PUT)
        && !crate::server::has_json_content_type(request.headers())
    {
        return crate::server::error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
        );
    }
    next.run(request).await
}

#[derive(Debug, Default, Deserialize)]
struct LimitQuery {
    limit: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ForkRequest {
    title: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CreateJobRequest {
    name: String,
    schedule: String,
    prompt: String,
    platform: Option<String>,
    target: Option<String>,
}

#[derive(Serialize)]
struct JobResponse {
    job: hermes_storage::CronJobRecord,
}

#[derive(Serialize)]
struct JobRunsResponse {
    runs: Vec<CronRunRecord>,
}

#[derive(Debug, Default, Deserialize)]
struct MemoryQuery {
    scope: Option<String>,
    limit: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct MemorySearchQuery {
    q: Option<String>,
    scope: Option<String>,
    limit: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UpsertMemoryRequest {
    scope: String,
    key: String,
    content: String,
    tags: Option<Vec<String>>,
}

#[derive(Serialize)]
struct MemoryResponse {
    memory: MemoryEntry,
}

#[derive(Serialize)]
struct MemoryListResponse {
    memories: Vec<MemoryEntry>,
}

#[derive(Serialize)]
struct MemorySearchResponse {
    entries: Vec<MemoryEntry>,
    count: usize,
}

#[derive(Serialize)]
struct PairingStatusResponse {
    tracked_senders: usize,
    locked: bool,
}

#[derive(Serialize)]
struct MessagesResponse {
    messages: Vec<Message>,
}

#[derive(Serialize)]
struct SessionsResponse {
    sessions: Vec<hermes_core::SessionMetadata>,
}

#[derive(Serialize)]
struct JobsResponse {
    jobs: Vec<hermes_storage::CronJobRecord>,
}

#[derive(Serialize)]
struct ModeResponse {
    mode: &'static str,
    configured: bool,
    available_modes: Vec<&'static str>,
    scope: &'static str,
}

#[derive(Serialize)]
#[allow(clippy::struct_excessive_bools)]
struct McpServerSummary {
    name: String,
    transport: String,
    enabled: bool,
    has_command: bool,
    argument_count: usize,
    has_endpoint: bool,
    pinned_tool_count: usize,
    require_pinned_tools: bool,
    allow_private: bool,
}

#[derive(Serialize)]
struct McpListResponse {
    count: usize,
    total_count: usize,
    truncated: bool,
    configured: bool,
    servers: Vec<McpServerSummary>,
}

#[derive(Serialize)]
struct ProfileSummary {
    name: String,
    active: bool,
}

#[derive(Serialize)]
struct ProfilesResponse {
    count: usize,
    active: Option<String>,
    truncated: bool,
    profiles: Vec<ProfileSummary>,
}

#[derive(Serialize)]
struct ToolsetSummary {
    name: String,
    tool_count: usize,
    tools: Vec<String>,
}

#[derive(Serialize)]
struct ToolsetsResponse {
    toolsets: Vec<ToolsetSummary>,
    count: usize,
    total_tools: usize,
}

#[derive(Serialize)]
struct SkillSummary {
    name: String,
    description: String,
    category: Option<String>,
}

#[derive(Serialize)]
struct SkillsResponse {
    skills: Vec<SkillSummary>,
    count: usize,
}

#[derive(Debug, Deserialize)]
struct SetSessionModelRequest {
    model: String,
}

#[derive(Serialize)]
struct SetSessionModelResponse {
    session_id: String,
    model: String,
    scope: &'static str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeliverDetachedResultRequest {
    result_key: String,
    display_kind: String,
    content: String,
}

impl std::fmt::Debug for DeliverDetachedResultRequest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DeliverDetachedResultRequest")
            .field("result_key", &self.result_key)
            .field("display_kind", &self.display_kind)
            .field("content_len", &self.content.len())
            .finish()
    }
}

fn parse_limit(
    query: &LimitQuery,
    default_limit: usize,
    maximum: usize,
) -> Result<usize, Response> {
    parse_limit_value(query.limit.as_deref(), default_limit, maximum)
}

fn parse_limit_value(
    raw: Option<&str>,
    default_limit: usize,
    maximum: usize,
) -> Result<usize, Response> {
    let Some(raw) = raw else {
        return Ok(default_limit);
    };
    let parsed = raw.parse::<usize>().map_err(|_| {
        crate::server::error_response(StatusCode::BAD_REQUEST, "limit must be an integer")
    })?;
    Ok(parsed.clamp(1, maximum))
}

fn parse_session_id(raw: &str) -> Result<SessionId, Response> {
    if crate::server::valid_session_id(raw) {
        Ok(SessionId(raw.to_owned()))
    } else {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid session id",
        ))
    }
}

fn validate_job_id(raw: &str) -> Result<(), Response> {
    if raw.is_empty() || raw.len() > MAX_JOB_ID_BYTES || raw.chars().any(char::is_control) {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid job id",
        ))
    } else {
        Ok(())
    }
}

fn validate_memory_search_query(raw: &str) -> Result<String, Response> {
    let query = raw.trim();
    if raw.len() > MAX_MEMORY_QUERY_BYTES
        || query.is_empty()
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid search query",
        ))
    } else {
        Ok(query.to_owned())
    }
}

fn validate_model_name(raw: &str) -> Result<String, Response> {
    let trimmed = raw.trim();
    if raw.len() > MAX_MODEL_NAME_BYTES
        || trimmed.is_empty()
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
        || trimmed.chars().any(char::is_whitespace)
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid model name",
        ))
    } else {
        Ok(trimmed.to_owned())
    }
}

fn approx_memory_bytes(entry: &MemoryEntry) -> usize {
    let tag_bytes = entry
        .tags
        .iter()
        .map(String::len)
        .fold(0_usize, usize::saturating_add);
    entry
        .id
        .len()
        .saturating_add(entry.scope.as_str().len())
        .saturating_add(entry.key.len())
        .saturating_add(entry.content.len())
        .saturating_add(tag_bytes)
}

fn parse_memory_scope(raw: &str) -> Option<MemoryScope> {
    if raw.chars().any(char::is_control) {
        return None;
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "user" => Some(MemoryScope::User),
        "agent" | "memory" => Some(MemoryScope::Agent),
        _ => None,
    }
}

fn is_forbidden_memory_char(character: char) -> bool {
    matches!(
        character,
        '\u{0085}'
            | '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

fn validate_memory_key(raw: &str) -> Result<String, Response> {
    let key = raw.trim();
    if key.is_empty()
        || raw.len() > MAX_MEMORY_KEY_BYTES
        || raw
            .chars()
            .any(|character| character.is_control() || is_forbidden_memory_char(character))
    {
        Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Invalid memory key",
        ))
    } else {
        Ok(key.to_owned())
    }
}

fn validate_memory_tags(raw_tags: Vec<String>) -> Result<Vec<String>, Response> {
    if raw_tags.len() > MAX_MEMORY_TAGS {
        return Err(crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Too many memory tags",
        ));
    }
    let mut tags = Vec::with_capacity(raw_tags.len());
    for raw in raw_tags {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || raw.len() > MAX_MEMORY_TAG_BYTES
            || raw
                .chars()
                .any(|character| character.is_control() || is_forbidden_memory_char(character))
        {
            return Err(crate::server::error_response(
                StatusCode::BAD_REQUEST,
                "Invalid memory tag",
            ));
        }
        tags.push(trimmed.to_owned());
    }
    Ok(tags)
}

async fn enforce_managed_write(state: &RuntimeState) -> Result<(), Response> {
    let Some(hermes_home) = state.hermes_home.clone() else {
        return Err(crate::server::error_response(
            StatusCode::CONFLICT,
            "unable to verify managed lock state",
        ));
    };
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        let pinned_env_keys = HashSet::new();
        Ok(check_managed_write_allowed(
            &hermes_home,
            &pinned_env_keys,
            None,
        ))
    })
    .await
    {
        Ok(Ok(())) => Ok(()),
        Ok(Err((status, message))) => Err(crate::server::error_response(status, message)),
        Err(error) => Err(store_failure(&error)),
    }
}

fn store_failure(error: &HermesError) -> Response {
    tracing::warn!(%error, "dashboard storage operation failed");
    let (status, message) = match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            (StatusCode::BAD_REQUEST, "Invalid request")
        }
        HermesError::NotFound(_) => (StatusCode::NOT_FOUND, "Not found"),
        HermesError::Security(_) => (StatusCode::FORBIDDEN, "Forbidden"),
        HermesError::Conflict(_) => (StatusCode::CONFLICT, "Conflict"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "Internal server error"),
    };
    crate::server::error_response(status, message)
}

async fn capabilities() -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "api_version": "v1",
            "endpoints": [
                "/v1/capabilities",
                "/v1/toolsets",
                "/v1/skills",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/responses",
                "/v1/responses/{id}",
                "/api/status",
                "/api/sessions",
                "/api/sessions/{id}",
                "/api/sessions/{id}/messages",
                "/api/sessions/{id}/fork",
                "/api/sessions/{id}/model",
                "/api/sessions/{id}/compact",
                "/api/sessions/{id}/undo",
                "/api/jobs",
                "/api/jobs/{id}",
                "/api/jobs/{id}/runs",
                "/api/jobs/{id}/pause",
                "/api/jobs/{id}/resume",
                "/api/jobs/{id}/run",
                "/api/config",
                "/api/mode",
                "/api/mcp",
                "/api/profiles",
                "/api/memory",
                "/api/memory/search",
                "/api/memory/{scope}/{key}",
                "/api/pairing"
            ],
            "features": {
                "sessions_fork": true,
                "session_model_switch": true,
                "toolsets_api": true,
                "responses_api": true,
                "responses_store": true,
                "memory_api": true,
                "memory_search": true,
                "pairing_status": true,
                "jobs_crud": true,
                "jobs_run": true,
                "config_api": true,
                "managed_lock_guard": true,
                "jobs": true
            }
        })),
    )
        .into_response()
}

async fn list_toolsets(State(state): State<Arc<RuntimeState>>) -> Response {
    let secrets = state.secrets();
    let mut grouped: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (raw_name, raw_tools) in state.agent.toolset_catalog() {
        let name = Redactor::redact_text(&raw_name, secrets);
        let entry = grouped.entry(name).or_default();
        for raw_tool in raw_tools {
            entry.insert(Redactor::redact_text(&raw_tool, secrets));
        }
    }
    let mut total_tools = 0_usize;
    let toolsets: Vec<ToolsetSummary> = grouped
        .into_iter()
        .map(|(name, tools_set)| {
            let tools: Vec<String> = tools_set.into_iter().collect();
            let tool_count = tools.len();
            total_tools = total_tools.saturating_add(tool_count);
            ToolsetSummary {
                name,
                tool_count,
                tools,
            }
        })
        .collect();
    let count = toolsets.len();
    (
        StatusCode::OK,
        Json(ToolsetsResponse {
            toolsets,
            count,
            total_tools,
        }),
    )
        .into_response()
}

fn sanitize_catalog_field(raw: &str, secrets: Option<&SecretScope>, max_chars: usize) -> String {
    let initial = Redactor::redact_text(raw, secrets);
    let stripped: String = initial
        .chars()
        .filter(|character| !character.is_control() && !is_forbidden_memory_char(*character))
        .collect();
    Redactor::redact_text(&stripped, secrets)
        .trim()
        .chars()
        .take(max_chars)
        .collect()
}

async fn list_skills(State(state): State<Arc<RuntimeState>>) -> Response {
    let agent = Arc::clone(&state.agent);
    let entries = match crate::server::run_blocking_storage(&state.storage_permits, move || {
        agent.skills_catalog()
    })
    .await
    {
        Ok(entries) => entries,
        Err(error) => return store_failure(&error),
    };
    let secrets = state.secrets();
    let mut catalog: BTreeMap<String, (String, Option<String>)> = BTreeMap::new();
    for (raw_name, raw_description, raw_category) in entries {
        let name = sanitize_catalog_field(&raw_name, secrets, MAX_SKILL_LABEL_CHARS);
        if name.is_empty() {
            continue;
        }
        let description =
            sanitize_catalog_field(&raw_description, secrets, MAX_SKILL_DESCRIPTION_CHARS);
        let category = raw_category
            .map(|value| sanitize_catalog_field(&value, secrets, MAX_SKILL_LABEL_CHARS))
            .filter(|value| !value.is_empty());
        catalog.entry(name).or_insert((description, category));
    }
    let skills: Vec<SkillSummary> = catalog
        .into_iter()
        .take(MAX_SKILLS_CATALOG)
        .map(|(name, (description, category))| SkillSummary {
            name,
            description,
            category,
        })
        .collect();
    let count = skills.len();
    (StatusCode::OK, Json(SkillsResponse { skills, count })).into_response()
}

/// Switch the agent's active model after verifying that session `id` exists.
///
/// `AIAgent::set_model` mutates the shared agent-level model and `StateStore`
/// has no per-session model update method, so responses report `"scope": "agent"`.
async fn set_session_model(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<SetSessionModelRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let model = match validate_model_name(&request.model) {
        Ok(model) => model,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let lookup_id = session_id.clone();
    let exists = crate::server::run_blocking_storage(&state.storage_permits, move || {
        Ok(store.get_session(&lookup_id)?.is_some())
    })
    .await;
    match exists {
        Ok(true) => {}
        Ok(false) => {
            return crate::server::error_response(StatusCode::NOT_FOUND, "Session not found");
        }
        Err(error) => return store_failure(&error),
    }
    match state.agent.set_model(&model) {
        Ok(()) => (
            StatusCode::OK,
            Json(SetSessionModelResponse {
                session_id: session_id.0,
                model: Redactor::redact_text(&model, state.secrets()),
                scope: "agent",
            }),
        )
            .into_response(),
        Err(HermesError::Validation(_)) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid model name")
        }
        Err(HermesError::Conflict(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Conflict")
        }
        Err(error) => store_failure(&error),
    }
}

async fn deliver_detached_result(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<DeliverDetachedResultRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let Ok(display_kind) = DetachedDisplayKind::parse(&request.display_kind) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid display_kind");
    };
    let delivery = DetachedDeliveryRequest {
        result_key: request.result_key,
        session_id,
        display_kind,
        content: request.content,
        recorded_at: None,
    };
    match state.detached_dispatcher().deliver(delivery).await {
        Ok(DetachedDeliveryOutcome::Recorded {
            message_id,
            payload_sha256,
            truncated,
        }) => (
            StatusCode::CREATED,
            Json(json!({
                "status": "recorded",
                "message_id": message_id,
                "payload_sha256": payload_sha256,
                "truncated": truncated
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::Duplicate { payload_sha256 }) => (
            StatusCode::OK,
            Json(json!({
                "status": "duplicate",
                "payload_sha256": payload_sha256
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::DigestConflict { .. }) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "Detached result key already recorded with different session or payload",
                "code": "digest_conflict",
                "retryable": false
            })),
        )
            .into_response(),
        Ok(DetachedDeliveryOutcome::DeferredActiveTurn) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "Session has an active turn; retry detached delivery later",
                "code": "active_turn",
                "retryable": true
            })),
        )
            .into_response(),
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        Err(HermesError::Validation(message)) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, message)
        }
        Err(error) => {
            tracing::warn!(%error, "detached dashboard delivery failed");
            crate::server::error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            )
        }
    }
}

async fn prepare_session_action(
    state: &RuntimeState,
    id: &str,
) -> Result<(SessionId, tokio::sync::OwnedSemaphorePermit), Response> {
    if crate::server::shutdown_requested(state.shutdown.as_ref()) {
        return Err(crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Gateway is shutting down",
        ));
    }
    let session_id = parse_session_id(id)?;
    enforce_managed_write(state).await?;
    let Ok(turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return Err(crate::server::error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many concurrent turns",
        ));
    };
    let store = Arc::clone(&state.store);
    let lookup_id = session_id.clone();
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        Ok(store.get_session(&lookup_id)?.is_some())
    })
    .await
    {
        Ok(true) => Ok((session_id, turn_permit)),
        Ok(false) => Err(crate::server::error_response(
            StatusCode::NOT_FOUND,
            "Session not found",
        )),
        Err(error) => Err(store_failure(&error)),
    }
}

async fn compact_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (session_id, _turn_permit) = match prepare_session_action(&state, &id).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    let (_cancel_tx, cancel_rx) = if let Some(shutdown) = state.shutdown.as_ref() {
        (None, shutdown.clone())
    } else {
        let (tx, rx) = tokio::sync::watch::channel(false);
        (Some(tx), rx)
    };
    match state.agent.compact_session(&session_id, cancel_rx).await {
        Ok(summary) => (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id.0,
                "compressed": summary.compressed,
                "before_messages": summary.before_messages,
                "after_messages": summary.after_messages,
            })),
        )
            .into_response(),
        Err(HermesError::Conflict(_)) => crate::server::error_response(
            StatusCode::CONFLICT,
            "Session is busy or changed concurrently",
        ),
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        Err(HermesError::Validation(_)) => crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Session compaction is unavailable",
        ),
        Err(HermesError::Cancelled(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Session compaction cancelled")
        }
        Err(other) => store_failure(&other),
    }
}

async fn undo_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (session_id, _turn_permit) = match prepare_session_action(&state, &id).await {
        Ok(ready) => ready,
        Err(response) => return response,
    };
    match state.agent.rollback_latest_checkpoint(&session_id).await {
        Ok(Some(turn)) => (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id.0,
                "restored": true,
                "turn": turn,
            })),
        )
            .into_response(),
        Ok(None) => (
            StatusCode::OK,
            Json(json!({
                "session_id": session_id.0,
                "restored": false,
                "turn": null,
            })),
        )
            .into_response(),
        Err(HermesError::Conflict(_)) => {
            crate::server::error_response(StatusCode::CONFLICT, "Session is busy")
        }
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Checkpoint or session not found")
        }
        Err(HermesError::Validation(_)) => crate::server::error_response(
            StatusCode::BAD_REQUEST,
            "Checkpoint rollback is unavailable",
        ),
        Err(other) => store_failure(&other),
    }
}

async fn api_status(State(state): State<Arc<RuntimeState>>) -> Response {
    let store = Arc::clone(&state.store);
    let counts = crate::server::run_blocking_storage(&state.storage_permits, move || {
        let session_count = store.count_sessions()?;
        let job_count = store.list_cron_jobs()?.len();
        Ok((session_count, job_count))
    })
    .await;
    match counts {
        Ok((session_count, job_count)) => (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "version": env!("CARGO_PKG_VERSION"),
                "session_count": session_count,
                "job_count": job_count
            })),
        )
            .into_response(),
        Err(error) => store_failure(&error),
    }
}

async fn get_config(State(state): State<Arc<RuntimeState>>) -> Response {
    let managed_locked = managed_lock_state(&state).await;
    (
        StatusCode::OK,
        Json(json!({
            "bind": &state.config.bind,
            "port": state.config.port,
            "enable_openai_api": state.config.enable_openai_api,
            "allow_from_count": state.config.allow_from.len(),
            "allow_admin_from_count": state.config.allow_admin_from.len(),
            "whatsapp_configured": state.config.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": state.config.msgraph_tenant_id.is_some(),
            "memory_enabled": state.store.memory_enabled(),
            "memory_max_entries": state.store.memory_max_entries(),
            "cron_max_concurrency": state.cron.max_concurrency(),
            "cron_job_timeout_secs": state.cron.job_timeout().as_secs(),
            "managed_locked": managed_locked
        })),
    )
        .into_response()
}

async fn get_mode(State(state): State<Arc<RuntimeState>>) -> Response {
    let configured = state.agent.plan_mode_configured();
    let enabled = state.agent.plan_mode_enabled();
    let mode = if enabled { "plan" } else { "standard" };
    let available_modes = if configured {
        vec!["standard", "plan"]
    } else {
        vec!["standard"]
    };
    (
        StatusCode::OK,
        Json(ModeResponse {
            mode,
            configured,
            available_modes,
            scope: "agent",
        }),
    )
        .into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirProbe {
    Dir,
    Missing,
    Symlink,
    NotDir,
}

fn probe_dir_nofollow(path: &Path, label: &str) -> HermesResult<DirProbe> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Ok(DirProbe::Symlink),
        Ok(meta) if meta.is_dir() => Ok(DirProbe::Dir),
        Ok(_) => Ok(DirProbe::NotDir),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(DirProbe::Missing),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect {label}: {}", error.kind()),
        ))),
    }
}

fn sanitize_config_load_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Security(_) => HermesError::Security("refusing unsafe config file".to_owned()),
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            HermesError::Validation("invalid config file".to_owned())
        }
        HermesError::NotFound(_) => HermesError::NotFound("config file not found".to_owned()),
        HermesError::Conflict(_) => HermesError::Conflict("config conflict".to_owned()),
        HermesError::Io(io) => HermesError::Io(std::io::Error::new(
            io.kind(),
            format!("read config file: {}", io.kind()),
        )),
        _ => HermesError::Config("failed to load config file".to_owned()),
    }
}

fn load_config_for_mcp(hermes_home: &Path) -> HermesResult<Option<HermesConfig>> {
    match probe_dir_nofollow(hermes_home, "hermes home directory")? {
        DirProbe::Dir => {}
        DirProbe::Missing => return Ok(None),
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink hermes home directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Security(
                "refusing non-directory hermes home path".to_owned(),
            ));
        }
    }
    let config_path = hermes_home.join("config.yaml");
    match std::fs::symlink_metadata(&config_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HermesError::Security(
                "refusing symlink config file".to_owned(),
            ));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(HermesError::Security(
                "refusing non-regular config file".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("inspect config file: {}", error.kind()),
            )));
        }
    }
    HermesConfig::load(&config_path)
        .map(Some)
        .map_err(|error| sanitize_config_load_error(&error))
}

async fn list_mcp(State(state): State<Arc<RuntimeState>>) -> Response {
    let Some(hermes_home) = state.hermes_home.clone() else {
        return (
            StatusCode::OK,
            Json(McpListResponse {
                count: 0,
                total_count: 0,
                truncated: false,
                configured: false,
                servers: Vec::new(),
            }),
        )
            .into_response();
    };
    let loaded = match crate::server::run_blocking_storage(&state.storage_permits, move || {
        load_config_for_mcp(&hermes_home)
    })
    .await
    {
        Ok(config) => config,
        Err(error) => return store_failure(&error),
    };
    let Some(config) = loaded else {
        return (
            StatusCode::OK,
            Json(McpListResponse {
                count: 0,
                total_count: 0,
                truncated: false,
                configured: false,
                servers: Vec::new(),
            }),
        )
            .into_response();
    };
    let secrets = state.secrets();
    let total_count = config.mcp_servers.len();
    let truncated = total_count > MAX_MCP_LIST_ENTRIES;
    let servers: Vec<McpServerSummary> = config
        .mcp_servers
        .iter()
        .take(MAX_MCP_LIST_ENTRIES)
        .map(|(raw_name, server)| McpServerSummary {
            name: sanitize_catalog_field(raw_name, secrets, MAX_SKILL_LABEL_CHARS),
            transport: sanitize_catalog_field(&server.transport, secrets, MAX_SKILL_LABEL_CHARS),
            enabled: server.enabled,
            has_command: server.command.is_some(),
            argument_count: server.args.len(),
            has_endpoint: server.url.is_some(),
            pinned_tool_count: server.pinned_tool_hashes.len(),
            require_pinned_tools: server.require_pinned_tools,
            allow_private: server.allow_private,
        })
        .collect();
    let count = servers.len();
    (
        StatusCode::OK,
        Json(McpListResponse {
            count,
            total_count,
            truncated,
            configured: true,
            servers,
        }),
    )
        .into_response()
}

fn resolve_profile_base(hermes_home: &Path) -> (PathBuf, String) {
    if let (Some(raw_name), Some(profiles_dir)) = (
        hermes_home.file_name().and_then(|name| name.to_str()),
        hermes_home.parent(),
    ) && profiles_dir.file_name().and_then(|name| name.to_str()) == Some("profiles")
        && let Some(base_dir) = profiles_dir.parent()
        && !base_dir.as_os_str().is_empty()
        && raw_name != DEFAULT_PROFILE
        && validate_profile_name(raw_name).is_ok()
    {
        return (base_dir.to_path_buf(), raw_name.to_owned());
    }
    (hermes_home.to_path_buf(), DEFAULT_PROFILE.to_owned())
}

fn insert_bounded_profile_name(
    names: &mut BTreeSet<String>,
    candidate: String,
    limit: usize,
    truncated: &mut bool,
) {
    if names.contains(&candidate) {
        return;
    }
    if names.len() < limit {
        names.insert(candidate);
        return;
    }
    *truncated = true;
    if names.last().is_some_and(|largest| candidate < *largest) {
        let _ = names.pop_last();
        names.insert(candidate);
    }
}

fn read_profiles_for_home(hermes_home: &Path, limit: usize) -> HermesResult<ProfilesResponse> {
    let (base_dir, active) = resolve_profile_base(hermes_home);
    match probe_dir_nofollow(&base_dir, "profile root directory")? {
        DirProbe::Dir => {}
        DirProbe::Missing => {
            return Ok(ProfilesResponse {
                count: 0,
                active: Some(active),
                truncated: false,
                profiles: Vec::new(),
            });
        }
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profile directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profile root must be a directory".to_owned(),
            ));
        }
    }
    let mut names = BTreeSet::new();
    let mut truncated = false;
    insert_bounded_profile_name(
        &mut names,
        DEFAULT_PROFILE.to_owned(),
        limit,
        &mut truncated,
    );
    let profiles_dir = base_dir.join("profiles");
    match probe_dir_nofollow(&profiles_dir, "profiles directory")? {
        DirProbe::Dir => {
            if hermes_home != base_dir
                && probe_dir_nofollow(hermes_home, "hermes home directory")? == DirProbe::Symlink
            {
                return Err(HermesError::Security(
                    "refusing symlink hermes home directory".to_owned(),
                ));
            }
            let reader = std::fs::read_dir(&profiles_dir).map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("read profiles directory: {}", error.kind()),
                ))
            })?;
            for (scanned, entry) in reader.enumerate() {
                if scanned >= MAX_PROFILE_SCAN_ENTRIES {
                    truncated = true;
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                let raw_name = entry.file_name();
                let Some(name_str) = raw_name.to_str() else {
                    continue;
                };
                if validate_profile_name(name_str).is_err() {
                    continue;
                }
                if probe_dir_nofollow(&entry.path(), "profile entry")? != DirProbe::Dir {
                    continue;
                }
                insert_bounded_profile_name(&mut names, name_str.to_owned(), limit, &mut truncated);
            }
        }
        DirProbe::Missing => {}
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profiles directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profiles path must be a directory".to_owned(),
            ));
        }
    }
    let profiles: Vec<ProfileSummary> = names
        .into_iter()
        .map(|name| ProfileSummary {
            active: name == active,
            name,
        })
        .collect();
    let count = profiles.len();
    Ok(ProfilesResponse {
        count,
        active: Some(active),
        truncated,
        profiles,
    })
}

async fn list_profiles(State(state): State<Arc<RuntimeState>>) -> Response {
    let Some(hermes_home) = state.hermes_home.clone() else {
        return (
            StatusCode::OK,
            Json(ProfilesResponse {
                count: 0,
                active: None,
                truncated: false,
                profiles: Vec::new(),
            }),
        )
            .into_response();
    };
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        read_profiles_for_home(&hermes_home, MAX_PROFILE_LIST_ENTRIES)
    })
    .await
    {
        Ok(response) => (StatusCode::OK, Json(response)).into_response(),
        Err(error) => store_failure(&error),
    }
}

async fn managed_lock_state(state: &RuntimeState) -> bool {
    let Some(hermes_home) = state.hermes_home.clone() else {
        return true;
    };
    match crate::server::run_blocking_storage(&state.storage_permits, move || {
        let pinned_env_keys = HashSet::new();
        Ok(check_managed_write_allowed(&hermes_home, &pinned_env_keys, None).is_err())
    })
    .await
    {
        Ok(locked) => locked,
        Err(error) => {
            tracing::warn!(%error, "unable to determine managed lock state");
            true
        }
    }
}

async fn list_sessions(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<LimitQuery>,
) -> Response {
    let limit = match parse_limit(&query, DEFAULT_SESSION_LIMIT, MAX_SESSION_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let sessions = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.list_sessions(limit, 0)
    })
    .await;
    match sessions {
        Ok(sessions) => Json(SessionsResponse { sessions }).into_response(),
        Err(error) => store_failure(&error),
    }
}

async fn get_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let session = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.get_session(&session_id)
    })
    .await;
    match session {
        Ok(Some(session)) => Json(json!({ "session": session })).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error),
    }
}

async fn delete_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let store = Arc::clone(&state.store);
    let deleted = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.delete_session(&session_id)
    })
    .await;
    match deleted {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error),
    }
}

async fn session_messages(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<LimitQuery>,
) -> Response {
    let session_id = match parse_session_id(&id) {
        Ok(session_id) => session_id,
        Err(response) => return response,
    };
    let limit = match parse_limit(&query, DEFAULT_MESSAGE_LIMIT, MAX_MESSAGE_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let messages = crate::server::run_blocking_storage(&state.storage_permits, move || {
        load_session_messages_page(&store, &session_id, limit)
    })
    .await;
    match messages {
        Ok(Some(messages)) => Json(MessagesResponse { messages }).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Session not found"),
        Err(error) => store_failure(&error),
    }
}

fn load_session_messages_page(
    store: &StateStore,
    session_id: &SessionId,
    limit: usize,
) -> hermes_core::HermesResult<Option<Vec<Message>>> {
    if store.get_session(session_id)?.is_none() {
        return Ok(None);
    }
    let page = store.load_messages_page_bounded(
        session_id,
        None,
        0,
        limit,
        crate::server::SESSION_HISTORY_MAX_BYTES,
    )?;
    Ok(Some(page.messages))
}

async fn fork_session(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    body: Bytes,
) -> Response {
    let source_id = match parse_session_id(&id) {
        Ok(source_id) => source_id,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let title = if body.is_empty() {
        None
    } else {
        match serde_json::from_slice::<ForkRequest>(&body) {
            Ok(request) => request.title,
            Err(_) => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid JSON request body",
                );
            }
        }
    };
    let agent = Arc::clone(&state.agent);
    let store = Arc::clone(&state.store);
    let forked = crate::server::run_blocking_storage(&state.storage_permits, move || {
        agent.fork_session(store.as_ref(), &source_id, title.as_deref())
    })
    .await;
    match forked {
        Ok(session) => (StatusCode::CREATED, Json(json!({ "session": session }))).into_response(),
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Session not found")
        }
        Err(error) => store_failure(&error),
    }
}

async fn list_jobs(State(state): State<Arc<RuntimeState>>) -> Response {
    let store = Arc::clone(&state.store);
    let jobs =
        crate::server::run_blocking_storage(&state.storage_permits, move || store.list_cron_jobs())
            .await;
    match jobs {
        Ok(jobs) => Json(JobsResponse { jobs }).into_response(),
        Err(error) => store_failure(&error),
    }
}

async fn create_job(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<CreateJobRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let CreateJobRequest {
        name,
        schedule,
        prompt,
        platform,
        target,
    } = request;
    let platform = platform.unwrap_or_else(|| "cli".to_owned());
    let cron = Arc::clone(&state.cron);
    let created = crate::server::run_blocking_storage(&state.storage_permits, move || {
        cron.create_job(&name, &schedule, &prompt, &platform, target)
    })
    .await;
    match created {
        Ok(job) => (StatusCode::CREATED, Json(JobResponse { job })).into_response(),
        Err(error) => store_failure(&error),
    }
}

async fn delete_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let cron = Arc::clone(&state.cron);
    let deleted =
        crate::server::run_blocking_storage(&state.storage_permits, move || cron.delete_job(&id))
            .await;
    match deleted {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => crate::server::error_response(StatusCode::NOT_FOUND, "Job not found"),
        Err(error) => store_failure(&error),
    }
}

async fn job_runs(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
    Query(query): Query<LimitQuery>,
) -> Response {
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    let limit = match parse_limit(&query, DEFAULT_JOB_RUN_LIMIT, MAX_JOB_RUN_LIMIT) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let runs = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if store.get_cron_job(&id)?.is_none() {
            return Ok(None);
        }
        store.list_cron_runs(&id, limit).map(Some)
    })
    .await;
    match runs {
        Ok(Some(runs)) => Json(JobRunsResponse { runs }).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Job not found"),
        Err(error) => store_failure(&error),
    }
}

async fn list_memory(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<MemoryQuery>,
) -> Response {
    let scope = match query.scope.as_deref() {
        Some(raw) => match parse_memory_scope(raw) {
            Some(scope) => Some(scope),
            None => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid memory scope",
                );
            }
        },
        None => None,
    };
    let limit = match parse_limit_value(
        query.limit.as_deref(),
        DEFAULT_MEMORY_LIMIT,
        MAX_MEMORY_LIMIT,
    ) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let memories = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        store
            .list_memory_bounded(scope, limit, crate::server::SESSION_HISTORY_MAX_BYTES)
            .map(Some)
    })
    .await;
    match memories {
        Ok(Some(memories)) => Json(MemoryListResponse { memories }).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error),
    }
}

async fn search_memory(
    State(state): State<Arc<RuntimeState>>,
    Query(query): Query<MemorySearchQuery>,
) -> Response {
    let Some(raw_query) = query.q.as_deref() else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid search query");
    };
    let search_query = match validate_memory_search_query(raw_query) {
        Ok(search_query) => search_query,
        Err(response) => return response,
    };
    let scope = match query.scope.as_deref() {
        Some(raw) => match parse_memory_scope(raw) {
            Some(scope) => Some(scope),
            None => {
                return crate::server::error_response(
                    StatusCode::BAD_REQUEST,
                    "Invalid memory scope",
                );
            }
        },
        None => None,
    };
    let limit = match parse_limit_value(
        query.limit.as_deref(),
        DEFAULT_MEMORY_LIMIT,
        MAX_MEMORY_LIMIT,
    ) {
        Ok(limit) => limit,
        Err(response) => return response,
    };
    let fetch_limit = if scope.is_some() {
        MAX_MEMORY_LIMIT
    } else {
        limit
    };
    let store = Arc::clone(&state.store);
    let entries = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        let mut entries = store.search_memory(&search_query, fetch_limit)?;
        if let Some(scope) = scope {
            entries.retain(|entry| entry.scope == scope);
        }
        entries.truncate(limit);
        let mut bounded = Vec::new();
        let mut used_bytes = 0_usize;
        for entry in entries {
            let entry_bytes = approx_memory_bytes(&entry);
            if used_bytes.saturating_add(entry_bytes) > crate::server::SESSION_HISTORY_MAX_BYTES {
                break;
            }
            used_bytes = used_bytes.saturating_add(entry_bytes);
            bounded.push(entry);
        }
        Ok(Some(bounded))
    })
    .await;
    match entries {
        Ok(Some(entries)) => {
            let count = entries.len();
            Json(MemorySearchResponse { entries, count }).into_response()
        }
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error),
    }
}

async fn upsert_memory(State(state): State<Arc<RuntimeState>>, body: Bytes) -> Response {
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let Ok(request) = serde_json::from_slice::<UpsertMemoryRequest>(&body) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    let UpsertMemoryRequest {
        scope: raw_scope,
        key: raw_key,
        content,
        tags,
    } = request;
    let Some(scope) = parse_memory_scope(&raw_scope) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory scope");
    };
    let key = match validate_memory_key(&raw_key) {
        Ok(key) => key,
        Err(response) => return response,
    };
    if content.len() > MAX_MEMORY_CONTENT_BYTES
        || content.chars().any(|character| {
            (character.is_control() && character != '\n' && character != '\t')
                || is_forbidden_memory_char(character)
        })
    {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory content");
    }
    let tags = match validate_memory_tags(tags.unwrap_or_default()) {
        Ok(tags) => tags,
        Err(response) => return response,
    };
    let store = Arc::clone(&state.store);
    let saved = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        store
            .upsert_memory_bounded(scope, &key, &content, &tags, store.memory_max_entries())
            .map(Some)
    })
    .await;
    match saved {
        Ok(Some(memory)) => Json(MemoryResponse { memory }).into_response(),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error),
    }
}

async fn delete_memory(
    State(state): State<Arc<RuntimeState>>,
    AxumPath((raw_scope, raw_key)): AxumPath<(String, String)>,
) -> Response {
    let Some(scope) = parse_memory_scope(&raw_scope) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid memory scope");
    };
    let key = match validate_memory_key(&raw_key) {
        Ok(key) => key,
        Err(response) => return response,
    };
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let store = Arc::clone(&state.store);
    let deleted = crate::server::run_blocking_storage(&state.storage_permits, move || {
        if !store.memory_enabled() {
            return Ok(None);
        }
        store.delete_memory(scope, &key).map(Some)
    })
    .await;
    match deleted {
        Ok(Some(true)) => StatusCode::NO_CONTENT.into_response(),
        Ok(Some(false)) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory not found"),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Memory is disabled"),
        Err(error) => store_failure(&error),
    }
}

async fn pairing_status(State(state): State<Arc<RuntimeState>>) -> Response {
    (StatusCode::OK, Json(pairing_summary(&state))).into_response()
}

fn pairing_summary(state: &RuntimeState) -> PairingStatusResponse {
    let guard = match state.pairing.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    PairingStatusResponse {
        tracked_senders: guard.tracked_sender_count(),
        locked: guard.is_locked(),
    }
}

async fn pause_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_job_enabled(state, id, false).await
}

async fn resume_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    set_job_enabled(state, id, true).await
}

async fn set_job_enabled(state: Arc<RuntimeState>, id: String, enabled: bool) -> Response {
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let cron = Arc::clone(&state.cron);
    let updated = crate::server::run_blocking_storage(&state.storage_permits, move || {
        cron.set_enabled(&id, enabled)
    })
    .await;
    match updated {
        Ok(job) => (
            StatusCode::OK,
            Json(json!({ "id": job.id, "enabled": job.enabled })),
        )
            .into_response(),
        Err(HermesError::NotFound(_)) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Job not found")
        }
        Err(error) => store_failure(&error),
    }
}

async fn run_job(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if let Err(response) = validate_job_id(&id) {
        return response;
    }
    if let Err(response) = enforce_managed_write(&state).await {
        return response;
    }
    let Ok(_turn_permit) = Arc::clone(&state.turn_permits).try_acquire_owned() else {
        return crate::server::error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "Too many concurrent requests",
        );
    };
    run_job_now_response(state.cron.as_ref(), &id, state.secrets()).await
}

async fn run_job_now_response(
    cron: &hermes_cron::CronScheduler,
    id: &str,
    secrets: Option<&SecretScope>,
) -> Response {
    match cron.run_now(id).await {
        Ok(record) => {
            let CronRunRecord {
                id: run_id,
                job_id,
                started_at,
                finished_at,
                status,
                summary,
            } = record;
            let summary = Redactor::redact_text(&summary, secrets);
            (
                StatusCode::OK,
                Json(json!({
                    "run": {
                        "id": run_id,
                        "job_id": job_id,
                        "started_at": started_at,
                        "finished_at": finished_at,
                        "status": status,
                        "summary": summary
                    }
                })),
            )
                .into_response()
        }
        Err(error) => job_run_failure(&error),
    }
}

fn job_run_failure(error: &HermesError) -> Response {
    tracing::warn!(%error, "dashboard manual cron run failed");
    match error {
        HermesError::NotFound(_) => {
            crate::server::error_response(StatusCode::NOT_FOUND, "Job not found")
        }
        HermesError::Validation(_) => {
            crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid request")
        }
        HermesError::Tool(_) => crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Cron scheduler executor is unavailable",
        ),
        HermesError::Conflict(_) => crate::server::error_response(StatusCode::CONFLICT, "Conflict"),
        HermesError::Timeout(_) => crate::server::error_response(
            StatusCode::GATEWAY_TIMEOUT,
            "Cron job execution timed out",
        ),
        _ => store_failure(error),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, RwLock};

    use async_trait::async_trait;
    use axum::Router;
    use axum::extract::Path as AxumPath;
    use axum::http::StatusCode;
    use axum::routing::post;
    use hermes_core::{
        GatewayConfig, HermesResult, Message, SecretScope, SessionId, SessionMetadata, TokenUsage,
    };
    use hermes_cron::{CronScheduler, JobDispatchResult, JobExecutor, JobFuture, MissedRunPolicy};
    use hermes_security::PairingGate;
    use hermes_storage::{CronJobRecord, StateStore};
    use serde_json::{Value, json};
    use tempfile::{TempDir, tempdir};
    use time::{Duration, OffsetDateTime};
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        CompactSummary, EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
        build_router_for_test_with_options,
    };

    struct DashboardAgent;

    #[async_trait]
    impl GatewayAgent for DashboardAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: TokenUsage::default(),
            })
        }
    }

    fn test_session() -> SessionMetadata {
        let now = OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId("dashboard-source".to_owned()),
            title: "Dashboard source".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        }
    }

    fn test_job() -> CronJobRecord {
        let now = OffsetDateTime::now_utc();
        CronJobRecord {
            id: "dashboard-job".to_owned(),
            name: "Dashboard job".to_owned(),
            schedule: "0 8 * * *".to_owned(),
            prompt: "Run the dashboard test job".to_owned(),
            platform: "cli".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(now + Duration::hours(1)),
            last_run_at: None,
            last_status: None,
            created_at: now,
        }
    }

    struct SecretSummaryExecutor {
        secret: String,
    }

    impl JobExecutor for SecretSummaryExecutor {
        fn execute(&self, _job: CronJobRecord) -> JobFuture<'_> {
            let summary = format!("completed with token {}", self.secret);
            Box::pin(async move { Ok(JobDispatchResult { ok: true, summary }) })
        }
    }

    #[test]
    fn managed_guard_missing_regular_symlink_and_pinned_keys() {
        let directory = tempdir().unwrap();
        let empty = HashSet::new();
        assert_eq!(
            check_managed_write_allowed(directory.path(), &empty, None),
            Ok(())
        );

        std::fs::write(directory.path().join(".managed"), b"managed").unwrap();
        assert_eq!(
            check_managed_write_allowed(directory.path(), &empty, None),
            Err((
                StatusCode::CONFLICT,
                "installation is managed; write refused"
            ))
        );
        std::fs::remove_file(directory.path().join(".managed")).unwrap();

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                directory.path().join("missing-target"),
                directory.path().join(".managed"),
            )
            .unwrap();
            assert_eq!(
                check_managed_write_allowed(directory.path(), &empty, None),
                Err((
                    StatusCode::CONFLICT,
                    "installation is managed; write refused"
                ))
            );
            std::fs::remove_file(directory.path().join(".managed")).unwrap();
        }

        let pinned = HashSet::from(["HERMES_PINNED_KEY".to_owned()]);
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("HERMES_PINNED_KEY")),
            Err((
                StatusCode::CONFLICT,
                "environment key is pinned; write refused"
            ))
        );
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("   ")),
            Err((StatusCode::BAD_REQUEST, "environment key must not be empty"))
        );
        assert_eq!(
            check_managed_write_allowed(directory.path(), &pinned, Some("HERMES_OTHER_KEY")),
            Ok(())
        );
    }

    #[test]
    fn detached_dashboard_request_debug_reports_content_length_without_content() {
        let secret = "opaque-dashboard-debug-557";
        let request = DeliverDetachedResultRequest {
            result_key: "dashboard-debug-key".to_owned(),
            display_kind: "hidden".to_owned(),
            content: format!("prefix {secret} suffix"),
        };

        let rendered = format!("{request:?}");
        assert!(rendered.contains("content_len"));
        assert!(!rendered.contains(secret));
    }

    struct DashboardFixture {
        base: String,
        session: SessionMetadata,
        home: TempDir,
        store: Arc<StateStore>,
        pairing: Arc<Mutex<PairingGate>>,
        server: JoinHandle<()>,
    }

    impl Drop for DashboardFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    async fn dashboard_fixture_with_options(
        bearer_token: Option<&str>,
        attach_home: bool,
    ) -> DashboardFixture {
        dashboard_fixture_with_config(bearer_token, None, attach_home, GatewayConfig::default())
            .await
    }

    async fn dashboard_fixture_with_config(
        bearer_token: Option<&str>,
        webhook_secret: Option<&str>,
        attach_home: bool,
        config: GatewayConfig,
    ) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("dashboard message"))
            .unwrap();
        store.upsert_cron_job(&test_job()).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        let (router, _, _) = build_router_for_test_with_options(
            Arc::new(DashboardAgent),
            Arc::clone(&pairing),
            TestRouterOptions {
                bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
                webhook_secret: webhook_secret.map(|secret| Zeroizing::new(secret.to_owned())),
                store: Some(Arc::clone(&store)),
                hermes_home: attach_home.then(|| home.path().to_path_buf()),
                config,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        DashboardFixture {
            base: format!("http://{address}"),
            session,
            home,
            store,
            pairing,
            server,
        }
    }

    async fn dashboard_fixture() -> DashboardFixture {
        dashboard_fixture_with_options(Some("dashboard-token"), true).await
    }

    async fn spawn_router(router: Router) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{address}"), server)
    }

    #[tokio::test]
    async fn dashboard_read_routes_require_auth_and_return_bounded_payloads() {
        let fixture = dashboard_fixture().await;
        let client = test_client();
        let unauthorized = client
            .get(format!("{}/api/sessions", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauthorized.status(), StatusCode::UNAUTHORIZED);

        let capabilities: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(capabilities["api_version"], "v1");
        assert!(capabilities["features"]["sessions_fork"].as_bool().unwrap());
        assert!(capabilities["features"]["responses_api"].as_bool().unwrap());
        assert!(capabilities["features"]["memory_api"].as_bool().unwrap());
        assert!(
            capabilities["features"]["pairing_status"]
                .as_bool()
                .unwrap()
        );
        assert!(capabilities["features"]["jobs_crud"].as_bool().unwrap());

        let status: Value = client
            .get(format!("{}/api/status", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["status"], "ok");
        assert_eq!(status["session_count"], 1);
        assert_eq!(status["job_count"], 1);

        let sessions: Value = client
            .get(format!("{}/api/sessions?limit=1", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(sessions["sessions"].as_array().unwrap().len(), 1);

        let detail = client
            .get(format!(
                "{}/api/sessions/{}",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(detail.status(), StatusCode::OK);

        let messages: Value = client
            .get(format!(
                "{}/api/sessions/{}/messages",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(messages["messages"].as_array().unwrap().len(), 1);

        let jobs: Value = client
            .get(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(jobs["jobs"].as_array().unwrap().len(), 1);

        assert_eq!(
            client
                .get(format!("{}/api/sessions/unknown-session", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn dashboard_mutations_fork_delete_jobs_and_managed_lock() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let fork_response = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": "Dashboard fork" }))
            .send()
            .await
            .unwrap();
        assert_eq!(fork_response.status(), StatusCode::CREATED);
        let fork: Value = fork_response.json().await.unwrap();
        assert_eq!(fork["session"]["title"], "Dashboard fork");
        assert!(fork["session"]["parent_session_id"].is_null());
        let fork_id = fork["session"]["id"].as_str().unwrap().to_owned();

        // Empty-body POST still works when Content-Type: application/json is supplied.
        let empty_fork = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(empty_fork.status(), StatusCode::CREATED);

        let deleted = client
            .delete(format!("{}/api/sessions/{fork_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let missing = client
            .get(format!("{}/api/sessions/{fork_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        let paused: Value = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!paused["enabled"].as_bool().unwrap());
        // Pausing an already-paused job succeeds idempotently.
        let paused_again: Value = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(!paused_again["enabled"].as_bool().unwrap());

        let resumed: Value = client
            .post(format!("{}/api/jobs/dashboard-job/resume", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(resumed["enabled"].as_bool().unwrap());
        // Resuming an already-enabled job succeeds idempotently.
        let resumed_again: Value = client
            .post(format!("{}/api/jobs/dashboard-job/resume", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(resumed_again["enabled"].as_bool().unwrap());

        let unknown_job = client
            .post(format!("{}/api/jobs/unknown-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(unknown_job.status(), StatusCode::NOT_FOUND);

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed_fork = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                fixture.base, fixture.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "title": "Blocked" }))
            .send()
            .await
            .unwrap();
        assert_eq!(managed_fork.status(), StatusCode::CONFLICT);
        let managed_pause = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(managed_pause.status(), StatusCode::CONFLICT);

        // Missing hermes_home fails closed with 409 Conflict instead of reading ambient home.
        let no_home = dashboard_fixture_with_options(Some("dashboard-token"), false).await;
        let blocked = client
            .post(format!(
                "{}/api/sessions/{}/fork",
                no_home.base, no_home.session.id
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(blocked.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_enforces_origin_csrf_and_json_content_type() {
        // Exercise unauthenticated loopback mode where CSRF guards are the primary barrier.
        let fixture = dashboard_fixture_with_options(None, true).await;
        let client = test_client();

        let cross_origin_get = client
            .get(format!("{}/api/sessions", fixture.base))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_get.status(), StatusCode::FORBIDDEN);

        let cross_origin_post = client
            .post(format!("{}/api/jobs/dashboard-job/pause", fixture.base))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_post.status(), StatusCode::FORBIDDEN);

        let cross_origin_delete = client
            .delete(format!(
                "{}/api/sessions/{}",
                fixture.base, fixture.session.id
            ))
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .send()
            .await
            .unwrap();
        assert_eq!(cross_origin_delete.status(), StatusCode::FORBIDDEN);

        for url in [
            format!("{}/api/sessions/{}/fork", fixture.base, fixture.session.id),
            format!("{}/api/jobs/dashboard-job/pause", fixture.base),
            format!("{}/api/jobs/dashboard-job/resume", fixture.base),
        ] {
            let missing_ct = client.post(&url).send().await.unwrap();
            assert_eq!(missing_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

            let text_ct = client
                .post(&url)
                .header(axum::http::header::CONTENT_TYPE, "text/plain")
                .body("ignored")
                .send()
                .await
                .unwrap();
            assert_eq!(text_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        }

        // Preserve parse_limit error message instead of discarding it.
        let bad_limit = client
            .get(format!("{}/api/sessions?limit=notanumber", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_limit.status(), StatusCode::BAD_REQUEST);
        let body: Value = bad_limit.json().await.unwrap();
        assert!(body.to_string().contains("limit must be an integer"));
    }

    #[tokio::test]
    async fn dashboard_jobs_create_runs_delete_round_trip() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let created = client
            .post(format!("{}/api/jobs", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "name": "API job",
                "schedule": "0 8 * * *",
                "prompt": "Run the API job"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::CREATED);
        let created: Value = created.json().await.unwrap();
        assert_eq!(created["job"]["name"], "API job");
        assert_eq!(created["job"]["platform"], "cli");
        let job_id = created["job"]["id"].as_str().unwrap().to_owned();
        assert!(fixture.store.get_cron_job(&job_id).unwrap().is_some());

        let runs: Value = client
            .get(format!("{}/api/jobs/{job_id}/runs?limit=5", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(runs["runs"].as_array().unwrap().len(), 0);

        let deleted = client
            .delete(format!("{}/api/jobs/{job_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let missing = client
            .get(format!("{}/api/jobs/{job_id}/runs", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let missing_delete = client
            .delete(format!("{}/api/jobs/{job_id}", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing_delete.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn dashboard_memory_crud_enforces_json_and_managed_lock() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let saved = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "note",
                "content": "hello memory",
                "tags": ["test"]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(saved.status(), StatusCode::OK);
        let saved: Value = saved.json().await.unwrap();
        assert_eq!(saved["memory"]["scope"], "user");
        assert_eq!(saved["memory"]["key"], "note");

        let listed: Value = client
            .get(format!("{}/api/memory?scope=user&limit=10", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(listed["memories"].as_array().unwrap().len(), 1);
        assert_eq!(listed["memories"][0]["content"], "hello memory");

        let deleted = client
            .delete(format!("{}/api/memory/user/note", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
        let empty: Value = client
            .get(format!("{}/api/memory?scope=user", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(empty["memories"].as_array().unwrap().len(), 0);

        let missing_ct = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .body("{}")
            .send()
            .await
            .unwrap();
        assert_eq!(missing_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "blocked",
                "content": "blocked"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(managed.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_pairing_returns_counts_without_codes() {
        let fixture = dashboard_fixture().await;
        let code = {
            let mut pairing = fixture.pairing.lock().unwrap();
            pairing.issue_code().unwrap()
        };
        let client = test_client();
        let status: Value = client
            .get(format!("{}/api/pairing", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["tracked_senders"], 0);
        assert!(!status["locked"].as_bool().unwrap());
        let object = status.as_object().unwrap();
        assert_eq!(object.len(), 2);
        assert!(object.get("code").is_none());
        assert!(!status.to_string().contains(code.as_str()));
    }

    #[tokio::test]
    async fn dashboard_memory_respects_policy_bounds_and_validation() {
        let fixture = dashboard_fixture().await;
        fixture.store.set_memory_policy(true, 1);
        let client = test_client();

        let created = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": " first ",
                "content": "initial",
                "tags": [" alpha "]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(created.status(), StatusCode::OK);
        let created_body: Value = created.json().await.unwrap();
        assert_eq!(created_body["memory"]["key"], "first");
        assert_eq!(created_body["memory"]["tags"], json!(["alpha"]));

        // Updating an existing entry at capacity remains allowed.
        let updated = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "first",
                "content": "updated"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(updated.status(), StatusCode::OK);

        // Inserting a second distinct key hits memory_max_entries().
        let capped = client
            .put(format!("{}/api/memory", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({
                "scope": "user",
                "key": "second",
                "content": "over cap"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(capped.status(), StatusCode::BAD_REQUEST);

        // Invalid scope, blank tag, and control char in content return 400.
        let bogus_scope = client
            .get(format!("{}/api/memory?scope=bogus", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(bogus_scope.status(), StatusCode::BAD_REQUEST);

        for bad_body in [
            json!({"scope": "user", "key": "k", "content": "ok", "tags": ["   "]}),
            json!({"scope": "user", "key": "k", "content": "bad\x07ctrl"}),
            json!({"scope": "user", "key": "k\n", "content": "ok"}),
        ] {
            let bad = client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&bad_body)
                .send()
                .await
                .unwrap();
            assert_eq!(bad.status(), StatusCode::BAD_REQUEST, "body={bad_body}");
        }

        // DELETE trims the key to match PUT.
        let deleted = client
            .delete(format!("{}/api/memory/user/%20first%20", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::NO_CONTENT);

        // Disabling memory returns 404 across GET, PUT, and DELETE.
        fixture.store.set_memory_policy(false, 1);
        assert_eq!(
            client
                .get(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({"scope": "user", "key": "x", "content": "y"}))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            client
                .delete(format!("{}/api/memory/user/first", fixture.base))
                .bearer_auth("dashboard-token")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn dashboard_config_returns_sanitized_fields_without_secrets() {
        let config = GatewayConfig {
            bind: "127.0.0.1".to_owned(),
            port: 9099,
            enable_openai_api: true,
            allow_from: vec!["telegram:private-user-id".to_owned()],
            allow_admin_from: vec!["telegram:private-admin-id".to_owned()],
            whatsapp_phone_number_id: Some("whatsapp-phone-id".to_owned()),
            msgraph_tenant_id: Some("msgraph-tenant-id".to_owned()),
            ..GatewayConfig::default()
        };
        let fixture = dashboard_fixture_with_config(
            Some("dashboard-token"),
            Some("webhook-secret-value"),
            true,
            config,
        )
        .await;
        let client = test_client();
        let response = client
            .get(format!("{}/api/config", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.text().await.unwrap();
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["bind"], "127.0.0.1");
        assert_eq!(value["port"], 9099);
        assert_eq!(value["allow_from_count"], 1);
        assert_eq!(value["allow_admin_from_count"], 1);
        assert!(value["whatsapp_configured"].as_bool().unwrap());
        assert!(value["msgraph_configured"].as_bool().unwrap());
        assert!(!value["managed_locked"].as_bool().unwrap());
        assert_eq!(value["cron_max_concurrency"], 2);
        assert_eq!(value.as_object().unwrap().len(), 12);
        for forbidden in [
            "dashboard-token",
            "webhook-secret-value",
            "telegram:private-user-id",
            "telegram:private-admin-id",
            "whatsapp-phone-id",
            "msgraph-tenant-id",
            "bearer_token",
            "webhook_secret",
        ] {
            assert!(!body.contains(forbidden), "leaked {forbidden}");
        }
        assert!(!body.contains(fixture.home.path().to_str().unwrap()));

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed: Value = client
            .get(format!("{}/api/config", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(managed["managed_locked"].as_bool().unwrap());

        let no_home = dashboard_fixture_with_config(
            Some("dashboard-token"),
            None,
            false,
            GatewayConfig::default(),
        )
        .await;
        let locked: Value = client
            .get(format!("{}/api/config", no_home.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(locked["managed_locked"].as_bool().unwrap());
    }

    #[tokio::test]
    async fn dashboard_memory_search_validates_query_respects_policy_and_scope() {
        let fixture = dashboard_fixture().await;
        fixture.store.set_memory_policy(true, 20);
        let client = test_client();

        for (scope, key, content) in [
            ("user", "user-note", "hello user memory"),
            ("agent", "agent-note", "hello agent memory"),
        ] {
            let response = client
                .put(format!("{}/api/memory", fixture.base))
                .bearer_auth("dashboard-token")
                .json(&json!({ "scope": scope, "key": key, "content": content }))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        let all: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(all["count"], 2);
        assert_eq!(all["entries"].as_array().unwrap().len(), 2);

        let scoped: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello"), ("scope", "user")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(scoped["count"], 1);
        assert_eq!(scoped["entries"][0]["scope"], "user");

        let limited: Value = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello"), ("limit", "1")])
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(limited["count"], 1);

        let oversized = "x".repeat(MAX_MEMORY_QUERY_BYTES + 1);
        let invalid_queries = vec![
            vec![],
            vec![("q", "")],
            vec![("q", "   ")],
            vec![("q", "bad\u{0007}query")],
            vec![("q", "bad\u{200b}query")],
            vec![("q", oversized.as_str())],
            vec![("q", "hello"), ("scope", "bogus")],
        ];
        for query in invalid_queries {
            let response = client
                .get(format!("{}/api/memory/search", fixture.base))
                .bearer_auth("dashboard-token")
                .query(&query)
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "query={query:?}"
            );
        }

        fixture.store.set_memory_policy(false, 20);
        let disabled = client
            .get(format!("{}/api/memory/search", fixture.base))
            .bearer_auth("dashboard-token")
            .query(&[("q", "hello")])
            .send()
            .await
            .unwrap();
        assert_eq!(disabled.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn dashboard_job_run_checks_managed_lock_not_found_and_no_executor() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let missing_content_type = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(
            missing_content_type.status(),
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );

        let no_executor = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(no_executor.status(), StatusCode::SERVICE_UNAVAILABLE);

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let managed = client
            .post(format!("{}/api/jobs/dashboard-job/run", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(managed.status(), StatusCode::CONFLICT);

        let secret = "gateway-bearer-secret-value";
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let cron = Arc::new(
            CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_executor(Arc::new(SecretSummaryExecutor {
                    secret: secret.to_owned(),
                })),
        );
        let mut secret_scope = SecretScope::in_memory();
        secret_scope
            .set("HERMES_GATEWAY_BEARER_TOKEN", secret)
            .unwrap();
        let secret_scope = Arc::new(secret_scope);
        let router = Router::new().route(
            "/api/jobs/{id}/run",
            post({
                let cron = Arc::clone(&cron);
                let secret_scope = Arc::clone(&secret_scope);
                move |AxumPath(id): AxumPath<String>| {
                    let cron = Arc::clone(&cron);
                    let secret_scope = Arc::clone(&secret_scope);
                    async move {
                        run_job_now_response(cron.as_ref(), &id, Some(secret_scope.as_ref())).await
                    }
                }
            }),
        );
        let (base, server) = spawn_router(router).await;

        let missing = client
            .post(format!("{base}/api/jobs/unknown-job/run"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        store.upsert_cron_job(&test_job()).unwrap();
        let response = client
            .post(format!("{base}/api/jobs/dashboard-job/run"))
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = response.text().await.unwrap();
        assert!(!body.contains(secret));
        let value: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["run"]["job_id"], "dashboard-job");
        assert_eq!(value["run"]["status"], "success");
        assert_eq!(value["run"]["summary"], "completed with token [REDACTED]");
        server.abort();
    }

    type SkillCatalogTuple = (String, String, Option<String>);
    type CompactHandler = Box<
        dyn Fn(&SessionId, watch::Receiver<bool>) -> HermesResult<CompactSummary> + Send + Sync,
    >;
    type UndoHandler = Box<dyn Fn(&SessionId) -> HermesResult<Option<u64>> + Send + Sync>;

    struct ConfigurableAgent {
        model: RwLock<String>,
        toolsets: Vec<(String, Vec<String>)>,
        skills: Vec<SkillCatalogTuple>,
        skills_error: Mutex<Option<HermesError>>,
        next_error: Mutex<Option<HermesError>>,
        compact_handler: Mutex<Option<CompactHandler>>,
        undo_handler: Mutex<Option<UndoHandler>>,
        plan_configured: AtomicBool,
        plan_enabled: AtomicBool,
    }

    impl ConfigurableAgent {
        fn new(model: &str, toolsets: Vec<(String, Vec<String>)>) -> Self {
            Self {
                model: RwLock::new(model.to_owned()),
                toolsets,
                skills: Vec::new(),
                skills_error: Mutex::new(None),
                next_error: Mutex::new(None),
                compact_handler: Mutex::new(None),
                undo_handler: Mutex::new(None),
                plan_configured: AtomicBool::new(false),
                plan_enabled: AtomicBool::new(false),
            }
        }

        fn with_skills(mut self, skills: Vec<SkillCatalogTuple>) -> Self {
            self.skills = skills;
            self
        }

        fn set_compact_result(&self, result: HermesResult<CompactSummary>) {
            let slot = Mutex::new(Some(result));
            *self.compact_handler.lock().unwrap() = Some(Box::new(move |_id, _cancel| {
                slot.lock().unwrap().take().unwrap_or_else(|| {
                    Err(HermesError::Validation(
                        "no queued compact result".to_owned(),
                    ))
                })
            }));
        }

        fn set_undo_result(&self, result: HermesResult<Option<u64>>) {
            let slot = Mutex::new(Some(result));
            *self.undo_handler.lock().unwrap() = Some(Box::new(move |_id| {
                slot.lock().unwrap().take().unwrap_or_else(|| {
                    Err(HermesError::Validation("no queued undo result".to_owned()))
                })
            }));
        }
    }

    #[async_trait]
    impl GatewayAgent for ConfigurableAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: "unused".to_owned(),
                usage: TokenUsage::default(),
            })
        }

        fn current_model(&self) -> String {
            self.model.read().unwrap().clone()
        }

        fn set_model(&self, model: &str) -> HermesResult<()> {
            if let Some(error) = self.next_error.lock().unwrap().take() {
                return Err(error);
            }
            model.clone_into(&mut self.model.write().unwrap());
            Ok(())
        }

        fn toolset_catalog(&self) -> Vec<(String, Vec<String>)> {
            self.toolsets.clone()
        }

        fn skills_catalog(&self) -> HermesResult<Vec<SkillCatalogTuple>> {
            if let Some(error) = self.skills_error.lock().unwrap().take() {
                return Err(error);
            }
            Ok(self.skills.clone())
        }

        fn plan_mode_configured(&self) -> bool {
            self.plan_configured.load(Ordering::Acquire)
        }

        fn plan_mode_enabled(&self) -> bool {
            self.plan_enabled.load(Ordering::Acquire)
        }

        async fn compact_session(
            &self,
            session_id: &SessionId,
            cancel: watch::Receiver<bool>,
        ) -> HermesResult<CompactSummary> {
            let handler = self.compact_handler.lock().unwrap().take();
            match handler {
                Some(handler) => handler(session_id, cancel),
                None => Err(HermesError::Validation(
                    "session compaction is not supported by this backend".to_owned(),
                )),
            }
        }

        async fn rollback_latest_checkpoint(
            &self,
            session_id: &SessionId,
        ) -> HermesResult<Option<u64>> {
            let handler = self.undo_handler.lock().unwrap().take();
            match handler {
                Some(handler) => handler(session_id),
                None => Err(HermesError::Validation(
                    "checkpoint rollback is not supported by this backend".to_owned(),
                )),
            }
        }
    }

    async fn spawn_agent_fixture(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: Option<&str>,
        attach_home: bool,
    ) -> DashboardFixture {
        spawn_agent_fixture_with_options(
            agent,
            bearer_token,
            attach_home,
            TestRouterOptions::default(),
        )
        .await
    }

    async fn spawn_agent_fixture_with_options(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: Option<&str>,
        attach_home: bool,
        mut options: TestRouterOptions,
    ) -> DashboardFixture {
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        options.bearer_token = bearer_token.map(|token| Zeroizing::new(token.to_owned()));
        options.store = Some(Arc::clone(&store));
        options.hermes_home = attach_home.then(|| home.path().to_path_buf());
        let (router, _, _) =
            build_router_for_test_with_options(agent, Arc::clone(&pairing), options).unwrap();
        let (base, server) = spawn_router(router).await;
        DashboardFixture {
            base,
            session,
            home,
            store,
            pairing,
            server,
        }
    }

    #[tokio::test]
    async fn dashboard_toolsets_returns_sorted_counts_and_requires_auth() {
        let agent = Arc::new(ConfigurableAgent::new(
            "hermes-custom",
            vec![
                (
                    "web".to_owned(),
                    vec!["web_search".to_owned(), "web_fetch".to_owned()],
                ),
                (
                    "filesystem".to_owned(),
                    vec![
                        "write_file".to_owned(),
                        "read_file".to_owned(),
                        "read_file".to_owned(),
                    ],
                ),
                ("empty".to_owned(), Vec::new()),
            ],
        ));
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let client = test_client();

        let unauth = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let wrong = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        let response = client
            .get(format!("{}/v1/toolsets", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let payload: Value = response.json().await.unwrap();
        assert_eq!(
            payload,
            json!({
                "toolsets": [
                    { "name": "empty", "tool_count": 0, "tools": [] },
                    { "name": "filesystem", "tool_count": 2, "tools": ["read_file", "write_file"] },
                    { "name": "web", "tool_count": 2, "tools": ["web_fetch", "web_search"] }
                ],
                "count": 3,
                "total_tools": 4
            })
        );

        let capabilities: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = capabilities["endpoints"].as_array().unwrap();
        assert!(endpoints.iter().any(|item| item == "/v1/toolsets"));
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/model")
        );
        assert!(capabilities["features"]["toolsets_api"].as_bool().unwrap());
        assert!(
            capabilities["features"]["session_model_switch"]
                .as_bool()
                .unwrap()
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn dashboard_session_model_validates_id_body_managed_lock_not_found_and_updates() {
        let agent = Arc::new(ConfigurableAgent::new("initial-model", Vec::new()));
        let agent_cloned = Arc::clone(&agent);
        let agent_dyn: Arc<dyn GatewayAgent> = agent_cloned;
        let fixture = spawn_agent_fixture(agent_dyn, Some("dashboard-token"), true).await;
        let client = test_client();
        let url = format!(
            "{}/api/sessions/{}/model",
            fixture.base, fixture.session.id.0
        );

        // Missing auth -> 401
        let unauth = client
            .post(&url)
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        // Missing JSON Content-Type -> 415
        let wrong_ct = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .body(r#"{"model":"gpt-4.1"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(wrong_ct.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);

        // Invalid session id -> 400
        let bad_id = client
            .post(format!("{}/api/sessions/current/model", fixture.base))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(bad_id.status(), StatusCode::BAD_REQUEST);
        assert_eq!(
            bad_id.json::<Value>().await.unwrap()["error"]["message"],
            "Invalid session id"
        );

        // Invalid JSON -> 400
        let bad_json = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .body("{not-json")
            .send()
            .await
            .unwrap();
        assert_eq!(bad_json.status(), StatusCode::BAD_REQUEST);

        // Invalid model names -> 400
        let too_long = "m".repeat(MAX_MODEL_NAME_BYTES + 1);
        for bad_model in [
            "",
            "   ",
            "bad\nmodel",
            "bad\0model",
            "bad model",
            "bad\u{200b}model",
            too_long.as_str(),
        ] {
            let resp = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({ "model": bad_model }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "model={bad_model:?}"
            );
            assert_eq!(
                resp.json::<Value>().await.unwrap()["error"]["message"],
                "Invalid model name"
            );
        }

        // Missing session -> 404
        let missing = client
            .post(format!(
                "{}/api/sessions/missing-session/model",
                fixture.base
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);

        // Backend conflict -> 409; internal error -> 500 without leaking raw message
        *agent.next_error.lock().unwrap() = Some(HermesError::Conflict("busy".to_owned()));
        let conflict = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(conflict.status(), StatusCode::CONFLICT);
        assert_eq!(
            conflict.json::<Value>().await.unwrap()["error"]["message"],
            "Conflict"
        );
        *agent.next_error.lock().unwrap() =
            Some(HermesError::Storage("secret-db-detail".to_owned()));
        let internal = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(internal.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            internal.json::<Value>().await.unwrap()["error"]["message"],
            "Internal server error"
        );

        // Initial GET /v1/models reflects live model
        let before_models: Value = client
            .get(format!("{}/v1/models", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(before_models["data"][0]["id"], "initial-model");

        // Valid update -> 200 and updates GET /v1/models
        let updated = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1-mini" }))
            .send()
            .await
            .unwrap();
        assert_eq!(updated.status(), StatusCode::OK);
        assert_eq!(
            updated.json::<Value>().await.unwrap(),
            json!({
                "session_id": fixture.session.id.0,
                "model": "gpt-4.1-mini",
                "scope": "agent"
            })
        );
        let after_models: Value = client
            .get(format!("{}/v1/models", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(after_models["data"][0]["id"], "gpt-4.1-mini");

        // Managed lock sentinel -> 409 and model unchanged
        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        let locked = client
            .post(&url)
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "claude-sonnet" }))
            .send()
            .await
            .unwrap();
        assert_eq!(locked.status(), StatusCode::CONFLICT);
        assert_eq!(agent.current_model(), "gpt-4.1-mini");

        // Missing hermes_home -> 409 fail-closed
        let no_home = spawn_agent_fixture(
            Arc::new(ConfigurableAgent::new("hermes", Vec::new())),
            Some("dashboard-token"),
            false,
        )
        .await;
        let no_home_resp = client
            .post(format!(
                "{}/api/sessions/{}/model",
                no_home.base, no_home.session.id.0
            ))
            .bearer_auth("dashboard-token")
            .json(&json!({ "model": "gpt-4.1" }))
            .send()
            .await
            .unwrap();
        assert_eq!(no_home_resp.status(), StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn dashboard_skills_requires_auth_redacts_sorts_caps_and_handles_errors() {
        const SK_SECRET: &str = "sk-proj-1234567890abcdef1234";
        const LONG_CAP: usize = 512;

        let agent = Arc::new(
            ConfigurableAgent::new(
                "hermes",
                vec![(
                    "filesystem".to_owned(),
                    vec!["write_file".to_owned(), "read_file".to_owned()],
                )],
            )
            .with_skills(vec![
                (
                    "zeta\u{001b}[31m".to_owned(),
                    format!("uses {SK_SECRET} and dashboard-token \u{009B}\u{202E}ok"),
                    Some("ops\u{0000}".to_owned()),
                ),
                (
                    "alpha".to_owned(),
                    format!("split sk-proj\n-1234567890abcdef1234 {}", "a".repeat(600)),
                    Some(" \u{202E} ".to_owned()),
                ),
                (
                    "alpha".to_owned(),
                    "duplicate should be ignored".to_owned(),
                    Some("dup".to_owned()),
                ),
                (" \x07 ".to_owned(), "blank name skipped".to_owned(), None),
            ]),
        );
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();

        let unauth = client
            .get(format!("{}/v1/skills", fixture.base))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

        let wrong = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("wrong-token")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(
            caps["endpoints"]
                .as_array()
                .unwrap()
                .iter()
                .any(|item| item == "/v1/skills")
        );

        let resp = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let payload: Value = resp.json().await.unwrap();
        assert_eq!(payload["count"], 2);
        let skills = payload["skills"].as_array().unwrap();
        assert_eq!(skills.len(), 2);
        assert_eq!(skills[0]["name"], "alpha");
        let alpha_desc = skills[0]["description"].as_str().unwrap();
        assert_eq!(alpha_desc.chars().count(), LONG_CAP);
        assert!(alpha_desc.starts_with("split [REDACTED] "), "{alpha_desc}");
        assert!(!alpha_desc.contains("1234567890abcdef"), "{alpha_desc}");
        assert!(skills[0]["category"].is_null());

        assert_eq!(skills[1]["name"], "zeta[31m");
        let zeta_desc = skills[1]["description"].as_str().unwrap();
        assert!(!zeta_desc.contains(SK_SECRET), "{zeta_desc}");
        assert!(!zeta_desc.contains("dashboard-token"), "{zeta_desc}");
        assert!(!zeta_desc.contains('\u{009B}'), "{zeta_desc:?}");
        assert!(!zeta_desc.contains('\u{202E}'), "{zeta_desc:?}");
        assert_eq!(skills[1]["category"], "ops");

        // Backend I/O failure maps to a static 500 without leaking raw paths.
        *agent.skills_error.lock().unwrap() = Some(HermesError::Io(std::io::Error::new(
            ErrorKind::PermissionDenied,
            "/etc/secret/skills/SKILL.md",
        )));
        let failed = client
            .get(format!("{}/v1/skills", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let failed_body = failed.text().await.unwrap();
        assert!(!failed_body.contains("/etc/secret"), "{failed_body}");

        // Over-limit catalog is sorted first and capped at 500 entries.
        let many: Vec<SkillCatalogTuple> = (0..520)
            .rev()
            .map(|idx| (format!("skill-{idx:03}"), "desc".to_owned(), None))
            .collect();
        let capped_agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()).with_skills(many));
        let capped_fixture = spawn_agent_fixture(capped_agent, Some("dashboard-token"), true).await;
        let capped: Value = client
            .get(format!("{}/v1/skills", capped_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(capped["count"], MAX_SKILLS_CATALOG);
        let capped_list = capped["skills"].as_array().unwrap();
        assert_eq!(capped_list[0]["name"], "skill-000");
        assert_eq!(capped_list[MAX_SKILLS_CATALOG - 1]["name"], "skill-499");
        capped_fixture.server.abort();
        fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_live_agent_exposes_toolsets_and_skills_without_paths() {
        let client = test_client();
        let agent_dir = tempdir().unwrap();
        let home = hermes_core::HermesHome::new(agent_dir.path().join("home"), "default").unwrap();
        let workspace = agent_dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let skill_dir = home.skills_dir().join("live-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: live-skill\ndescription: Live desc\ncategory: dev\n---\nHIDDEN_BODY\n",
        )
        .unwrap();
        let live_store = Arc::new(StateStore::open_in_memory().unwrap());
        let live_agent = Arc::new(
            hermes_agent::AIAgent::new_scripted(
                hermes_agent::AgentConfig {
                    config: hermes_core::HermesConfig::default(),
                    context_window: 32_768,
                    workspace_root: workspace,
                    home,
                },
                live_store,
                Vec::new(),
            )
            .unwrap(),
        );
        let live_fixture = spawn_agent_fixture(live_agent, Some("dashboard-token"), true).await;
        let live_toolsets: Value = client
            .get(format!("{}/v1/toolsets", live_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            live_toolsets,
            json!({ "toolsets": [], "count": 0, "total_tools": 0 })
        );
        let live_skills_resp = client
            .get(format!("{}/v1/skills", live_fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap();
        assert_eq!(live_skills_resp.status(), StatusCode::OK);
        let live_skills_text = live_skills_resp.text().await.unwrap();
        assert!(!live_skills_text.contains("SKILL.md"), "{live_skills_text}");
        assert!(
            !live_skills_text.contains("HIDDEN_BODY"),
            "{live_skills_text}"
        );
        let live_skills: Value = serde_json::from_str(&live_skills_text).unwrap();
        assert_eq!(
            live_skills,
            json!({
                "skills": [{ "name": "live-skill", "description": "Live desc", "category": "dev" }],
                "count": 1
            })
        );
        live_fixture.server.abort();
    }

    #[tokio::test]
    async fn dashboard_compact_and_undo_enforce_guards_and_default_unsupported() {
        let fixture = dashboard_fixture().await;
        let client = test_client();

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = caps["endpoints"].as_array().unwrap();
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/compact")
        );
        assert!(
            endpoints
                .iter()
                .any(|item| item == "/api/sessions/{id}/undo")
        );

        let actions = [
            ("compact", "Session compaction is unavailable"),
            ("undo", "Checkpoint rollback is unavailable"),
        ];
        for (action, expected_unsupported) in actions {
            let url = format!(
                "{}/api/sessions/{}/{action}",
                fixture.base, fixture.session.id.0
            );
            assert_eq!(
                client
                    .post(&url)
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNAUTHORIZED
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .header(axum::http::header::ORIGIN, "https://evil.example")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::UNSUPPORTED_MEDIA_TYPE
            );
            assert_eq!(
                client
                    .post(format!("{}/api/sessions/current/{action}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::BAD_REQUEST
            );
            assert_eq!(
                client
                    .post(format!("{}/api/sessions/missing/{action}", fixture.base))
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::NOT_FOUND
            );
            let unsupported = client
                .post(&url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(unsupported.status(), StatusCode::BAD_REQUEST);
            let body: Value = unsupported.json().await.unwrap();
            assert_eq!(body["error"]["message"], expected_unsupported);
        }

        std::fs::write(fixture.home.path().join(".managed"), b"managed").unwrap();
        for (action, _) in actions {
            let url = format!(
                "{}/api/sessions/{}/{action}",
                fixture.base, fixture.session.id.0
            );
            assert_eq!(
                client
                    .post(&url)
                    .bearer_auth("dashboard-token")
                    .json(&json!({}))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::CONFLICT
            );
        }
    }

    #[tokio::test]
    async fn dashboard_compact_and_undo_enforce_permits_and_shutdown() {
        let client = test_client();
        let actions = ["compact", "undo"];
        let saturated = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            true,
            TestRouterOptions {
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .await;
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let shutting_down = spawn_agent_fixture_with_options(
            Arc::new(DashboardAgent),
            Some("dashboard-token"),
            true,
            TestRouterOptions {
                shutdown: Some(shutdown_rx),
                ..TestRouterOptions::default()
            },
        )
        .await;
        shutdown_tx.send(true).unwrap();

        for action in actions {
            let resp_429 = client
                .post(format!(
                    "{}/api/sessions/{}/{action}",
                    saturated.base, saturated.session.id.0
                ))
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp_429.status(), StatusCode::TOO_MANY_REQUESTS);
            let resp_503 = client
                .post(format!(
                    "{}/api/sessions/{}/{action}",
                    shutting_down.base, shutting_down.session.id.0
                ))
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp_503.status(), StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    #[tokio::test]
    async fn dashboard_compact_maps_outcomes_and_redacts_errors() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();
        let sid = fixture.session.id.0.clone();
        let compact_url = format!("{}/api/sessions/{sid}/compact", fixture.base);

        // Verify cancel receiver stays open (sender not dropped) when shutdown is None.
        *agent.compact_handler.lock().unwrap() = Some(Box::new(|_id, cancel| {
            assert!(!crate::server::shutdown_requested(Some(&cancel)));
            Ok(CompactSummary {
                compressed: true,
                before_messages: 12,
                after_messages: 4,
            })
        }));
        let compressed = client
            .post(&compact_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(compressed.status(), StatusCode::OK);
        assert_eq!(
            compressed.json::<Value>().await.unwrap(),
            json!({
                "session_id": sid,
                "compressed": true,
                "before_messages": 12,
                "after_messages": 4,
            })
        );

        agent.set_compact_result(Ok(CompactSummary {
            compressed: false,
            before_messages: 2,
            after_messages: 2,
        }));
        let noop = client
            .post(&compact_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(noop.status(), StatusCode::OK);
        assert_eq!(noop.json::<Value>().await.unwrap()["compressed"], false);

        for (err, status, expected_msg) in [
            (
                HermesError::Conflict("secret-busy-123".to_owned()),
                StatusCode::CONFLICT,
                "Session is busy or changed concurrently",
            ),
            (
                HermesError::NotFound("secret-nf".to_owned()),
                StatusCode::NOT_FOUND,
                "Session not found",
            ),
            (
                HermesError::Validation("secret-val".to_owned()),
                StatusCode::BAD_REQUEST,
                "Session compaction is unavailable",
            ),
            (
                HermesError::Cancelled("secret-can".to_owned()),
                StatusCode::CONFLICT,
                "Session compaction cancelled",
            ),
            (
                HermesError::Storage("secret-db-path".to_owned()),
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            ),
        ] {
            agent.set_compact_result(Err(err));
            let resp = client
                .post(&compact_url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), status);
            let text = resp.text().await.unwrap();
            assert!(!text.contains("secret-"), "{text}");
            let body: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(body["error"]["message"], expected_msg);
        }
    }

    #[tokio::test]
    async fn dashboard_undo_maps_outcomes_and_redacts_errors() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("dashboard-token"),
            true,
        )
        .await;
        let client = test_client();
        let sid = fixture.session.id.0.clone();
        let undo_url = format!("{}/api/sessions/{sid}/undo", fixture.base);

        agent.set_undo_result(Ok(Some(7)));
        let restored = client
            .post(&undo_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(restored.status(), StatusCode::OK);
        assert_eq!(
            restored.json::<Value>().await.unwrap(),
            json!({ "session_id": sid, "restored": true, "turn": 7 })
        );

        agent.set_undo_result(Ok(None));
        let empty = client
            .post(&undo_url)
            .bearer_auth("dashboard-token")
            .json(&json!({}))
            .send()
            .await
            .unwrap();
        assert_eq!(empty.status(), StatusCode::OK);
        assert_eq!(
            empty.json::<Value>().await.unwrap(),
            json!({ "session_id": sid, "restored": false, "turn": null })
        );

        for (err, status, expected_msg) in [
            (
                HermesError::Conflict("secret-undo-busy".to_owned()),
                StatusCode::CONFLICT,
                "Session is busy",
            ),
            (
                HermesError::NotFound("secret-cp".to_owned()),
                StatusCode::NOT_FOUND,
                "Checkpoint or session not found",
            ),
            (
                HermesError::Validation("secret-cp-val".to_owned()),
                StatusCode::BAD_REQUEST,
                "Checkpoint rollback is unavailable",
            ),
            (
                HermesError::Io(std::io::Error::other("/var/secret/repo")),
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error",
            ),
        ] {
            agent.set_undo_result(Err(err));
            let resp = client
                .post(&undo_url)
                .bearer_auth("dashboard-token")
                .json(&json!({}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), status);
            let text = resp.text().await.unwrap();
            assert!(!text.contains("secret"), "{text}");
            let body: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(body["error"]["message"], expected_msg);
        }
    }

    async fn spawn_fixture_at_home(
        agent: Arc<dyn GatewayAgent>,
        bearer_token: &str,
        hermes_home: Option<PathBuf>,
    ) -> (String, JoinHandle<()>) {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-test-pairing").unwrap(),
        ));
        let options = TestRouterOptions {
            bearer_token: Some(Zeroizing::new(bearer_token.to_owned())),
            store: Some(store),
            hermes_home,
            ..TestRouterOptions::default()
        };
        let (router, _, _) = build_router_for_test_with_options(agent, pairing, options).unwrap();
        spawn_router(router).await
    }

    #[tokio::test]
    async fn dashboard_mode_mcp_profiles_require_auth_and_advertise_capabilities() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(agent, Some("dashboard-token"), true).await;
        let client = reqwest::Client::new();

        for path in ["/api/mode", "/api/mcp", "/api/profiles"] {
            let resp = client
                .get(format!("{}{path}", fixture.base))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "{path}");
        }

        let caps: Value = client
            .get(format!("{}/v1/capabilities", fixture.base))
            .bearer_auth("dashboard-token")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let endpoints = caps["endpoints"].as_array().unwrap();
        for expected in ["/api/mode", "/api/mcp", "/api/profiles"] {
            assert!(
                endpoints.iter().any(|entry| entry == expected),
                "missing {expected} in {endpoints:?}"
            );
        }
    }

    #[tokio::test]
    async fn dashboard_mode_reports_configured_and_enabled_states() {
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(
            Arc::clone(&agent) as Arc<dyn GatewayAgent>,
            Some("tok"),
            true,
        )
        .await;
        let client = reqwest::Client::new();
        let url = format!("{}/api/mode", fixture.base);

        let unconfigured: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            unconfigured,
            json!({
                "mode": "standard",
                "configured": false,
                "available_modes": ["standard"],
                "scope": "agent"
            })
        );

        agent.plan_configured.store(true, Ordering::Release);
        let off: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            off,
            json!({
                "mode": "standard",
                "configured": true,
                "available_modes": ["standard", "plan"],
                "scope": "agent"
            })
        );

        agent.plan_enabled.store(true, Ordering::Release);
        let on: Value = client
            .get(&url)
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            on,
            json!({
                "mode": "plan",
                "configured": true,
                "available_modes": ["standard", "plan"],
                "scope": "agent"
            })
        );
    }

    #[tokio::test]
    async fn dashboard_mcp_lists_secret_free_metadata_and_handles_missing_and_symlinks() {
        let client = reqwest::Client::new();

        // No hermes_home -> empty 200.
        let agent_none = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_none, srv_none) = spawn_fixture_at_home(agent_none, "tok", None).await;
        let resp_none = client
            .get(format!("{base_none}/api/mcp"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap();
        assert_eq!(resp_none.status(), StatusCode::OK);
        assert_eq!(
            resp_none.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "total_count": 0,
                "truncated": false,
                "configured": false,
                "servers": []
            })
        );
        srv_none.abort();

        // Missing config.yaml -> empty 200.
        let agent = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let fixture = spawn_agent_fixture(agent, Some("tok"), true).await;
        let url = format!("{}/api/mcp", fixture.base);
        let resp_missing = client.get(&url).bearer_auth("tok").send().await.unwrap();
        assert_eq!(resp_missing.status(), StatusCode::OK);
        assert_eq!(
            resp_missing.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "total_count": 0,
                "truncated": false,
                "configured": false,
                "servers": []
            })
        );

        // Populated config.yaml -> sorted secret-free metadata only.
        let pin_a = "a".repeat(64);
        let pin_b = "b".repeat(64);
        let yaml = format!(
            "mcp_servers:\n  zeta:\n    transport: https\n    url: https://mcp.example.com/secret-url-tok\n    bearer_token_env: SECRET_MCP_BEARER_ENV\n    enabled: true\n    require_pinned_tools: true\n    allow_private: false\n    pinned_tool_hashes:\n      search: {pin_a}\n      fetch: {pin_b}\n  alpha:\n    transport: stdio\n    command: /opt/secret-bin/mcp\n    args:\n      - --token\n      - secret-arg-val\n    enabled: false\n"
        );
        std::fs::write(fixture.home.path().join("config.yaml"), yaml).unwrap();
        let resp = client.get(&url).bearer_auth("tok").send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let raw = resp.text().await.unwrap();
        for forbidden in [
            "secret-url-tok",
            "SECRET_MCP_BEARER_ENV",
            "secret-bin",
            "secret-arg-val",
            "bearer_token_env",
            "\"command\"",
            "\"args\"",
            "\"url\"",
            &pin_a,
        ] {
            assert!(!raw.contains(forbidden), "leaked {forbidden} in {raw}");
        }
        let body: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(
            body,
            json!({
                "count": 2,
                "total_count": 2,
                "truncated": false,
                "configured": true,
                "servers": [
                    {
                        "name": "alpha",
                        "transport": "stdio",
                        "enabled": false,
                        "has_command": true,
                        "argument_count": 2,
                        "has_endpoint": false,
                        "pinned_tool_count": 0,
                        "require_pinned_tools": false,
                        "allow_private": false
                    },
                    {
                        "name": "zeta",
                        "transport": "https",
                        "enabled": true,
                        "has_command": false,
                        "argument_count": 0,
                        "has_endpoint": true,
                        "pinned_tool_count": 2,
                        "require_pinned_tools": true,
                        "allow_private": false
                    }
                ]
            })
        );

        // Symlinked config.yaml fails closed with static Forbidden and no path echo.
        #[cfg(unix)]
        {
            let target = tempdir().unwrap();
            let target_file = target.path().join("outside-secret-target.yaml");
            std::fs::write(&target_file, "mcp_servers: {}\n").unwrap();
            let config_path = fixture.home.path().join("config.yaml");
            std::fs::remove_file(&config_path).unwrap();
            std::os::unix::fs::symlink(&target_file, &config_path).unwrap();
            let resp_sym = client.get(&url).bearer_auth("tok").send().await.unwrap();
            assert_eq!(resp_sym.status(), StatusCode::FORBIDDEN);
            let sym_text = resp_sym.text().await.unwrap();
            assert!(!sym_text.contains("outside-secret-target"), "{sym_text}");
            assert!(
                !sym_text.contains(&fixture.home.path().display().to_string()),
                "{sym_text}"
            );
            let sym_body: Value = serde_json::from_str(&sym_text).unwrap();
            assert_eq!(sym_body["error"]["message"], "Forbidden");
        }
    }

    #[tokio::test]
    async fn dashboard_profiles_lists_sorted_profiles_detects_active_and_rejects_symlinks() {
        let client = reqwest::Client::new();

        // No hermes_home -> empty 200 with active: null.
        let agent_none = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_none, srv_none) = spawn_fixture_at_home(agent_none, "tok", None).await;
        let resp_none = client
            .get(format!("{base_none}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap();
        assert_eq!(resp_none.status(), StatusCode::OK);
        assert_eq!(
            resp_none.json::<Value>().await.unwrap(),
            json!({
                "count": 0,
                "active": null,
                "truncated": false,
                "profiles": []
            })
        );
        srv_none.abort();

        let base_dir = tempdir().unwrap();
        let profiles_dir = base_dir.path().join("profiles");
        std::fs::create_dir_all(profiles_dir.join("work")).unwrap();
        std::fs::create_dir_all(profiles_dir.join("alpha")).unwrap();
        std::fs::create_dir_all(profiles_dir.join("bad..name")).unwrap();
        std::fs::create_dir_all(profiles_dir.join(".hidden")).unwrap();
        std::fs::write(profiles_dir.join("not-a-dir"), "nope").unwrap();
        #[cfg(unix)]
        let _outside = {
            let outside = tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), profiles_dir.join("linked")).unwrap();
            outside
        };

        let agent_default = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (base_url, srv_default) =
            spawn_fixture_at_home(agent_default, "tok", Some(base_dir.path().to_path_buf())).await;
        let raw_default = client
            .get(format!("{base_url}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(
            !raw_default.contains(&base_dir.path().display().to_string()),
            "{raw_default}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&raw_default).unwrap(),
            json!({
                "count": 3,
                "active": "default",
                "truncated": false,
                "profiles": [
                    { "name": "alpha", "active": false },
                    { "name": "default", "active": true },
                    { "name": "work", "active": false }
                ]
            })
        );
        srv_default.abort();

        // Named profile home (<base>/profiles/work) marks work active.
        let agent_work = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
        let (work_url, srv_work) =
            spawn_fixture_at_home(agent_work, "tok", Some(profiles_dir.join("work"))).await;
        let work_body: Value = client
            .get(format!("{work_url}/api/profiles"))
            .bearer_auth("tok")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(
            work_body,
            json!({
                "count": 3,
                "active": "work",
                "truncated": false,
                "profiles": [
                    { "name": "alpha", "active": false },
                    { "name": "default", "active": false },
                    { "name": "work", "active": true }
                ]
            })
        );
        srv_work.abort();

        // Deterministic truncation keeps lexicographically smallest entries.
        let bounded = read_profiles_for_home(base_dir.path(), 2).unwrap();
        assert!(bounded.truncated);
        assert_eq!(bounded.count, 2);
        let bounded_names: Vec<&str> = bounded.profiles.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(bounded_names, vec!["alpha", "default"]);

        // Symlinked profiles/ directory fails closed with static Forbidden and no path echo.
        #[cfg(unix)]
        {
            let sym_base = tempdir().unwrap();
            let sym_target = tempdir().unwrap();
            let secret_dir = sym_target.path().join("secret-profiles-target");
            std::fs::create_dir_all(&secret_dir).unwrap();
            std::os::unix::fs::symlink(&secret_dir, sym_base.path().join("profiles")).unwrap();
            let agent_sym = Arc::new(ConfigurableAgent::new("hermes", Vec::new()));
            let (sym_url, srv_sym) =
                spawn_fixture_at_home(agent_sym, "tok", Some(sym_base.path().to_path_buf())).await;
            let resp_sym = client
                .get(format!("{sym_url}/api/profiles"))
                .bearer_auth("tok")
                .send()
                .await
                .unwrap();
            assert_eq!(resp_sym.status(), StatusCode::FORBIDDEN);
            let sym_text = resp_sym.text().await.unwrap();
            assert!(!sym_text.contains("secret-profiles-target"), "{sym_text}");
            assert!(
                !sym_text.contains(&sym_base.path().display().to_string()),
                "{sym_text}"
            );
            assert_eq!(
                serde_json::from_str::<Value>(&sym_text).unwrap()["error"]["message"],
                "Forbidden"
            );
            srv_sym.abort();
        }
    }
}
