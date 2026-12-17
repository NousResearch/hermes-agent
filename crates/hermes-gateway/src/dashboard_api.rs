//! Authenticated dashboard REST API and shared managed-installation write guard.
//!
//! Every route in this module uses the same bearer-token check as the existing
//! `/v1/models` and `/v1/chat/completions` endpoints. Mutating routes also call
//! [`check_managed_write_allowed`] before touching durable state.

use std::collections::HashSet;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, Query, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hermes_core::{HermesError, Message, SessionId};
use hermes_storage::StateStore;
use serde::{Deserialize, Serialize};
use serde_json::json;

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
        .route("/api/status", get(api_status))
        .route("/api/sessions", get(list_sessions))
        .route(
            "/api/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/api/sessions/{id}/messages", get(session_messages))
        .route("/api/sessions/{id}/fork", post(fork_session))
        .route("/api/jobs", get(list_jobs))
        .route("/api/jobs/{id}/pause", post(pause_job))
        .route("/api/jobs/{id}/resume", post(resume_job))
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
    if request.method() == Method::POST && !crate::server::has_json_content_type(request.headers())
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

#[derive(Serialize)]
struct MessagesResponse {
    messages: Vec<Message>,
}

fn parse_limit(
    query: &LimitQuery,
    default_limit: usize,
    maximum: usize,
) -> Result<usize, Response> {
    let Some(raw) = query.limit.as_deref() else {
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
                "/v1/models",
                "/v1/chat/completions",
                "/api/status",
                "/api/sessions",
                "/api/sessions/{id}",
                "/api/sessions/{id}/messages",
                "/api/sessions/{id}/fork",
                "/api/jobs",
                "/api/jobs/{id}/pause",
                "/api/jobs/{id}/resume"
            ],
            "features": {
                "sessions_fork": true,
                "responses_store": true,
                "managed_lock_guard": true,
                "jobs": true
            }
        })),
    )
        .into_response()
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
        Ok(sessions) => Json(json!({ "sessions": sessions })).into_response(),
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
    let store = Arc::clone(&state.store);
    let forked = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.fork_session(&source_id, title.as_deref())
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
        Ok(jobs) => Json(json!({ "jobs": jobs })).into_response(),
        Err(error) => store_failure(&error),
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use axum::http::StatusCode;
    use chrono::{Duration, Utc};
    use hermes_core::{
        GatewayConfig, HermesResult, Message, SessionId, SessionMetadata, TokenUsage,
    };
    use hermes_security::PairingGate;
    use hermes_storage::{CronJobRecord, StateStore};
    use serde_json::{Value, json};
    use tempfile::{TempDir, tempdir};
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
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
        let now = Utc::now();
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
        let now = Utc::now();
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

    struct DashboardFixture {
        base: String,
        session: SessionMetadata,
        home: TempDir,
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
        let home = tempdir().unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let session = test_session();
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("dashboard message"))
            .unwrap();
        store.upsert_cron_job(&test_job()).unwrap();
        let (router, _, _) = build_router_for_test_with_options(
            Arc::new(DashboardAgent),
            Arc::new(Mutex::new(
                PairingGate::new(b"dashboard-test-pairing").unwrap(),
            )),
            TestRouterOptions {
                bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
                store: Some(Arc::clone(&store)),
                hermes_home: attach_home.then(|| home.path().to_path_buf()),
                config: GatewayConfig::default(),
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
            server,
        }
    }

    async fn dashboard_fixture() -> DashboardFixture {
        dashboard_fixture_with_options(Some("dashboard-token"), true).await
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
}
