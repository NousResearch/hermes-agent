//! OpenAI Responses API (`/v1/responses`) HTTP surface.
//!
//! This module intentionally mirrors the `/v1/chat/completions` execution path
//! in [`crate::server`]: it uses the same bearer/origin/JSON-content-type guard,
//! the same session bootstrap helper, and the same coordinated turn runner with
//! per-session cancellation.
//!
//! Response records are ordinary conversation data. Like
//! `/v1/chat/completions`, this surface therefore does not consult the
//! dashboard `.managed` installation lock; that lock protects
//! installation-level configuration mutations under `/api`.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path as AxumPath, State};
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use hermes_core::{HermesError, HermesResult, SecretScope, SessionId, TokenUsage};
use hermes_security::Redactor;
use hermes_storage::StoredResponse;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::OffsetDateTime;
use uuid::Uuid;

use crate::server::{ControlAction, RuntimeState};

/// Maximum JSON request body accepted by `POST /v1/responses`.
const RESPONSES_BODY_LIMIT_BYTES: usize = 1024 * 1024;
/// Maximum accepted model identifier length in bytes.
const MAX_MODEL_BYTES: usize = 128;
/// Maximum accepted response identifier length in bytes.
const MAX_RESPONSE_ID_BYTES: usize = 256;
/// Maximum number of input messages accepted in one Responses request.
const MAX_INPUT_MESSAGES: usize = 256;
/// Maximum number of content parts accepted in one input message.
const MAX_CONTENT_PARTS: usize = 64;
/// Maximum extracted input text across all messages.
const MAX_INPUT_TEXT_BYTES: usize = 512 * 1024;
/// Maximum accepted `instructions` length in bytes.
const MAX_INSTRUCTIONS_BYTES: usize = 32 * 1024;
/// Maximum accepted role identifier length in bytes.
const MAX_ROLE_BYTES: usize = 32;
/// Maximum persisted response payload size, matching the storage layer cap.
const MAX_STORED_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
/// Fallback model reported when the caller omits `model`.
const DEFAULT_MODEL: &str = "hermes";

/// Build the authenticated OpenAI Responses routes.
pub(crate) fn routes(state: Arc<RuntimeState>) -> Router<Arc<RuntimeState>> {
    Router::new()
        .route("/v1/responses", post(create_response))
        .route(
            "/v1/responses/{id}",
            get(get_response).delete(delete_response),
        )
        .route_layer(middleware::from_fn_with_state(
            state,
            crate::server::v1_request_guard,
        ))
        .layer(DefaultBodyLimit::max(RESPONSES_BODY_LIMIT_BYTES))
}

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    model: Option<String>,
    input: Value,
    session_id: Option<String>,
    instructions: Option<String>,
    store: Option<bool>,
    stream: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesApiResponse {
    id: String,
    object: &'static str,
    created_at: i64,
    status: &'static str,
    model: String,
    output: Vec<ResponsesOutputMessage>,
    output_text: String,
    usage: ResponsesUsage,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesOutputMessage {
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    status: &'static str,
    content: Vec<ResponsesOutputContent>,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesOutputContent {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Debug, Clone, Serialize)]
struct ResponsesUsage {
    #[serde(rename = "input_tokens")]
    input: u64,
    #[serde(rename = "output_tokens")]
    output: u64,
    #[serde(rename = "total_tokens")]
    total: u64,
}

#[derive(Debug, Serialize)]
struct ResponsesErrorBody {
    error: &'static str,
}

#[derive(Debug, Serialize)]
struct ResponsesDeleted {
    id: String,
    object: &'static str,
    deleted: bool,
}

impl ResponsesApiResponse {
    fn new(id: String, model: String, text: String, usage: &TokenUsage, created_at: i64) -> Self {
        let usage = ResponsesUsage {
            input: usage.input_tokens,
            output: usage.output_tokens,
            total: usage.input_tokens.saturating_add(usage.output_tokens),
        };
        let message = ResponsesOutputMessage {
            kind: "message",
            role: "assistant",
            status: "completed",
            content: vec![ResponsesOutputContent {
                kind: "output_text",
                text: text.clone(),
            }],
        };
        Self {
            id,
            object: "response",
            created_at,
            status: "completed",
            model,
            output: vec![message],
            output_text: text,
            usage,
        }
    }
}

async fn create_response(
    State(state): State<Arc<RuntimeState>>,
    headers: HeaderMap,
    payload: Bytes,
) -> Response {
    if crate::server::shutdown_requested(state.shutdown.as_ref()) {
        return crate::server::error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Gateway is shutting down",
        );
    }
    if !state.config.enable_openai_api {
        return crate::server::error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    let Ok(request) = serde_json::from_slice::<ResponsesRequest>(&payload) else {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid JSON request body");
    };
    if request.stream == Some(true) {
        return streaming_unsupported();
    }
    let ResponsesRequest {
        model: raw_model,
        input,
        session_id: raw_session,
        instructions,
        store,
        stream: _,
    } = request;
    let model = match requested_model(raw_model.as_deref()) {
        Ok(model) => model,
        Err(message) => return crate::server::error_response(StatusCode::BAD_REQUEST, message),
    };
    let prompt = match input_prompt(&input) {
        Ok(prompt) => prompt,
        Err(message) => return crate::server::error_response(StatusCode::BAD_REQUEST, message),
    };
    let prompt = match apply_instructions(prompt, instructions.as_deref()) {
        Ok(prompt) => prompt,
        Err(message) => return crate::server::error_response(StatusCode::BAD_REQUEST, message),
    };
    let session_id = match requested_session(raw_session.as_deref()) {
        Ok(Some(session_id)) => session_id,
        Ok(None) => header_session(&headers),
        Err(message) => return crate::server::error_response(StatusCode::BAD_REQUEST, message),
    };
    let immediate_control = matches!(
        crate::server::control_action(&prompt),
        ControlAction::Stop | ControlAction::Approve(_) | ControlAction::ApproveAll(_)
    );
    let turn_permit = if immediate_control {
        None
    } else {
        match Arc::clone(&state.turn_permits).try_acquire_owned() {
            Ok(permit) => Some(permit),
            Err(_) => {
                return crate::server::error_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "Too many concurrent turns",
                );
            }
        }
    };
    if !immediate_control
        && let Err(error) =
            crate::server::ensure_session_for_agent(&state, &session_id, "openai", &model).await
    {
        return crate::server::hermes_error(&error, state.secrets());
    }
    let response_uuid = Uuid::new_v4().simple();
    let response_id = format!("resp_{response_uuid}");
    let created_at = OffsetDateTime::now_utc();
    let _turn_permit = turn_permit;
    let output = match crate::server::run_controlled_turn_with_broker(
        Arc::clone(&state.agent),
        Arc::clone(&state.controls),
        state.approval_broker.clone(),
        session_id.clone(),
        prompt,
        None,
    )
    .await
    {
        Ok(output) => output,
        Err(error) => return crate::server::hermes_error(&error, state.secrets()),
    };
    let secrets = state.secrets();
    let redacted_content = Redactor::redact_text(&output.content, secrets);
    let response = ResponsesApiResponse::new(
        response_id.clone(),
        model.clone(),
        redacted_content,
        &output.usage,
        created_at.unix_timestamp(),
    );
    let should_store = store.unwrap_or(true) && !immediate_control;
    if should_store {
        let payload_json = match stored_payload(&response, secrets) {
            Ok(payload) => payload,
            Err(error) => return storage_failure(&error),
        };
        let stored = StoredResponse {
            id: response_id,
            session_id,
            model,
            status: "completed".to_owned(),
            payload_json: payload_json.clone(),
            created_at,
        };
        let store_handle = Arc::clone(&state.store);
        if let Err(error) = crate::server::run_blocking_storage(&state.storage_permits, move || {
            store_handle.save_response(&stored)
        })
        .await
        {
            return storage_failure(&error);
        }
        return json_bytes_response(payload_json);
    }
    (StatusCode::OK, Json(response)).into_response()
}

async fn get_response(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !state.config.enable_openai_api {
        return crate::server::error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    if !valid_response_id(&id) {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid response id");
    }
    let store = Arc::clone(&state.store);
    let fetched = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.get_response(&id)
    })
    .await;
    match fetched {
        Ok(Some(stored)) => json_bytes_response(stored.payload_json),
        Ok(None) => crate::server::error_response(StatusCode::NOT_FOUND, "Response not found"),
        Err(error) => storage_failure(&error),
    }
}

async fn delete_response(
    State(state): State<Arc<RuntimeState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if !state.config.enable_openai_api {
        return crate::server::error_response(StatusCode::NOT_FOUND, "OpenAI API is disabled");
    }
    if !valid_response_id(&id) {
        return crate::server::error_response(StatusCode::BAD_REQUEST, "Invalid response id");
    }
    let response_id = id.clone();
    let store = Arc::clone(&state.store);
    let deleted = crate::server::run_blocking_storage(&state.storage_permits, move || {
        store.delete_response(&id)
    })
    .await;
    match deleted {
        Ok(true) => (
            StatusCode::OK,
            Json(ResponsesDeleted {
                id: response_id,
                object: "response.deleted",
                deleted: true,
            }),
        )
            .into_response(),
        Ok(false) => crate::server::error_response(StatusCode::NOT_FOUND, "Response not found"),
        Err(error) => storage_failure(&error),
    }
}

fn requested_model(raw: Option<&str>) -> Result<String, String> {
    let Some(value) = raw else {
        return Ok(DEFAULT_MODEL.to_owned());
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err("model must not be empty".to_owned());
    }
    if trimmed.len() > MAX_MODEL_BYTES {
        return Err("model must be at most 128 bytes".to_owned());
    }
    if trimmed.chars().any(char::is_control) {
        return Err("model must not contain control characters".to_owned());
    }
    Ok(trimmed.to_owned())
}

fn requested_session(raw: Option<&str>) -> Result<Option<SessionId>, String> {
    let Some(value) = raw else {
        return Ok(None);
    };
    if !crate::server::valid_session_id(value) {
        return Err("Invalid session id".to_owned());
    }
    Ok(Some(SessionId(value.to_owned())))
}

fn header_session(headers: &HeaderMap) -> SessionId {
    headers
        .get("x-hermes-session-id")
        .and_then(|value| value.to_str().ok())
        .filter(|value| crate::server::valid_session_id(value))
        .map_or_else(SessionId::generate, |value| SessionId(value.to_owned()))
}

fn valid_response_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_RESPONSE_ID_BYTES
        && id
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
}

fn input_prompt(input: &Value) -> Result<String, String> {
    match input {
        Value::String(text) => {
            if text.contains('\0') {
                return Err("input must not contain NUL bytes".to_owned());
            }
            if text.trim().is_empty() {
                return Err("input must not be empty".to_owned());
            }
            if text.len() > MAX_INPUT_TEXT_BYTES {
                return Err("input text is too large".to_owned());
            }
            Ok(text.clone())
        }
        Value::Array(items) => extract_input_messages(items),
        _ => Err("input must be a string or an array".to_owned()),
    }
}

fn extract_input_messages(items: &[Value]) -> Result<String, String> {
    if items.is_empty() {
        return Err("input must not be empty".to_owned());
    }
    if items.len() > MAX_INPUT_MESSAGES {
        return Err("input contains too many messages".to_owned());
    }
    let mut messages = Vec::with_capacity(items.len());
    let mut total_bytes = 0usize;
    let mut has_non_whitespace = false;
    for item in items {
        let Some(object) = item.as_object() else {
            return Err("input messages must be objects".to_owned());
        };
        let Some(raw_role) = object.get("role").and_then(Value::as_str) else {
            return Err("input message role is required".to_owned());
        };
        let role = normalize_role(raw_role)?;
        let Some(content) = object.get("content") else {
            return Err("input message content is required".to_owned());
        };
        let text = extract_content_text(content)?;
        total_bytes = total_bytes.saturating_add(text.len());
        if total_bytes > MAX_INPUT_TEXT_BYTES {
            return Err("input text is too large".to_owned());
        }
        has_non_whitespace |= !text.trim().is_empty();
        messages.push(json!({ "role": role, "content": text }));
    }
    let prompt = crate::server::openai_prompt(&json!({ "messages": messages }))?;
    if !has_non_whitespace || prompt.trim().is_empty() {
        return Err("input must not be empty".to_owned());
    }
    Ok(prompt)
}

fn normalize_role(raw: &str) -> Result<&'static str, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_ROLE_BYTES || trimmed.chars().any(char::is_control)
    {
        return Err("input message role is invalid".to_owned());
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "user" => Ok("user"),
        "assistant" => Ok("assistant"),
        "system" => Ok("system"),
        "developer" => Ok("developer"),
        _ => Err("input message role is unsupported".to_owned()),
    }
}

fn extract_content_text(content: &Value) -> Result<String, String> {
    match content {
        Value::String(text) => {
            if text.contains('\0') {
                return Err("input must not contain NUL bytes".to_owned());
            }
            if text.len() > MAX_INPUT_TEXT_BYTES {
                return Err("input text is too large".to_owned());
            }
            Ok(text.clone())
        }
        Value::Array(parts) => {
            if parts.is_empty() {
                return Err("input message content must not be empty".to_owned());
            }
            if parts.len() > MAX_CONTENT_PARTS {
                return Err("input message has too many content parts".to_owned());
            }
            let mut texts = Vec::with_capacity(parts.len());
            let mut total_bytes = 0usize;
            for part in parts {
                let Some(object) = part.as_object() else {
                    return Err("input content parts must be objects".to_owned());
                };
                let Some(kind) = object.get("type").and_then(Value::as_str) else {
                    return Err("input content part type is required".to_owned());
                };
                if !matches!(kind, "text" | "input_text" | "output_text") {
                    return Err("input content part type is unsupported".to_owned());
                }
                let Some(text) = object.get("text").and_then(Value::as_str) else {
                    return Err("input content part text is required".to_owned());
                };
                if text.contains('\0') {
                    return Err("input must not contain NUL bytes".to_owned());
                }
                total_bytes = total_bytes.saturating_add(text.len());
                if total_bytes > MAX_INPUT_TEXT_BYTES {
                    return Err("input text is too large".to_owned());
                }
                texts.push(text);
            }
            Ok(texts.join("\n"))
        }
        _ => Err("input message content must be a string or an array".to_owned()),
    }
}

fn apply_instructions(prompt: String, instructions: Option<&str>) -> Result<String, String> {
    let Some(raw) = instructions else {
        return Ok(prompt);
    };
    if raw.contains('\0') || raw.len() > MAX_INSTRUCTIONS_BYTES {
        return Err("instructions are invalid".to_owned());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(prompt);
    }
    Ok(format!("Instructions:\n{trimmed}\n\n{prompt}"))
}

fn stored_payload(
    response: &ResponsesApiResponse,
    secrets: Option<&SecretScope>,
) -> HermesResult<String> {
    let value = serde_json::to_value(response)?;
    let redacted = crate::server::redact_json_value_with_secrets(value, secrets);
    bounded_payload(redacted)
}

fn bounded_payload(mut value: Value) -> HermesResult<String> {
    let serialized = serde_json::to_string(&value)?;
    if serialized.len() <= MAX_STORED_PAYLOAD_BYTES {
        return Ok(serialized);
    }
    let Some(original_text) = value
        .get("output_text")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
    else {
        return Err(HermesError::Validation(
            "response payload exceeds storage limit".to_owned(),
        ));
    };
    let mut keep = original_text.len().min(MAX_STORED_PAYLOAD_BYTES);
    loop {
        let truncated = truncate_on_boundary(&original_text, keep);
        set_output_text(&mut value, &truncated);
        let serialized = serde_json::to_string(&value)?;
        if serialized.len() <= MAX_STORED_PAYLOAD_BYTES {
            return Ok(serialized);
        }
        if keep == 0 {
            return Err(HermesError::Validation(
                "response payload exceeds storage limit".to_owned(),
            ));
        }
        keep /= 2;
    }
}

fn truncate_on_boundary(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let boundary = text.floor_char_boundary(max_bytes);
    let mut truncated = text[..boundary].to_owned();
    truncated.push_str("\n[truncated]");
    truncated
}

fn set_output_text(value: &mut Value, text: &str) {
    let Some(object) = value.as_object_mut() else {
        return;
    };
    object.insert("output_text".to_owned(), Value::String(text.to_owned()));
    let Some(parts) = object
        .get_mut("output")
        .and_then(Value::as_array_mut)
        .and_then(|output| output.first_mut())
        .and_then(|message| message.get_mut("content"))
        .and_then(Value::as_array_mut)
    else {
        return;
    };
    if let Some(part) = parts.first_mut().and_then(Value::as_object_mut) {
        part.insert("text".to_owned(), Value::String(text.to_owned()));
    }
}

fn streaming_unsupported() -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(ResponsesErrorBody {
            error: "streaming is not yet supported on /v1/responses",
        }),
    )
        .into_response()
}

fn json_bytes_response(payload: String) -> Response {
    let mut response = payload.into_response();
    *response.status_mut() = StatusCode::OK;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

fn storage_failure(error: &HermesError) -> Response {
    tracing::warn!(%error, "responses API storage operation failed");
    crate::server::error_response(StatusCode::INTERNAL_SERVER_ERROR, "Internal storage error")
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use axum::http::StatusCode;
    use hermes_core::{GatewayConfig, TokenUsage};
    use hermes_security::PairingGate;
    use hermes_storage::StateStore;
    use serde_json::{Value, json};
    use tokio::net::TcpListener;
    use tokio::sync::watch;
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        EventSender, GatewayAgent, TestRouterOptions, TurnOutput,
        build_router_for_test_with_options,
    };

    struct MockProviderAgent;

    #[async_trait]
    impl GatewayAgent for MockProviderAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            if *cancel.borrow() {
                return Err(HermesError::Cancelled(
                    "mock responses turn cancelled".to_owned(),
                ));
            }
            Ok(TurnOutput {
                content: "responses-mock-reply".to_owned(),
                usage: TokenUsage {
                    input_tokens: 12,
                    output_tokens: 7,
                    ..TokenUsage::default()
                },
            })
        }
    }

    struct ResponsesFixture {
        base: String,
        store: Arc<StateStore>,
        server: JoinHandle<()>,
    }

    impl Drop for ResponsesFixture {
        fn drop(&mut self) {
            self.server.abort();
        }
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().no_proxy().build().unwrap()
    }

    async fn responses_fixture_with_token(bearer_token: Option<&str>) -> ResponsesFixture {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (router, _, _) = build_router_for_test_with_options(
            Arc::new(MockProviderAgent),
            Arc::new(Mutex::new(
                PairingGate::new(b"responses-test-pairing").unwrap(),
            )),
            TestRouterOptions {
                bearer_token: bearer_token.map(|token| Zeroizing::new(token.to_owned())),
                store: Some(Arc::clone(&store)),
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
        ResponsesFixture {
            base: format!("http://{address}"),
            store,
            server,
        }
    }

    async fn responses_fixture() -> ResponsesFixture {
        responses_fixture_with_token(Some("responses-token")).await
    }

    async fn create_stored_response(fixture: &ResponsesFixture) -> Value {
        let response = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .json(&json!({
                "model": "mock-model",
                "input": "hello responses",
                "session_id": "responses-session"
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.json().await.unwrap()
    }

    #[tokio::test]
    async fn post_response_returns_openai_shape_and_persists_payload() {
        let fixture = responses_fixture().await;
        let body = create_stored_response(&fixture).await;
        assert_eq!(body["object"], "response");
        assert_eq!(body["status"], "completed");
        assert_eq!(body["model"], "mock-model");
        assert_eq!(body["output_text"], "responses-mock-reply");
        assert_eq!(body["output"][0]["type"], "message");
        assert_eq!(body["output"][0]["role"], "assistant");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(
            body["output"][0]["content"][0]["text"],
            "responses-mock-reply"
        );
        assert_eq!(body["usage"]["input_tokens"], 12);
        assert_eq!(body["usage"]["output_tokens"], 7);
        assert_eq!(body["usage"]["total_tokens"], 19);
        let id = body["id"].as_str().unwrap();
        assert!(id.starts_with("resp_"));
        let stored = fixture.store.get_response(id).unwrap().unwrap();
        let payload: Value = serde_json::from_str(&stored.payload_json).unwrap();
        assert_eq!(payload["id"], id);
        assert_eq!(payload["output_text"], "responses-mock-reply");
    }

    #[tokio::test]
    async fn get_response_returns_the_stored_payload() {
        let fixture = responses_fixture().await;
        let body = create_stored_response(&fixture).await;
        let id = body["id"].as_str().unwrap();
        let response = test_client()
            .get(format!("{}/v1/responses/{id}", fixture.base))
            .bearer_auth("responses-token")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json")
        );
        let fetched: Value = response.json().await.unwrap();
        assert_eq!(fetched["id"], id);
        assert_eq!(fetched["output_text"], "responses-mock-reply");
    }

    #[tokio::test]
    async fn delete_response_removes_it_and_then_get_is_not_found() {
        let fixture = responses_fixture().await;
        let body = create_stored_response(&fixture).await;
        let id = body["id"].as_str().unwrap();
        let deleted = test_client()
            .delete(format!("{}/v1/responses/{id}", fixture.base))
            .bearer_auth("responses-token")
            .send()
            .await
            .unwrap();
        assert_eq!(deleted.status(), StatusCode::OK);
        let deleted: Value = deleted.json().await.unwrap();
        assert_eq!(deleted["object"], "response.deleted");
        assert!(deleted["deleted"].as_bool().unwrap());
        assert_eq!(deleted["id"], id);
        let missing = test_client()
            .get(format!("{}/v1/responses/{id}", fixture.base))
            .bearer_auth("responses-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn store_false_skips_persistence() {
        let fixture = responses_fixture().await;
        let body: Value = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .json(&json!({
                "input": "do not store this",
                "session_id": "responses-no-store",
                "store": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let id = body["id"].as_str().unwrap();
        assert!(fixture.store.get_response(id).unwrap().is_none());
        let missing = test_client()
            .get(format!("{}/v1/responses/{id}", fixture.base))
            .bearer_auth("responses-token")
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn stream_true_is_rejected_explicitly() {
        let fixture = responses_fixture().await;
        let response = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .json(&json!({ "input": "stream please", "stream": true }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body: Value = response.json().await.unwrap();
        assert_eq!(
            body["error"],
            "streaming is not yet supported on /v1/responses"
        );
    }

    #[tokio::test]
    async fn responses_routes_require_authentication() {
        let fixture = responses_fixture().await;
        let response = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .json(&json!({ "input": "hello" }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn responses_routes_reject_cross_origin_requests() {
        let fixture = responses_fixture().await;
        let response = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .header(axum::http::header::ORIGIN, "https://evil.example")
            .json(&json!({ "input": "hello" }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn responses_post_requires_json_content_type() {
        let fixture = responses_fixture().await;
        let response = test_client()
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .body("{\"input\":\"hello\"}")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }

    struct FixedReplyAgent(String);

    #[async_trait]
    impl GatewayAgent for FixedReplyAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            _prompt: &str,
            _events: Option<EventSender>,
            _cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            Ok(TurnOutput {
                content: self.0.clone(),
                usage: TokenUsage::default(),
            })
        }
    }

    #[tokio::test]
    async fn post_and_get_redact_secrets_and_store_false_also_redacts() {
        let secret = "gw-webhook-secret-99887766";
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (router, _, _) = build_router_for_test_with_options(
            Arc::new(FixedReplyAgent(format!("leaked:{secret}"))),
            Arc::new(Mutex::new(
                PairingGate::new(b"responses-redact-pairing").unwrap(),
            )),
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("responses-token".to_owned())),
                webhook_secret: Some(Zeroizing::new(secret.to_owned())),
                store: Some(Arc::clone(&store)),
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
        let base = format!("http://{address}");
        let client = test_client();

        let post_resp = client
            .post(format!("{base}/v1/responses"))
            .bearer_auth("responses-token")
            .json(&json!({ "input": "echo", "session_id": "redact-session" }))
            .send()
            .await
            .unwrap();
        assert_eq!(post_resp.status(), StatusCode::OK);
        assert_eq!(
            post_resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json")
        );
        let post_text = post_resp.text().await.unwrap();
        assert!(!post_text.contains(secret));
        assert!(post_text.contains("[REDACTED]"));
        let post_json: Value = serde_json::from_str(&post_text).unwrap();
        let id = post_json["id"].as_str().unwrap();

        let get_resp = client
            .get(format!("{base}/v1/responses/{id}"))
            .bearer_auth("responses-token")
            .send()
            .await
            .unwrap();
        assert_eq!(get_resp.status(), StatusCode::OK);
        let get_text = get_resp.text().await.unwrap();
        assert_eq!(get_text, post_text);

        let transient_resp = client
            .post(format!("{base}/v1/responses"))
            .bearer_auth("responses-token")
            .json(&json!({
                "input": "echo transient",
                "session_id": "redact-transient",
                "store": false
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(transient_resp.status(), StatusCode::OK);
        let transient_text = transient_resp.text().await.unwrap();
        assert!(!transient_text.contains(secret));
        assert!(transient_text.contains("[REDACTED]"));
        let transient_json: Value = serde_json::from_str(&transient_text).unwrap();
        let transient_id = transient_json["id"].as_str().unwrap();
        assert!(store.get_response(transient_id).unwrap().is_none());

        server.abort();
    }

    #[tokio::test]
    async fn approve_without_session_skips_store_and_invalid_inputs_return_400() {
        let fixture = responses_fixture().await;
        let client = test_client();

        let approve = client
            .post(format!("{}/v1/responses", fixture.base))
            .bearer_auth("responses-token")
            .json(&json!({ "input": "/approve once" }))
            .send()
            .await
            .unwrap();
        assert_eq!(approve.status(), StatusCode::OK);
        let approve_body: Value = approve.json().await.unwrap();
        assert_eq!(
            approve_body["output_text"],
            "No approval prompt is pending."
        );
        let approve_id = approve_body["id"].as_str().unwrap();
        assert!(fixture.store.get_response(approve_id).unwrap().is_none());

        for bad_input in [
            json!("hello\0world"),
            json!([{"role": "user", "content": "hi\0there"}]),
            json!([{"role": "user", "content": [{"type": "input_text", "text": "a\0b"}]}]),
            json!([{"role": "user", "content": [{"type": "input_text", "text": "  \n\t "}]}]),
            json!([
                {"role": "user", "content": "   "},
                {"role": "user", "content": " \t "}
            ]),
        ] {
            let response = client
                .post(format!("{}/v1/responses", fixture.base))
                .bearer_auth("responses-token")
                .json(&json!({ "input": bad_input }))
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::BAD_REQUEST,
                "input={bad_input}"
            );
        }
    }
}
