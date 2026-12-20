//! Loopback provider-failure and route-tally integration tests.

#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::post;
use axum::{Json, Router};
use hermes_core::Message;
use hermes_providers::diagnostics::{
    ProviderFailureClass, ProviderFailureVerdict, ProviderTurnTracker, scope_provider_turn,
};
use hermes_providers::types::{ChatRequest, LlmProvider};
use hermes_providers::{AnthropicProvider, CredentialPool, OpenAiCompatibleProvider, RetryConfig};
use hermes_providers::{FileCredentialReload, ProviderRoute};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::task::JoinHandle;
use zeroize::Zeroizing;

const RAW_MARKER: &str = "provider-body-marker-loopback-63c2";

#[derive(Clone)]
struct Reply {
    status: StatusCode,
    content_type: &'static str,
    body: String,
    retry_after: Option<u64>,
}

impl Reply {
    fn status(status: StatusCode, body: impl Into<String>) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: body.into(),
            retry_after: None,
        }
    }

    fn json(value: Value) -> Self {
        Self::status(StatusCode::OK, value.to_string())
    }

    fn sse(body: &str) -> Self {
        Self {
            status: StatusCode::OK,
            content_type: "text/event-stream",
            body: body.to_owned(),
            retry_after: None,
        }
    }

    fn with_reset(mut self, seconds: u64) -> Self {
        self.retry_after = Some(seconds);
        self
    }
}

#[derive(Clone)]
struct ServerState {
    replies: Arc<Mutex<std::collections::VecDeque<Reply>>>,
}

struct Server {
    address: SocketAddr,
    task: JoinHandle<()>,
}

impl Server {
    fn url(&self) -> String {
        format!("http://{}/v1", self.address)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn handler(
    State(state): State<ServerState>,
    headers: HeaderMap,
    Json(_body): Json<Value>,
) -> Response {
    let _authorization_present = headers.contains_key("authorization");
    let reply = state
        .replies
        .lock()
        .unwrap()
        .pop_front()
        .unwrap_or_else(|| Reply::status(StatusCode::INTERNAL_SERVER_ERROR, "missing reply"));
    let mut response = Response::builder()
        .status(reply.status)
        .header("content-type", reply.content_type);
    if let Some(seconds) = reply.retry_after {
        response = response.header("retry-after", seconds.to_string());
    }
    response.body(Body::from(reply.body)).unwrap()
}

async fn server(replies: Vec<Reply>) -> Server {
    let state = ServerState {
        replies: Arc::new(Mutex::new(replies.into_iter().collect())),
    };
    let app = Router::new()
        .route("/v1/chat/completions", post(handler))
        .route("/v1/messages", post(handler))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    Server { address, task }
}

#[derive(Clone, Copy)]
enum Wire {
    OpenAi,
    Anthropic,
}

fn provider(wire: Wire, server: &Server, max_retries: usize) -> Arc<dyn LlmProvider> {
    let retry = RetryConfig {
        max_retries,
        base_delay_ms: 1,
        max_delay_ms: 1,
    };
    let pool = CredentialPool::new(vec![Zeroizing::new("test-key".to_owned())]);
    match wire {
        Wire::OpenAi => Arc::new(
            OpenAiCompatibleProvider::new("openai-test", &server.url(), true, pool, retry).unwrap(),
        ),
        Wire::Anthropic => {
            Arc::new(AnthropicProvider::new(&server.url(), true, pool, retry).unwrap())
        }
    }
}

fn request(model: &str, stream: bool) -> ChatRequest {
    ChatRequest {
        model: model.to_owned(),
        messages: vec![Message::user("hello")],
        tools: Vec::new(),
        max_tokens: Some(16),
        temperature: None,
        stream,
        reasoning_effort: None,
        thinking_budget: None,
        tool_choice: None,
    }
}

async fn complete_scoped(
    tracker: &ProviderTurnTracker,
    provider: &dyn LlmProvider,
    request: &ChatRequest,
) -> hermes_core::HermesResult<hermes_providers::ChatResponse> {
    scope_provider_turn(tracker.clone(), provider.complete(request, None)).await
}

fn assert_typed_fields(verdict: &ProviderFailureVerdict) {
    let encoded = serde_json::to_string(verdict).unwrap();
    assert!(!encoded.contains(RAW_MARKER), "leaked fields: {encoded}");
    let keys = serde_json::to_value(verdict).unwrap();
    let object = keys.as_object().unwrap();
    assert_eq!(object.len(), 4);
    for key in [
        "failure_class",
        "failure_retryable",
        "failure_resets_at",
        "failure_attempts",
    ] {
        assert!(object.contains_key(key));
    }
}

#[tokio::test]
async fn real_http_errors_use_the_closed_taxonomy_without_body_text() {
    let cases = [
        (429, "slow down", ProviderFailureClass::RateLimit),
        (402, "payment required", ProviderFailureClass::Billing),
        (401, "bad credential", ProviderFailureClass::Auth),
        (500, "internal failure", ProviderFailureClass::ServerError),
        (503, "busy", ProviderFailureClass::Overloaded),
        (
            400,
            "context length exceeded",
            ProviderFailureClass::ContextOverflow,
        ),
        (400, "invalid request", ProviderFailureClass::Format),
        (400, "content_filter", ProviderFailureClass::ContentPolicy),
    ];
    for wire in [Wire::OpenAi, Wire::Anthropic] {
        for (status, text, expected) in &cases {
            let server = server(vec![Reply::status(
                StatusCode::from_u16(*status).unwrap(),
                format!("{text}: {RAW_MARKER}"),
            )])
            .await;
            let provider = provider(wire, &server, 0);
            let tracker = ProviderTurnTracker::new();
            let error = complete_scoped(&tracker, provider.as_ref(), &request("model", false))
                .await
                .unwrap_err();
            assert!(error.to_string().contains(RAW_MARKER));
            let verdict = tracker.latest_failure().unwrap();
            assert_eq!(verdict.failure_class, *expected);
            assert_eq!(verdict.failure_retryable, expected.is_retryable());
            assert_eq!(verdict.failure_attempts, 1);
            assert_typed_fields(&verdict);
        }
    }
}

#[tokio::test]
async fn retry_after_is_an_epoch_and_tally_outlives_retry_budget_resets() {
    let reply = Reply::status(StatusCode::TOO_MANY_REQUESTS, "limited").with_reset(90);
    let server = server(vec![reply.clone(), reply.clone(), reply.clone(), reply]).await;
    let provider = provider(Wire::OpenAi, &server, 1);
    let tracker = ProviderTurnTracker::new();
    let before = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();

    for _ in 0..2 {
        let error = complete_scoped(&tracker, provider.as_ref(), &request("model", false))
            .await
            .unwrap_err();
        assert!(matches!(error, hermes_core::HermesError::Provider(_)));
    }

    let verdict = tracker.latest_failure().unwrap();
    let after = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    assert_eq!(verdict.failure_class, ProviderFailureClass::RateLimit);
    assert_eq!(verdict.failure_attempts, 4);
    let reset = verdict.failure_resets_at.unwrap();
    assert!(reset >= before.saturating_add(89));
    assert!(reset <= after.saturating_add(91));
}

#[tokio::test]
async fn http_200_refusal_counts_a_preceding_429_on_both_wires() {
    for wire in [Wire::OpenAi, Wire::Anthropic] {
        let success = match wire {
            Wire::OpenAi => Reply::json(json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "refusal": RAW_MARKER
                    },
                    "finish_reason": "stop"
                }]
            })),
            Wire::Anthropic => Reply::json(json!({
                "content": [{"type": "text", "text": RAW_MARKER}],
                "stop_reason": "refusal"
            })),
        };
        let server = server(vec![
            Reply::status(StatusCode::TOO_MANY_REQUESTS, RAW_MARKER).with_reset(30),
            success,
        ])
        .await;
        let provider = provider(wire, &server, 1);
        let tracker = ProviderTurnTracker::new();

        let response = complete_scoped(&tracker, provider.as_ref(), &request("model", false))
            .await
            .unwrap();

        assert!(matches!(
            response.finish_reason.as_str(),
            "content_filter" | "refusal"
        ));
        let verdict = tracker.latest_failure().unwrap();
        assert_eq!(verdict.failure_class, ProviderFailureClass::ContentPolicy);
        assert!(!verdict.failure_retryable);
        assert_eq!(verdict.failure_attempts, 2);
        assert_eq!(verdict.failure_resets_at, None);
        assert_typed_fields(&verdict);
    }
}

#[tokio::test]
async fn streaming_refusal_finish_reason_reaches_response_and_shared_tally() {
    let cases = [
        (
            Wire::OpenAi,
            Reply::sse(concat!(
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"content_filter\"}]}\n\n",
                "data: [DONE]\n\n"
            )),
            "content_filter",
        ),
        (
            Wire::Anthropic,
            Reply::sse(concat!(
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            )),
            "refusal",
        ),
    ];
    for (wire, success, expected_reason) in cases {
        let server = server(vec![success]).await;
        let provider = provider(wire, &server, 0);
        let tracker = ProviderTurnTracker::new();

        let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
        let response = scope_provider_turn(
            tracker.clone(),
            provider.complete(&request("model", true), Some(sender)),
        )
        .await
        .unwrap();

        assert_eq!(response.finish_reason, expected_reason);
        assert!(matches!(
            receiver.recv().await,
            Some(hermes_providers::StreamChunk::Done { finish_reason }) if finish_reason == expected_reason
        ));
        let verdict = tracker.latest_failure().unwrap();
        assert_eq!(verdict.failure_class, ProviderFailureClass::ContentPolicy);
        assert_eq!(verdict.failure_attempts, 1);
    }
}

#[tokio::test]
async fn second_rejected_rotated_credential_is_auth_permanent() {
    let directory = TempDir::new().unwrap();
    let path = directory.path().join("replacement-key");
    std::fs::write(&path, "replacement-key").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let server = server(vec![
        Reply::status(StatusCode::UNAUTHORIZED, RAW_MARKER),
        Reply::status(StatusCode::UNAUTHORIZED, RAW_MARKER),
    ])
    .await;
    let provider = OpenAiCompatibleProvider::new(
        "openai-test",
        &server.url(),
        true,
        CredentialPool::new(vec![Zeroizing::new("stale-key".to_owned())]),
        RetryConfig {
            max_retries: 0,
            base_delay_ms: 1,
            max_delay_ms: 1,
        },
    )
    .unwrap()
    .with_credential_reload(Arc::new(
        FileCredentialReload::new(&path, "OPENAI_API_KEY").unwrap(),
    ));
    let tracker = ProviderTurnTracker::new();

    let error = complete_scoped(&tracker, &provider, &request("model", false))
        .await
        .unwrap_err();

    assert!(error.to_string().contains("401"));
    let verdict = tracker.latest_failure().unwrap();
    assert_eq!(verdict.failure_class, ProviderFailureClass::AuthPermanent);
    assert_eq!(verdict.failure_attempts, 2);
    assert!(!verdict.failure_retryable);
    assert_typed_fields(&verdict);
}

#[tokio::test]
async fn changing_model_route_restarts_real_transport_tally() {
    let server = server(vec![
        Reply::status(StatusCode::BAD_REQUEST, "bad one"),
        Reply::status(StatusCode::BAD_REQUEST, "bad two"),
        Reply::status(StatusCode::BAD_REQUEST, "bad three"),
    ])
    .await;
    let provider = provider(Wire::OpenAi, &server, 0);
    let tracker = ProviderTurnTracker::new();

    for (model, expected) in [("model-a", 1), ("model-b", 1), ("model-a", 1)] {
        let error = complete_scoped(&tracker, provider.as_ref(), &request(model, false))
            .await
            .unwrap_err();
        assert!(matches!(error, hermes_core::HermesError::Provider(_)));
        assert_eq!(tracker.latest_failure().unwrap().failure_attempts, expected);
    }

    let route = ProviderRoute::new("unused", "unused");
    assert_eq!(route.provider(), "unused");
    assert_eq!(route.model(), "unused");
}

#[tokio::test]
async fn streaming_refusal_followed_by_midstream_error_counts_as_one_attempt() {
    let cases = [
        (
            Wire::OpenAi,
            Reply::sse(concat!(
                "data: {\"choices\":[{\"delta\":{\"refusal\":\"blocked\"},\"finish_reason\":\"content_filter\"}]}\n\n",
                "data: {malformed-json\n\n"
            )),
        ),
        (
            Wire::OpenAi,
            Reply::sse(concat!(
                "data: {\"choices\":[{\"delta\":{\"refusal\":\"blocked\"}}]}\n\n",
                "data: {\"error\":{\"message\":\"mid-stream failure\"}}\n\n"
            )),
        ),
        (
            Wire::Anthropic,
            Reply::sse(concat!(
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
                "data: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"mid-stream failure\"}}\n\n"
            )),
        ),
        (
            Wire::Anthropic,
            Reply::sse(concat!(
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
                "data: {malformed-json\n\n"
            )),
        ),
    ];
    for (wire, reply) in cases {
        let server = server(vec![reply]).await;
        let provider = provider(wire, &server, 0);
        let tracker = ProviderTurnTracker::new();

        let error = complete_scoped(&tracker, provider.as_ref(), &request("model", true))
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            hermes_core::HermesError::Provider(_) | hermes_core::HermesError::Protocol(_)
        ));

        let verdict = tracker.latest_failure().unwrap();
        assert_eq!(verdict.failure_class, ProviderFailureClass::Protocol);
        assert!(!verdict.failure_retryable);
        assert_eq!(
            verdict.failure_attempts, 1,
            "one HTTP streaming attempt must not be double-counted"
        );
        assert_eq!(verdict.failure_resets_at, None);
        assert_typed_fields(&verdict);
    }
}

#[tokio::test]
async fn overloaded_503_and_529_capture_advertised_retry_after_reset() {
    for wire in [Wire::OpenAi, Wire::Anthropic] {
        for status_code in [503_u16, 529_u16] {
            let reply = Reply::status(StatusCode::from_u16(status_code).unwrap(), "overloaded")
                .with_reset(30);
            let server = server(vec![reply]).await;
            let provider = provider(wire, &server, 0);
            let tracker = ProviderTurnTracker::new();
            let before = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();

            let error = complete_scoped(&tracker, provider.as_ref(), &request("model", false))
                .await
                .unwrap_err();
            assert!(matches!(error, hermes_core::HermesError::Provider(_)));

            let after = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            let verdict = tracker.latest_failure().unwrap();
            assert_eq!(verdict.failure_class, ProviderFailureClass::Overloaded);
            assert!(verdict.failure_retryable);
            assert_eq!(verdict.failure_attempts, 1);
            let reset = verdict.failure_resets_at.unwrap();
            assert!(reset >= before.saturating_add(29));
            assert!(reset <= after.saturating_add(31));
            assert_typed_fields(&verdict);
        }
    }
}
