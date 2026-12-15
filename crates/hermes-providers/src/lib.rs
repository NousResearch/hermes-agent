//! LLM provider transports, model catalog, credential pooling, and routing for Hermes.

#![forbid(unsafe_code)]

use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use reqwest::Client;

pub mod anthropic;
pub mod catalog;
pub mod credential_reload;
pub mod diagnostics;
pub mod failure;
pub mod openai;
pub mod pool;
pub mod router;
pub mod types;

pub use anthropic::AnthropicProvider;
pub use catalog::{ModelCatalog, ModelInfo};
pub use credential_reload::{CredentialReload, FileCredentialReload, SecretStoreCredentialReload};
pub use failure::{
    ProviderFailureClass, ProviderFailureVerdict, ProviderTurnTracker, RouteAttemptTally,
    TurnFailureFields,
};
pub use openai::OpenAiCompatibleProvider;
pub use pool::{
    CredentialPool, LIVE_RETRY_WAIT_CAP, PooledCredential, RetryConfig, compute_backoff,
    is_retryable_status,
};
pub use router::{AuxiliaryTask, ProviderRoute, ProviderRouter};
pub use types::{
    ChatRequest, ChatResponse, ChunkSender, LlmProvider, MockProvider, ProviderError, StreamChunk,
    ToolDefinition,
};

const PROVIDER_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
const PROVIDER_TCP_KEEPALIVE: Duration = Duration::from_secs(20);
const PROVIDER_POOL_MAX_IDLE_PER_HOST: usize = 20;

/// Build the hardened HTTP client shared by provider transports.
///
/// Redirects are disabled, connections time out after 30 seconds, and whole
/// requests time out after five minutes. Idle pooled sockets and TCP keep-alive
/// probes use the same 20-second bound as upstream's conservative proxy-safe
/// policy, with at most 20 idle sockets retained per host. Client construction
/// never panics; a builder failure is surfaced as [`HermesError::Provider`].
pub(crate) fn build_hardened_client() -> HermesResult<Client> {
    hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(300))
        .pool_idle_timeout(PROVIDER_POOL_IDLE_TIMEOUT)
        .pool_max_idle_per_host(PROVIDER_POOL_MAX_IDLE_PER_HOST)
        .tcp_keepalive(PROVIDER_TCP_KEEPALIVE)
        .build()
        .map_err(|error| {
            HermesError::Provider(format!("failed to build hardened HTTP client: {error}"))
        })
}

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::needless_pass_by_value,
    clippy::field_reassign_with_default,
    dead_code
)]
mod tests {
    use std::collections::VecDeque;
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex};

    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, StatusCode};
    use axum::response::Response;
    use axum::routing::post;
    use axum::{Json, Router};
    use hermes_core::{
        AuxiliaryRouteConfig, HermesConfig, HermesError, Message, SecretScope, TokenUsage, ToolCall,
    };
    use serde_json::{Value, json};
    use tokio::task::JoinHandle;
    use zeroize::Zeroizing;

    use super::*;

    #[derive(Clone)]
    struct Reply {
        status: StatusCode,
        content_type: &'static str,
        body: String,
        retry_after: Option<Duration>,
    }

    #[derive(Debug)]
    struct CapturedRequest {
        uri: String,
        authorization: Option<String>,
        api_key: Option<String>,
        anthropic_version: Option<String>,
        body: Value,
    }

    #[derive(Clone)]
    struct MockState {
        replies: Arc<Mutex<VecDeque<Reply>>>,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
    }

    struct TestServer {
        address: SocketAddr,
        requests: Arc<Mutex<Vec<CapturedRequest>>>,
        task: JoinHandle<()>,
    }

    impl TestServer {
        fn base_url(&self, path: &str) -> String {
            format!("http://{}{path}", self.address)
        }

        fn requests(&self) -> Vec<CapturedRequest> {
            self.requests.lock().unwrap().drain(..).collect()
        }
    }

    impl Drop for TestServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl CapturedRequest {
        fn clone_without_body(&self) -> Self {
            Self {
                uri: self.uri.clone(),
                authorization: self.authorization.clone(),
                api_key: self.api_key.clone(),
                anthropic_version: self.anthropic_version.clone(),
                body: Value::Null,
            }
        }
    }

    async fn mock_handler(
        State(state): State<MockState>,
        uri: axum::http::Uri,
        headers: HeaderMap,
        Json(body): Json<Value>,
    ) -> Response {
        let header = |name: &str| {
            headers
                .get(name)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
        };
        state.requests.lock().unwrap().push(CapturedRequest {
            uri: uri.to_string(),
            authorization: header("authorization"),
            api_key: header("x-api-key"),
            anthropic_version: header("anthropic-version"),
            body,
        });
        let reply = {
            let mut replies = state.replies.lock().unwrap();
            if replies.len() == 1 {
                replies.front().cloned()
            } else {
                replies.pop_front()
            }
        };
        let reply = reply.unwrap_or_else(|| Reply {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            content_type: "application/json",
            body: json!({"error": "test server ran out of replies"}).to_string(),
            retry_after: None,
        });
        let mut response = Response::builder()
            .status(reply.status)
            .header("content-type", reply.content_type);
        if let Some(retry_after) = reply.retry_after {
            response = response.header("retry-after", retry_after.as_secs().to_string());
        }
        response.body(Body::from(reply.body)).unwrap()
    }

    async fn spawn_server(path: &str, replies: Vec<Reply>) -> TestServer {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let state = MockState {
            replies: Arc::new(Mutex::new(replies.into_iter().collect())),
            requests: Arc::clone(&requests),
        };
        let app = Router::new()
            .route(path, post(mock_handler))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        TestServer {
            address,
            requests,
            task,
        }
    }

    fn json_reply(value: Value) -> Reply {
        Reply {
            status: StatusCode::OK,
            content_type: "application/json",
            body: value.to_string(),
            retry_after: None,
        }
    }

    fn status_reply(status: StatusCode, body: &str) -> Reply {
        Reply {
            status,
            content_type: "application/json",
            body: body.to_owned(),
            retry_after: None,
        }
    }

    fn long_rate_limit_reply() -> Reply {
        Reply {
            retry_after: Some(Duration::from_secs(600)),
            ..status_reply(StatusCode::TOO_MANY_REQUESTS, "limited")
        }
    }

    fn sse_reply(body: &str) -> Reply {
        Reply {
            status: StatusCode::OK,
            content_type: "text/event-stream",
            body: body.to_owned(),
            retry_after: None,
        }
    }

    fn assert_strict_anthropic_alternation(messages: &[Value]) {
        let roles = messages
            .iter()
            .filter_map(|message| message.get("role").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(roles.first().copied(), Some("user"));
        for pair in roles.windows(2) {
            assert_ne!(pair[0], pair[1], "adjacent messages repeated a role");
        }
    }

    fn request(stream: bool) -> ChatRequest {
        ChatRequest {
            model: "test-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: Some(128),
            stream,
        }
    }

    fn pool(keys: &[&str]) -> CredentialPool {
        CredentialPool::new(
            keys.iter()
                .map(|key| Zeroizing::new((*key).to_owned()))
                .collect(),
        )
    }

    fn retry() -> RetryConfig {
        RetryConfig {
            max_retries: 2,
            ..RetryConfig::default()
        }
    }

    fn openai(server: &TestServer, keys: &[&str]) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::new(
            "openai-test",
            &server.base_url("/v1"),
            true,
            pool(keys),
            retry(),
        )
        .unwrap()
    }

    fn anthropic(server: &TestServer, keys: &[&str]) -> AnthropicProvider {
        AnthropicProvider::new(&server.base_url("/v1"), true, pool(keys), retry()).unwrap()
    }

    fn openai_json(content: &str) -> Value {
        json!({
            "choices": [{
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}
        })
    }

    #[tokio::test]
    async fn openai_json_parses_content_reasoning_tools_and_usage() {
        let response = json!({
            "choices": [{"message": {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "because",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"rust\"}"}
                }]
            }}],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2}
            }
        });
        let server = spawn_server("/v1/chat/completions", vec![json_reply(response)]).await;
        let provider = openai(&server, &["sk-json-abcdefghijklmnop"]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "answer");
        assert_eq!(result.message.reasoning.as_deref(), Some("because"));
        assert_eq!(result.message.tool_calls[0].name, "lookup");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
        assert_eq!(result.usage.input_tokens, 11);
        assert_eq!(result.usage.output_tokens, 7);
        assert_eq!(result.usage.cache_read_tokens, 3);
        assert_eq!(result.usage.reasoning_tokens, 2);
    }

    #[tokio::test]
    async fn openai_preserves_tool_result_id_and_name() {
        let server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let provider = openai(&server, &["sk-tool-abcdefghijklmnop"]);
        let mut req = request(false);
        req.messages = vec![
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "call_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "a.txt"}),
                }],
            ),
            Message::tool_result("call_9", "read_file", "contents"),
        ];
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        let messages = requests[0].body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["tool_calls"][0]["id"], "call_9");
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            "{\"path\":\"a.txt\"}"
        );
        assert_eq!(messages[1]["role"], "tool");
        assert_eq!(messages[1]["tool_call_id"], "call_9");
        assert_eq!(messages[1]["name"], "read_file");
        assert_eq!(messages[1]["content"], "contents");
    }

    #[tokio::test]
    async fn openai_serializes_tool_definitions() {
        let server =
            spawn_server("/v1/chat/completions", vec![json_reply(openai_json("ok"))]).await;
        let provider = openai(&server, &["sk-schema-abcdefghijklmnop"]);
        let mut req = request(false);
        req.tools.push(ToolDefinition {
            name: "weather".to_owned(),
            description: "Read weather".to_owned(),
            parameters: json!({"type": "object", "properties": {}}),
        });
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].body["tools"][0]["type"], "function");
        assert_eq!(requests[0].body["tools"][0]["function"]["name"], "weather");
        assert_eq!(requests[0].body["stream"], false);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some("Bearer sk-schema-abcdefghijklmnop")
        );
    }

    #[tokio::test]
    async fn openai_sse_streams_text_reasoning_and_usage() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\",\"reasoning_content\":\"think\"}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n",
        );
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(body)]).await;
        let provider = openai(&server, &["sk-stream-abcdefghijklmnop"]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let result = provider.complete(&request(true), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "Hello");
        assert_eq!(result.message.reasoning.as_deref(), Some("think"));
        assert_eq!(result.usage.input_tokens, 5);
        let mut deltas = String::new();
        let mut reasoning = String::new();
        let mut done = false;
        while let Ok(chunk) = rx.try_recv() {
            match chunk {
                StreamChunk::TextDelta(t) => deltas.push_str(&t),
                StreamChunk::ReasoningDelta(r) => reasoning.push_str(&r),
                StreamChunk::Done { .. } => done = true,
                _ => {}
            }
        }
        assert_eq!(deltas, "Hello");
        assert_eq!(reasoning, "think");
        assert!(done);
        let requests = server.requests();
        assert_eq!(requests[0].body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn openai_sse_assembles_fragmented_tool_calls() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read_\",\"arguments\":\"{\\\"path\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"file\",\"arguments\":\":\\\"a.txt\\\"}\"}}]}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(body)]).await;
        let provider = openai(&server, &["sk-fragments-abcdefghijklmnop"]);
        let result = provider.complete(&request(true), None).await.unwrap();
        assert_eq!(result.message.tool_calls.len(), 1);
        assert_eq!(result.message.tool_calls[0].id, "call_1");
        assert_eq!(result.message.tool_calls[0].name, "read_file");
        assert_eq!(
            result.message.tool_calls[0].arguments,
            json!({"path": "a.txt"})
        );
    }

    #[tokio::test]
    async fn openai_rejects_oversized_newline_less_sse_frame() {
        let body = "x".repeat(4 * 1024 * 1024 + 1);
        let server = spawn_server("/v1/chat/completions", vec![sse_reply(&body)]).await;
        let provider = openai(&server, &["sk-oversized-abcdefghijklmnop"]);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)));
        assert!(error.to_string().contains("maximum buffer size"));
    }

    #[tokio::test]
    async fn openai_retries_429_and_rotates_the_key() {
        let first = "sk-first-abcdefghijklmnop";
        let second = "sk-second-abcdefghijklmnop";
        let replies = vec![
            status_reply(StatusCode::TOO_MANY_REQUESTS, "{\"error\":\"limited\"}"),
            json_reply(openai_json("rotated")),
        ];
        let server = spawn_server("/v1/chat/completions", replies).await;
        let provider = openai(&server, &[first, second]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {first}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {second}").as_str())
        );
    }

    #[tokio::test]
    async fn first_long_429_keeps_the_only_usable_endpoint_key_selectable() {
        let current = "sk-azure-abcdefghijklmnop";
        let server = spawn_server(
            "/v1/chat/completions",
            vec![long_rate_limit_reply(), json_reply(openai_json("retried"))],
        )
        .await;
        let base_url = server.base_url("/v1");
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new(current.to_owned())).with_base_url(&base_url),
            PooledCredential::new(Zeroizing::new("sk-public-abcdefghijklmnop".to_owned()))
                .with_base_url("https://public.example.test/v1"),
        ]);
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            pool,
            RetryConfig {
                max_retries: 1,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "retried");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert!(requests.iter().all(|request| {
            request.authorization.as_deref() == Some(format!("Bearer {current}").as_str())
        }));
    }

    #[tokio::test]
    async fn first_long_429_rotates_only_to_a_usable_endpoint_sibling() {
        let current = "sk-current-abcdefghijklmnop";
        let sibling = "sk-sibling-abcdefghijklmnop";
        let server = spawn_server(
            "/v1/chat/completions",
            vec![long_rate_limit_reply(), json_reply(openai_json("rotated"))],
        )
        .await;
        let base_url = server.base_url("/v1");
        let pool = CredentialPool::from_credentials(vec![
            PooledCredential::new(Zeroizing::new(current.to_owned())).with_base_url(&base_url),
            PooledCredential::new(Zeroizing::new(sibling.to_owned())).with_base_url(&base_url),
        ]);
        let provider = OpenAiCompatibleProvider::new(
            "openai-test",
            &base_url,
            true,
            pool,
            RetryConfig {
                max_retries: 1,
                base_delay_ms: 1,
                max_delay_ms: 1,
            },
        )
        .unwrap();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {current}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {sibling}").as_str())
        );
    }

    #[tokio::test]
    async fn openai_does_not_retry_400_and_redacts_error_secrets() {
        let secret = "sk-leaked-abcdefghijklmnop";
        let body = json!({"error": format!("bad credential {secret}")}).to_string();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![status_reply(StatusCode::BAD_REQUEST, &body)],
        )
        .await;
        let provider = openai(&server, &["sk-request-abcdefghijklmnop"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(!error.to_string().contains(secret));
        assert!(error.to_string().contains("[REDACTED]"));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn openai_401_rotated_file_key_succeeds_on_one_immediate_retry() {
        let stale = "sk-stale-file-abcdefghijklmnop";
        let rotated = "sk-rotated-file-abcdefghijklmnop";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        std::fs::write(&path, format!("{rotated}\n")).unwrap();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("rotated successfully")),
            ],
        )
        .await;
        let provider = openai(&server, &[stale]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
        ));

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated successfully");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].authorization.as_deref(),
            Some(format!("Bearer {stale}").as_str())
        );
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some(format!("Bearer {rotated}").as_str())
        );
    }

    #[tokio::test]
    async fn openai_401_unchanged_file_key_fails_without_retrying() {
        let stale = "sk-unchanged-file-abcdefghijklmnop";
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        std::fs::write(&path, stale).unwrap();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &[stale]).with_credential_reload(Arc::new(
            FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
        ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn openai_401_empty_file_key_fails_without_retrying() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        std::fs::write(&path, "\n").unwrap();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-nonempty-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        assert_eq!(server.requests().len(), 1);
    }

    struct CancelOnReload {
        cancel: tokio::sync::watch::Sender<bool>,
        replacement: Zeroizing<String>,
    }

    impl std::fmt::Debug for CancelOnReload {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("CancelOnReload([REDACTED])")
        }
    }

    #[async_trait::async_trait]
    impl CredentialReload for CancelOnReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            self.cancel.send_replace(true);
            Ok(Some(self.replacement.clone()))
        }
    }

    #[tokio::test]
    async fn openai_401_cancelled_turn_does_not_retry() {
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let reload = CancelOnReload {
            cancel: cancel_tx,
            replacement: Zeroizing::new("sk-cancel-reload-abcdefghijklmnop".to_owned()),
        };
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-cancel-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(reload));

        let error = provider
            .complete_with_cancellation(&request(false), None, cancel_rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(server.requests().len(), 1);
    }

    #[tokio::test]
    async fn openai_401_retry_stays_on_the_approved_endpoint() {
        let approved = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(openai_json("approved route")),
            ],
        )
        .await;
        let decoy = spawn_server(
            "/v1/chat/completions",
            vec![json_reply(openai_json("wrong route"))],
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        std::fs::write(&path, "sk-route-rotated-abcdefghijklmnop").unwrap();
        let provider = openai(&approved, &["sk-route-stale-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));
        let approved_endpoint = provider.endpoint().to_owned();

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "approved route");
        assert_eq!(provider.endpoint(), approved_endpoint);
        let requests = approved.requests();
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|request| request.uri == "/v1/chat/completions")
        );
        assert!(decoy.requests().is_empty());
    }

    #[tokio::test]
    async fn openai_401_rotated_retry_is_strictly_bounded_to_one() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("nous-key");
        std::fs::write(&path, "sk-second-rejected-abcdefghijklmnop").unwrap();
        let server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "first rejected"),
                status_reply(StatusCode::UNAUTHORIZED, "second rejected"),
                json_reply(openai_json("must not be reached")),
            ],
        )
        .await;
        let provider = openai(&server, &["sk-first-rejected-abcdefghijklmnop"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&path, "NOUS_API_KEY").unwrap(),
            ));

        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("401"));
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[1].authorization.as_deref(),
            Some("Bearer sk-second-rejected-abcdefghijklmnop")
        );
    }

    #[tokio::test]
    async fn anthropic_401_rotated_file_key_retries_once_on_same_route() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("anthropic-key");
        std::fs::write(&path, "anthropic-rotated-file-key\n").unwrap();
        let server = spawn_server(
            "/v1/messages",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                json_reply(json!({"content": [{"type": "text", "text": "rotated"}]})),
            ],
        )
        .await;
        let provider = anthropic(&server, &["anthropic-stale-file-key"]).with_credential_reload(
            Arc::new(FileCredentialReload::new(&path, "ANTHROPIC_API_KEY").unwrap()),
        );

        let response = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(response.message.content, "rotated");
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0].api_key.as_deref(),
            Some("anthropic-stale-file-key")
        );
        assert_eq!(
            requests[1].api_key.as_deref(),
            Some("anthropic-rotated-file-key")
        );
        assert!(requests.iter().all(|request| request.uri == "/v1/messages"));
    }

    #[tokio::test]
    async fn streaming_401_rotates_once_without_duplicate_chunks_on_openai_and_anthropic() {
        let directory = tempfile::tempdir().unwrap();
        let openai_path = directory.path().join("openai-stream-key");
        std::fs::write(&openai_path, "openai-stream-rotated\n").unwrap();
        let openai_sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"stream\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: [DONE]\n\n"
        );
        let openai_server = spawn_server(
            "/v1/chat/completions",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                sse_reply(openai_sse),
            ],
        )
        .await;
        let openai_provider = openai(&openai_server, &["openai-stream-stale"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&openai_path, "OPENAI_API_KEY").unwrap(),
            ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let response = openai_provider
            .complete(&request(true), Some(tx))
            .await
            .unwrap();
        assert_eq!(response.message.content, "hello stream");
        let mut openai_deltas = Vec::new();
        while let Some(chunk) = rx.recv().await {
            if let StreamChunk::TextDelta(text) = chunk {
                openai_deltas.push(text);
            }
        }
        assert_eq!(openai_deltas, vec!["hello ", "stream"]);
        assert_eq!(openai_server.requests().len(), 2);

        let anthropic_path = directory.path().join("anthropic-stream-key");
        std::fs::write(&anthropic_path, "anthropic-stream-rotated\n").unwrap();
        let anthropic_sse = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5}}}\n\n",
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"alpha \"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"beta\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        let anthropic_server = spawn_server(
            "/v1/messages",
            vec![
                status_reply(StatusCode::UNAUTHORIZED, "stale"),
                sse_reply(anthropic_sse),
            ],
        )
        .await;
        let anthropic_provider = anthropic(&anthropic_server, &["anthropic-stream-stale"])
            .with_credential_reload(Arc::new(
                FileCredentialReload::new(&anthropic_path, "ANTHROPIC_API_KEY").unwrap(),
            ));
        let (tx, mut rx) = tokio::sync::mpsc::channel(16);
        let response = anthropic_provider
            .complete(&request(true), Some(tx))
            .await
            .unwrap();
        assert_eq!(response.message.content, "alpha beta");
        let mut anthropic_deltas = Vec::new();
        while let Some(chunk) = rx.recv().await {
            if let StreamChunk::TextDelta(text) = chunk {
                anthropic_deltas.push(text);
            }
        }
        assert_eq!(anthropic_deltas, vec!["alpha ", "beta"]);
        assert_eq!(anthropic_server.requests().len(), 2);
    }

    #[tokio::test]
    async fn isolated_profile_never_attaches_ambient_file_reload_and_local_falls_back_to_mad_router()
     {
        use crate::router::resolve_file_credential_reload;

        let directory = tempfile::tempdir().unwrap();
        let openai_file = directory.path().join("openai-key");
        let mad_router_file = directory.path().join("mad-router-key");
        std::fs::write(&openai_file, "ambient-openai-key\n").unwrap();
        std::fs::write(&mad_router_file, "rotated-mad-router-key\n").unwrap();

        let isolated = SecretScope::load(&directory.path().join("isolated.env"), false).unwrap();
        let attached = resolve_file_credential_reload("openai", "OPENAI_API_KEY", &isolated, |k| {
            (k == "OPENAI_API_KEY_FILE").then(|| openai_file.as_os_str().to_os_string())
        })
        .unwrap();
        assert!(attached.is_none());

        let default_scope = SecretScope::load(&directory.path().join("default.env"), true).unwrap();
        let local_reload =
            resolve_file_credential_reload("local", "LOCAL_API_KEY", &default_scope, |k| {
                (k == "MAD_ROUTER_API_KEY_FILE").then(|| mad_router_file.as_os_str().to_os_string())
            })
            .unwrap()
            .expect("local provider should fall back to MAD_ROUTER_API_KEY_FILE");
        let loaded = local_reload.reload().await.unwrap().unwrap();
        assert_eq!(loaded.as_str(), "rotated-mad-router-key");
    }

    #[tokio::test]
    async fn in_flight_credential_reload_cancels_immediately_when_stop_fires() {
        #[derive(Debug)]
        struct BlockingReload {
            started: Arc<tokio::sync::Notify>,
        }

        #[async_trait::async_trait]
        impl CredentialReload for BlockingReload {
            async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
                self.started.notify_one();
                std::future::pending().await
            }
        }

        let started = Arc::new(tokio::sync::Notify::new());
        let reload: Arc<dyn CredentialReload> = Arc::new(BlockingReload {
            started: Arc::clone(&started),
        });
        let server = spawn_server(
            "/v1/chat/completions",
            vec![status_reply(StatusCode::UNAUTHORIZED, "stale")],
        )
        .await;
        let provider = openai(&server, &["stale-key"]).with_credential_reload(reload);
        let (cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let cancel_task = tokio::spawn(async move {
            started.notified().await;
            let _ = cancel_tx.send(true);
        });
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            provider.complete_with_cancellation(&request(false), None, cancel_rx),
        )
        .await
        .expect("reload cancellation must not hang");
        cancel_task.await.unwrap();
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("cancelled"),
            "expected cancellation error, got: {error}"
        );
        assert_eq!(server.requests().len(), 1);
    }

    #[test]
    fn openai_rejects_private_urls_without_explicit_opt_in() {
        let result = OpenAiCompatibleProvider::new(
            "unsafe",
            "http://127.0.0.1:1234/v1",
            false,
            pool(&[]),
            RetryConfig::default(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn openai_accepts_an_already_resolved_endpoint() {
        let provider = OpenAiCompatibleProvider::new(
            "full",
            "https://example.com/v1/chat/completions",
            false,
            pool(&[]),
            RetryConfig::default(),
        )
        .unwrap();
        assert_eq!(
            provider.endpoint(),
            "https://example.com/v1/chat/completions"
        );
    }

    #[tokio::test]
    async fn anthropic_json_parses_tool_use_and_cache_usage() {
        let response = json!({
            "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "text", "text": "I'll look."},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "rust"}}
            ],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 4,
                "cache_read_input_tokens": 8,
                "cache_creation_input_tokens": 2
            }
        });
        let server = spawn_server("/v1/messages", vec![json_reply(response)]).await;
        let provider = anthropic(&server, &["anthropic-json-key"]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result.message.content, "I'll look.");
        assert_eq!(result.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(result.message.tool_calls[0].id, "toolu_1");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
        assert_eq!(result.usage.cache_read_tokens, 8);
        assert_eq!(result.usage.cache_write_tokens, 2);
    }

    #[tokio::test]
    async fn anthropic_lifts_system_and_sets_cache_control_and_headers() {
        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(
                json!({"content": [{"type": "text", "text": "ok"}]}),
            )],
        )
        .await;
        let key = "anthropic-cache-key";
        let provider = anthropic(&server, &[key]);
        let mut req = request(false);
        req.messages = vec![
            Message::system("first"),
            Message::system("second"),
            Message::user("hi"),
        ];
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        assert_eq!(requests[0].api_key.as_deref(), Some(key));
        assert_eq!(requests[0].anthropic_version.as_deref(), Some("2023-06-01"));
        assert_eq!(requests[0].body["system"][0]["text"], "first\n\nsecond");
        assert_eq!(
            requests[0].body["system"][0]["cache_control"]["type"],
            "ephemeral"
        );
        assert_eq!(requests[0].body["messages"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn anthropic_maps_tool_calls_and_tool_results() {
        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(
                json!({"content": [{"type": "text", "text": "ok"}]}),
            )],
        )
        .await;
        let provider = anthropic(&server, &["anthropic-tools-key"]);
        let mut req = request(false);
        req.messages = vec![
            Message::assistant(
                "checking",
                None,
                vec![ToolCall {
                    id: "toolu_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "b.txt"}),
                }],
            ),
            Message::tool_result("toolu_9", "read_file", "contents"),
        ];
        req.tools.push(ToolDefinition {
            name: "read_file".to_owned(),
            description: "Read a file".to_owned(),
            parameters: json!({"type": "object"}),
        });
        provider.complete(&req, None).await.unwrap();
        let requests = server.requests();
        let messages = requests[0].body["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"][1]["type"], "tool_use");
        assert_eq!(messages[0]["content"][1]["input"]["path"], "b.txt");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[1]["content"][0]["type"], "tool_result");
        assert_eq!(messages[1]["content"][0]["tool_use_id"], "toolu_9");
        assert_eq!(
            requests[0].body["tools"][0]["input_schema"]["type"],
            "object"
        );
    }

    #[test]
    fn anthropic_coalesces_parallel_tool_results_into_one_user_message() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("run both reads"),
            Message::assistant(
                "",
                None,
                vec![
                    ToolCall {
                        id: "toolu_1".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: json!({"path": "a.txt"}),
                    },
                    ToolCall {
                        id: "toolu_2".to_owned(),
                        name: "read_file".to_owned(),
                        arguments: json!({"path": "b.txt"}),
                    },
                ],
            ),
            Message::tool_result("toolu_1", "read_file", "one"),
            Message::tool_result("toolu_2", "read_file", "two"),
        ];
        let body = anthropic::request_body(&req);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[2]["role"], "user");
        let blocks = messages[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert!(blocks.iter().all(|block| block["type"] == "tool_result"));
        assert_eq!(blocks[0]["tool_use_id"], "toolu_1");
        assert_eq!(blocks[1]["tool_use_id"], "toolu_2");
    }

    #[test]
    fn anthropic_coalesces_tool_result_and_steer_into_one_user_message() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("inspect the file"),
            Message::assistant(
                "",
                None,
                vec![ToolCall {
                    id: "toolu_9".to_owned(),
                    name: "read_file".to_owned(),
                    arguments: json!({"path": "a.txt"}),
                }],
            ),
            Message::tool_result("toolu_9", "read_file", "contents"),
            Message::user("/steer inspect b.txt instead"),
        ];
        let body = anthropic::request_body(&req);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 3);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[2]["role"], "user");
        let blocks = messages[2]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "tool_result");
        assert_eq!(blocks[0]["tool_use_id"], "toolu_9");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "/steer inspect b.txt instead");
    }

    #[test]
    fn anthropic_coalesces_consecutive_user_messages() {
        let mut req = request(false);
        req.messages = vec![
            Message::user("first"),
            Message::user("second"),
            Message::assistant("acknowledged", None, Vec::new()),
        ];
        let body = anthropic::request_body(&req);
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 2);
        assert_strict_anthropic_alternation(messages);
        assert_eq!(messages[0]["role"], "user");
        let blocks = messages[0]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "first");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "second");
    }

    #[tokio::test]
    async fn anthropic_rejects_oversized_newline_less_sse_frame() {
        let body = "x".repeat(4 * 1024 * 1024 + 1);
        let server = spawn_server("/v1/messages", vec![sse_reply(&body)]).await;
        let provider = anthropic(&server, &["anthropic-oversized-key"]);
        let error = provider.complete(&request(true), None).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)));
        assert!(error.to_string().contains("maximum buffer size"));
    }

    #[tokio::test]
    async fn anthropic_sse_handles_deltas_message_delta_and_stop() {
        let body = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":0}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":3}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = spawn_server("/v1/messages", vec![sse_reply(body)]).await;
        let provider = anthropic(&server, &["anthropic-stream-key"]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        let result = provider.complete(&request(true), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "Hello");
        assert_eq!(result.message.reasoning.as_deref(), Some("plan"));
        assert_eq!(result.usage.input_tokens, 12);
        assert_eq!(result.usage.output_tokens, 3);
        let mut saw_done = false;
        while let Ok(chunk) = rx.try_recv() {
            if matches!(chunk, StreamChunk::Done { .. }) {
                saw_done = true;
            }
        }
        assert!(saw_done);
    }

    #[tokio::test]
    async fn anthropic_sse_assembles_input_json_deltas() {
        let body = concat!(
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"q\\\":\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"rust\\\"}\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let server = spawn_server("/v1/messages", vec![sse_reply(body)]).await;
        let provider = anthropic(&server, &["anthropic-tool-stream-key"]);
        let result = provider.complete(&request(true), None).await.unwrap();
        assert_eq!(result.message.tool_calls[0].id, "toolu_1");
        assert_eq!(result.message.tool_calls[0].name, "lookup");
        assert_eq!(result.message.tool_calls[0].arguments, json!({"q": "rust"}));
    }

    #[tokio::test]
    async fn anthropic_retries_429_and_redacts_terminal_errors() {
        let replies = vec![
            status_reply(StatusCode::TOO_MANY_REQUESTS, "limited"),
            status_reply(StatusCode::BAD_REQUEST, "api_key = abcdefghijkl"),
        ];
        let server = spawn_server("/v1/messages", replies).await;
        let provider = anthropic(&server, &["anthropic-first", "anthropic-second"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(!error.to_string().contains("abcdefghijkl"));
        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].api_key.as_deref(), Some("anthropic-first"));
        assert_eq!(requests[1].api_key.as_deref(), Some("anthropic-second"));
    }

    #[test]
    fn anthropic_rejects_ssrf_targets() {
        let result = AnthropicProvider::new(
            "http://169.254.169.254/v1",
            false,
            pool(&[]),
            RetryConfig::default(),
        );
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn invalid_success_json_is_a_protocol_error() {
        let server = spawn_server(
            "/v1/chat/completions",
            vec![json_reply(json!({"unexpected": true}))],
        )
        .await;
        let provider = openai(&server, &["sk-invalid-abcdefghijklmnop"]);
        let error = provider.complete(&request(false), None).await.unwrap_err();
        assert!(error.to_string().contains("choices"));
    }

    #[test]
    fn catalog_contains_models_and_estimates_cost() {
        let catalog = ModelCatalog::default();
        assert!(catalog.lookup("gpt-4o").is_some());
        let cost = catalog.estimate_cost_usd(
            "gpt-4o",
            TokenUsage {
                input_tokens: 1_000_000,
                output_tokens: 1_000_000,
                ..TokenUsage::default()
            },
        );
        assert!(cost > 0.0);
    }

    #[test]
    fn deepseek_1214_is_discoverable_through_openrouter_and_nous() {
        const MODEL_ID: &str = "deepseek/deepseek-v4.1-flash-1214";
        let catalog = ModelCatalog::default();

        for provider in ["openrouter", "nous"] {
            let models = catalog.list(Some(provider));
            let matching: Vec<_> = models
                .into_iter()
                .filter(|model| model.id == MODEL_ID)
                .collect();
            assert_eq!(matching.len(), 1, "missing {provider} catalog entry");
            let model = matching[0];
            assert_eq!(model.provider, provider);
            assert_eq!(model.context_window, 1_048_576);
            assert!(model.supports_tools);
            assert!(model.supports_reasoning);
            assert_eq!(model.input_cost_per_mtok, 0.0);
            assert_eq!(model.output_cost_per_mtok, 0.0);

            let qualified = format!("{provider}/{MODEL_ID}");
            let Some(discovered) = catalog.lookup(&qualified) else {
                panic!("failed to look up {qualified}");
            };
            assert_eq!(discovered, model);
        }
        assert_eq!(catalog.context_window_for(MODEL_ID), 1_048_576);
    }

    #[test]
    fn auxiliary_routes_honor_provider_and_model_overrides() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("small-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("openrouter".to_owned(), "small-model".to_owned())
        );
    }

    #[test]
    fn auxiliary_routes_fall_back_to_compression_and_primary_models() {
        let mut cfg = HermesConfig::default();
        cfg.model = "main-model".to_owned();
        cfg.compression.model = Some("compress-model".to_owned());
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression),
            ("openai".to_owned(), "compress-model".to_owned())
        );
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openai".to_owned(), "main-model".to_owned())
        );
        assert_eq!(router.primary().name(), "openai");
        assert!(std::ptr::eq(router.catalog(), router.catalog()));
    }

    #[tokio::test]
    async fn mock_provider_returns_and_records_a_response() {
        let response = ChatResponse {
            message: Message::assistant("mock answer", Some("mock reason".to_owned()), Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "test-model".to_owned(),
        };
        let provider = MockProvider::new(vec![response.clone()]);
        let result = provider.complete(&request(false), None).await.unwrap();
        assert_eq!(result, response);
        assert_eq!(provider.recorded_requests().len(), 1);
    }

    #[tokio::test]
    async fn mock_provider_emits_stream_chunks() {
        let response = ChatResponse {
            message: Message::assistant("stream me", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "test-model".to_owned(),
        };
        let provider = MockProvider::new(vec![response]);
        let (tx, mut rx) = tokio::sync::mpsc::channel(64);
        provider.complete(&request(true), Some(tx)).await.unwrap();
        let first = rx.try_recv().unwrap();
        assert_eq!(first, StreamChunk::TextDelta("stream me".to_owned()));
        let second = rx.try_recv().unwrap();
        assert!(matches!(second, StreamChunk::Done { .. }));
    }

    async fn complete_with_trace(
        provider: &dyn LlmProvider,
        request: &ChatRequest,
    ) -> (diagnostics::TurnTrace, Result<ChatResponse, HermesError>) {
        let trace = diagnostics::TurnTrace::new("refusal-test");
        let guard = diagnostics::TurnTraceGuard::from_trace(trace.clone());
        let result =
            diagnostics::scope_turn_trace(trace.clone(), provider.complete(request, None)).await;
        drop(guard);
        (trace, result)
    }

    #[tokio::test]
    async fn openai_refusal_only_json_and_streams_emit_one_turn_timing() {
        let stream = sse_reply(concat!(
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"declined\"}}]}\n\n",
            "data: [DONE]\n\n",
        ));
        let server = spawn_server("/v1/chat/completions", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&openai(&server, &["stream-refusal-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);

        for body in [
            json!({"choices": [{
                "finish_reason": "content_filter",
                "message": {"role": "assistant", "content": null}
            }]}),
            json!({"choices": [{
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": null, "refusal": "declined"}
            }]}),
        ] {
            let server = spawn_server("/v1/chat/completions", vec![json_reply(body)]).await;
            let (trace, result) =
                complete_with_trace(&openai(&server, &["json-refusal-key"]), &request(false)).await;
            assert_eq!(result.unwrap().message.content, "");
            assert_eq!(
                trace.recorded_first_output(),
                Some(diagnostics::FirstOutputKind::Refusal)
            );
            assert_eq!(trace.log_count(), 1);
        }
    }

    #[tokio::test]
    async fn anthropic_refusal_only_json_and_stream_emit_one_turn_timing() {
        let stream = sse_reply(concat!(
            "data: {\"type\":\"message_start\",\"message\":{\"usage\":{}}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"refusal\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        ));
        let server = spawn_server("/v1/messages", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&anthropic(&server, &["stream-refusal-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);

        let server = spawn_server(
            "/v1/messages",
            vec![json_reply(json!({"content": [], "stop_reason": "refusal"}))],
        )
        .await;
        let (trace, result) =
            complete_with_trace(&anthropic(&server, &["json-refusal-key"]), &request(false)).await;
        assert_eq!(result.unwrap().message.content, "");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Refusal)
        );
        assert_eq!(trace.log_count(), 1);
    }

    #[tokio::test]
    async fn openai_empty_tool_delta_does_not_stamp_before_text() {
        let stream = sse_reply(concat!(
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"visible\"}}]}\n\n",
            "data: [DONE]\n\n",
        ));
        let server = spawn_server("/v1/chat/completions", vec![stream]).await;
        let (trace, result) =
            complete_with_trace(&openai(&server, &["empty-tool-delta-key"]), &request(true)).await;
        assert_eq!(result.unwrap().message.content, "visible");
        assert_eq!(
            trace.recorded_first_output(),
            Some(diagnostics::FirstOutputKind::Text)
        );
        assert_eq!(trace.log_count(), 1);
    }

    #[test]
    fn hardened_client_builds_with_the_bounded_keepalive_policy() {
        assert_eq!(PROVIDER_POOL_IDLE_TIMEOUT, Duration::from_secs(20));
        assert_eq!(PROVIDER_TCP_KEEPALIVE, Duration::from_secs(20));
        assert_eq!(PROVIDER_POOL_MAX_IDLE_PER_HOST, 20);
        let client = build_hardened_client().unwrap();
        drop(client);
    }

    #[test]
    fn crate_version_is_not_empty_and_public_types_are_reexported() {
        assert!(!CRATE_VERSION.is_empty());
        let _: Option<ModelInfo> = None;
        let _: Option<StreamChunk> = None;
        let _: Option<ChunkSender> = None;
        let _: Option<ProviderError> = None;
        let _: Option<Arc<dyn LlmProvider>> = None;
    }
}
