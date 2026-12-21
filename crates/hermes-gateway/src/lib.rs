//! Hermes network gateway.
//!
//! This crate exposes an OpenAI-compatible HTTP API, a versioned JSON-RPC
//! WebSocket API, signed messaging-platform webhooks, and an Agent Client
//! Protocol transport over arbitrary asynchronous byte streams.

#![forbid(unsafe_code)]

pub mod a2a;
pub mod acp;
pub mod adapters;
pub mod dashboard_api;
pub mod detached;
pub mod drain_control;
pub mod guard;
pub mod media_upload;
pub mod protocol;
pub mod public_status;
pub(crate) mod responses_api;
pub mod server;
pub mod slack_socket;
pub mod slash_access;
pub mod stream;
pub mod telegram_media;
pub mod telegram_poller;
pub(crate) mod ws_rpc;
pub(crate) mod ws_rpc_ops;

pub use a2a::{
    A2AAgentCard, A2AAuthConfig, A2AAuthScheme, A2AExecutionBackend, A2ARuntimeConfig, A2ASkill,
    A2ATask, A2ATaskState, DEFAULT_A2A_TASK_TIMEOUT, MAX_A2A_OUTPUT_BYTES, MAX_A2A_PROMPT_BYTES,
    MAX_A2A_REQUEST_BYTES, MAX_A2A_TASK_ID_BYTES, MAX_A2A_TASKS, build_a2a_router,
    resolve_a2a_runtime_config,
};
pub use acp::*;
pub use adapters::*;
pub use dashboard_api::check_managed_write_allowed;
pub use guard::*;
pub use media_upload::{
    DEFAULT_MEDIA_PREPARATION_PERMITS, DEFAULT_OUTBOUND_MEDIA_MAX_BYTES, MultipartBody,
    MultipartField, OutboundMediaGuard, PreparedOutboundUpload, TelegramMediaKind,
    classify_telegram_media, classify_telegram_media_with_filename, encode_telegram_multipart,
    encode_telegram_multipart_with_boundary, outbound_media_guard_for,
    prepare_telegram_outbound_upload, truncate_telegram_caption,
};
pub use protocol::*;
pub use server::*;
pub use slack_socket::{
    DEFAULT_MAX_SLACK_SEEN_ENVELOPES, MAX_SLACK_ACK_PAYLOAD_BYTES, MAX_SLACK_ACTIONS,
    MAX_SLACK_CONNECTIONS_OPEN_RESPONSE_BYTES, MAX_SLACK_ENVELOPE_BYTES,
    MAX_SLACK_ENVELOPE_ID_BYTES, SLACK_APPS_CONNECTIONS_OPEN_URL, SlackActionHandler,
    SlackApprovalActionHandler, SlackClickerAllowlist, SlackEnvelopeKind, SlackInteractiveAction,
    SlackInteractiveEvent, SlackSocketAck, SlackSocketDispatcher, SlackSocketEnvelope,
    SlackSocketRunner, SlackSocketStopReason, build_slack_socket_ack,
    parse_slack_interactive_event, parse_slack_socket_envelope, validate_slack_socket_url,
};
pub use slash_access::{
    AccountUsageView, BROADCAST_DM_PLATFORMS, account_usage_view, is_private_chat,
    private_account_only_pointer, private_account_usage_setting,
};
pub use stream::*;
#[cfg(feature = "media-stt")]
pub use telegram_media::HermesMediaVoiceTranscriber;
pub use telegram_media::{
    CachedTelegramMedia, TelegramInboundMediaKind, TelegramInboundMediaRef, TelegramMediaCache,
};
pub use telegram_poller::{
    DEFAULT_MAX_TELEGRAM_MEDIA_ITEMS_PER_MESSAGE, DEFAULT_UNHEALTHY_FAILURE_THRESHOLD,
    TelegramHealthStatus, TelegramPoller, TelegramPollerConfig, TelegramPollerHealth,
    TelegramVoiceTranscriber,
};

/// Crate semantic version.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::fs;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use axum::Router;
    use base64::Engine;
    use hermes_agent::{AIAgent, AgentConfig};
    use hermes_core::{
        AgentEvent, ApprovalChoice, GatewayConfig, HermesConfig, HermesError, HermesHome,
        HermesResult, SessionId, TokenUsage,
    };
    use hermes_cron::{CronScheduler, MissedRunPolicy};
    use hermes_security::PairingGate;
    use hermes_storage::StateStore;
    use hmac::{Hmac, Mac};
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use tempfile::{TempDir, tempdir};
    use tokio::io::{
        AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf,
        WriteHalf,
    };
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{mpsc, watch};
    use tokio::task::JoinHandle;
    use tokio::time::{sleep, timeout};
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        DASHBOARD_CSP, GatewayAgent, TestRouterOptions, TurnControls, TurnOutput,
        build_router_for_test, build_router_for_test_with_options,
        build_router_for_test_with_web_dist, canonical_webhook_signing_bytes, run_controlled_turn,
        spawn_ws_event_forwarder, stable_chunks, verify_webhook_signature,
    };

    type HmacSha256 = Hmac<Sha256>;

    #[derive(Clone)]
    struct MockAgent {
        response: String,
        delay: Duration,
        calls: Arc<AtomicUsize>,
    }

    impl MockAgent {
        fn new(response: &str) -> Self {
            Self {
                response: response.to_owned(),
                delay: Duration::ZERO,
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn slow(self, delay: Duration) -> Self {
            Self { delay, ..self }
        }
    }

    #[async_trait]
    impl GatewayAgent for MockAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if *cancel.borrow() {
                return Err(HermesError::Cancelled(
                    "mock turn cancelled before start".to_owned(),
                ));
            }
            if !self.delay.is_zero() {
                tokio::select! {
                    () = sleep(self.delay) => {}
                    changed = cancel.changed() => {
                        if changed.is_err() || *cancel.borrow() {
                            return Err(HermesError::Cancelled(
                                "mock turn cancelled".to_owned(),
                            ));
                        }
                    }
                }
            }
            let content = if prompt == "/echo" {
                "echo".to_owned()
            } else {
                self.response.clone()
            };
            Ok(TurnOutput {
                content,
                usage: TokenUsage {
                    input_tokens: 12,
                    output_tokens: 7,
                    ..TokenUsage::default()
                },
            })
        }
    }

    #[derive(Clone)]
    struct StreamingTestAgent {
        started: mpsc::UnboundedSender<String>,
        dropped: mpsc::UnboundedSender<String>,
    }

    struct NotifyTurnDropped {
        prompt: String,
        dropped: mpsc::UnboundedSender<String>,
    }

    impl Drop for NotifyTurnDropped {
        fn drop(&mut self) {
            let _ = self.dropped.send(self.prompt.clone());
        }
    }

    #[async_trait]
    impl GatewayAgent for StreamingTestAgent {
        async fn execute_turn(
            &self,
            _session_id: &SessionId,
            prompt: &str,
            _events: Option<crate::server::EventSender>,
            mut cancel: watch::Receiver<bool>,
        ) -> HermesResult<TurnOutput> {
            if prompt.starts_with("park") {
                let _notify_drop = NotifyTurnDropped {
                    prompt: prompt.to_owned(),
                    dropped: self.dropped.clone(),
                };
                let _ = self.started.send(prompt.to_owned());
                loop {
                    if *cancel.borrow() || cancel.changed().await.is_err() {
                        return Err(HermesError::Cancelled("test turn cancelled".to_owned()));
                    }
                }
            }
            Ok(TurnOutput {
                content: format!("completed: {prompt}"),
                usage: TokenUsage::default(),
            })
        }
    }

    fn streaming_test_agent() -> (
        StreamingTestAgent,
        mpsc::UnboundedReceiver<String>,
        mpsc::UnboundedReceiver<String>,
    ) {
        let (started, started_rx) = mpsc::unbounded_channel();
        let (dropped, dropped_rx) = mpsc::unbounded_channel();
        (
            StreamingTestAgent { started, dropped },
            started_rx,
            dropped_rx,
        )
    }

    #[allow(dead_code)]
    struct Fixture {
        router: Router,
        agent: MockAgent,
        pairing: Arc<Mutex<PairingGate>>,
        controls: Arc<TurnControls>,
        store: Arc<StateStore>,
    }

    fn fixture(bearer: Option<&str>, webhook: Option<&str>) -> Fixture {
        fixture_with_telegram_health(bearer, webhook, None)
    }

    fn fixture_with_telegram_health(
        bearer: Option<&str>,
        webhook: Option<&str>,
        telegram_health: Option<Arc<TelegramPollerHealth>>,
    ) -> Fixture {
        let agent = MockAgent::new("gateway test response");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"test-pairing-secret").unwrap(),
        ));
        let (router, store, controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing.clone(),
            TestRouterOptions {
                bearer_token: bearer.map(|token| Zeroizing::new(token.to_owned())),
                webhook_secret: webhook.map(|secret| Zeroizing::new(secret.to_owned())),
                telegram_health,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        Fixture {
            router,
            agent,
            pairing,
            controls,
            store,
        }
    }

    fn paired_fixture() -> Fixture {
        let fixture = fixture(None, Some("webhook-test-secret"));
        let mut gate = fixture.pairing.lock().unwrap();
        let code = gate.issue_code().unwrap();
        gate.pair("webhook", "alice", &code).unwrap();
        drop(gate);
        fixture
    }

    struct ScriptedAgentFixture {
        _dir: TempDir,
        agent: Arc<AIAgent>,
        store: Arc<StateStore>,
    }

    fn scripted_agent_fixture(responses: &[&str]) -> ScriptedAgentFixture {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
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
                responses
                    .iter()
                    .map(|response| (*response).to_owned())
                    .collect(),
            )
            .unwrap(),
        );
        ScriptedAgentFixture {
            _dir: directory,
            agent,
            store,
        }
    }

    struct TestResponse {
        status: u16,
        headers: HashMap<String, String>,
        body: String,
    }

    impl TestResponse {
        fn json(&self) -> Value {
            serde_json::from_str(&self.body).unwrap()
        }

        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .get(&name.to_ascii_lowercase())
                .map(String::as_str)
        }
    }

    async fn request(
        router: Router,
        method: &str,
        path: &str,
        body: &str,
        headers: &[(&str, String)],
    ) -> TestResponse {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let mut stream = TcpStream::connect(address).await.unwrap();
        let mut request = format!(
            "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (name, value) in headers {
            let _ = write!(request, "{name}: {value}\r\n");
        }
        request.push_str("\r\n");
        request.push_str(body);
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        server.abort();
        let response = String::from_utf8(response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").unwrap();
        let mut lines = head.lines();
        let status = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut parsed_headers = HashMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                parsed_headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
            }
        }
        TestResponse {
            status,
            headers: parsed_headers,
            body: body.to_owned(),
        }
    }

    fn signature(secret: &str, body: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(body.as_bytes());
        hex::encode(mac.finalize().into_bytes())
    }

    fn signed_webhook_headers_at(
        secret: &str,
        platform: &str,
        timestamp: &str,
        event_id: Option<&str>,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(&canonical_webhook_signing_bytes(
            platform,
            timestamp,
            event_id,
            body.as_bytes(),
        ));
        let mut headers = vec![
            (
                "x-hermes-signature",
                hex::encode(mac.finalize().into_bytes()),
            ),
            ("x-webhook-timestamp", timestamp.to_owned()),
        ];
        if let Some(id) = event_id {
            headers.push(("x-event-id", id.to_owned()));
        }
        headers
    }

    fn signed_webhook_headers(
        secret: &str,
        platform: &str,
        event_id: Option<&str>,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
        signed_webhook_headers_at(secret, platform, &timestamp, event_id, body)
    }

    #[tokio::test]
    async fn live_healthz_reports_protocol_and_version() {
        let response = request(fixture(None, None).router, "GET", "/healthz", "", &[]).await;
        assert_eq!(response.status, 200);
        let body = response.json();
        assert_eq!(body["status"], "ok");
        assert_eq!(body["protocol"], PROTOCOL_VERSION);
        assert_eq!(body["version"], CRATE_VERSION);
    }

    #[tokio::test]
    async fn healthz_remains_public_when_bearer_is_configured() {
        let response = request(
            fixture(Some("secret"), None).router,
            "GET",
            "/healthz",
            "",
            &[],
        )
        .await;
        assert_eq!(response.status, 200);
    }

    #[tokio::test]
    async fn readyz_checks_sqlite_publicly_and_returns_503_when_unhealthy() {
        let response = request(
            fixture(Some("secret"), None).router,
            "GET",
            "/readyz",
            "",
            &[],
        )
        .await;
        assert_eq!(response.status, 200);
        assert_eq!(response.json(), json!({"status": "ok", "sqlite": "ready"}));

        let fixture = fixture(None, None);
        let store = Arc::clone(&fixture.store);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            store.poison_lock_for_test();
        }));
        assert!(fixture.store.check_ready().is_err());
        let response = request(fixture.router, "GET", "/readyz", "", &[]).await;
        assert_eq!(response.status, 503);
        assert_eq!(
            response.json(),
            json!({"status": "unavailable", "sqlite": "unavailable"})
        );
    }

    #[tokio::test]
    async fn readyz_reports_telegram_health_and_ready_status() {
        for (status, http_status) in [
            (TelegramHealthStatus::Starting, 200),
            (TelegramHealthStatus::Ready, 200),
            (TelegramHealthStatus::Degraded, 503),
            (TelegramHealthStatus::Stopped, 503),
        ] {
            let health = Arc::new(TelegramPollerHealth::new(1));
            match status {
                TelegramHealthStatus::Starting => {}
                TelegramHealthStatus::Ready => health.mark_ready(),
                TelegramHealthStatus::Degraded => health.record_failure(),
                TelegramHealthStatus::Stopped => health.mark_stopped(),
            }
            let fixture = fixture_with_telegram_health(Some("secret"), None, Some(health));
            let response = request(fixture.router, "GET", "/readyz", "", &[]).await;
            assert_eq!(response.status, http_status, "{status:?}");
            assert_eq!(
                response.json(),
                json!({
                    "status": if http_status == 200 { "ok" } else { "unavailable" },
                    "sqlite": "ready",
                    "telegram": status.as_str(),
                }),
                "{status:?}"
            );
        }
    }

    #[tokio::test]
    async fn readyz_sqlite_failure_overrides_ready_telegram() {
        let health = Arc::new(TelegramPollerHealth::default());
        health.mark_ready();
        let fixture = fixture_with_telegram_health(None, None, Some(health));
        let store = Arc::clone(&fixture.store);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            store.poison_lock_for_test();
        }));
        assert!(fixture.store.check_ready().is_err());

        let response = request(fixture.router, "GET", "/readyz", "", &[]).await;
        assert_eq!(response.status, 503);
        assert_eq!(
            response.json(),
            json!({"status": "unavailable", "sqlite": "unavailable", "telegram": "ready"})
        );
    }

    #[tokio::test]
    async fn missing_bearer_returns_401() {
        let response = request(
            fixture(Some("secret"), None).router,
            "GET",
            "/v1/models",
            "",
            &[],
        )
        .await;
        assert_eq!(response.status, 401);
    }

    #[tokio::test]
    async fn wrong_bearer_returns_401() {
        let response = request(
            fixture(Some("secret"), None).router,
            "GET",
            "/v1/models",
            "",
            &[("authorization", "Bearer wrong".to_owned())],
        )
        .await;
        assert_eq!(response.status, 401);
    }

    #[tokio::test]
    async fn correct_bearer_returns_200() {
        let response = request(
            fixture(Some("secret"), None).router,
            "GET",
            "/v1/models",
            "",
            &[("authorization", "Bearer secret".to_owned())],
        )
        .await;
        assert_eq!(response.status, 200);
    }

    #[test]
    fn bearer_scheme_is_case_insensitive_and_strictly_shaped() {
        let mut headers = axum::http::HeaderMap::new();
        let expected = Zeroizing::new("token".to_owned());
        headers.insert("authorization", "bearer token".parse().unwrap());
        assert!(bearer_authorized(&headers, Some(&expected)));
        headers.insert("authorization", "Bearer token extra".parse().unwrap());
        assert!(!bearer_authorized(&headers, Some(&expected)));
        assert!(bearer_authorized(&headers, None));
    }

    #[tokio::test]
    async fn model_list_is_openai_compatible() {
        let response = request(fixture(None, None).router, "GET", "/v1/models", "", &[]).await;
        assert_eq!(response.status, 200);
        let models: OpenAiModelList = serde_json::from_str(&response.body).unwrap();
        let encoded = serde_json::to_value(models).unwrap();
        assert_eq!(encoded["object"], "list");
        assert_eq!(encoded["data"][0]["id"], "hermes");
    }

    #[tokio::test]
    async fn non_streaming_chat_runs_an_agent_turn() {
        let fixture = fixture(None, None);
        let body =
            json!({ "model": "test-model", "messages": [{ "role": "user", "content": "Hello" }] })
                .to_string();
        let response = request(fixture.router, "POST", "/v1/chat/completions", &body, &[]).await;
        assert_eq!(response.status, 200, "{}", response.body);
        let value = response.json();
        assert_eq!(value["object"], "chat.completion");
        assert_eq!(
            value["choices"][0]["message"]["content"],
            "gateway test response"
        );
        assert_eq!(value["usage"]["total_tokens"], 19);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn chat_supports_array_content_blocks() {
        let fixture = fixture(None, None);
        let body = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "Hello" }] }] }).to_string();
        let response = request(fixture.router, "POST", "/v1/chat/completions", &body, &[]).await;
        assert_eq!(response.status, 200);
    }

    #[tokio::test]
    async fn streaming_chat_emits_sse_chunks_and_done() {
        let fixture = fixture(None, None);
        let body = json!({ "stream": true, "messages": [{ "role": "user", "content": "Hello" }] })
            .to_string();
        let response = request(fixture.router, "POST", "/v1/chat/completions", &body, &[]).await;
        assert_eq!(response.status, 200);
        assert!(
            response.body.contains("chat.completion.chunk"),
            "{}",
            response.body
        );
        assert!(response.body.contains("gateway test response"));
        assert!(response.body.contains("data: [DONE]"));
    }

    #[tokio::test]
    async fn dropping_stream_cancels_turn_and_releases_exact_session_generation() {
        let (agent, mut started_rx, mut dropped_rx) = streaming_test_agent();
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"sse-drop-pairing").unwrap()));
        let (router, _store, controls) = build_router_for_test(
            Arc::new(agent),
            pairing,
            None,
            None,
            GatewayConfig::default(),
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let session_id = "sse-drop-generation";

        let mut response = openai_http_request(address, session_id, "park-first", true).await;
        assert!(response.status().is_success());
        let _initial = timeout(Duration::from_secs(2), response.chunk())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            timeout(Duration::from_secs(2), started_rx.recv())
                .await
                .unwrap(),
            Some("park-first".to_owned())
        );

        drop(response);
        assert_eq!(
            timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap(),
            Some("park-first".to_owned())
        );
        let session = SessionId(session_id.to_owned());
        timeout(Duration::from_secs(2), async {
            while controls.has_active_turn(&session) {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        let next = openai_http_request(address, session_id, "next", false).await;
        assert!(next.status().is_success());
        assert!(next.text().await.unwrap().contains("completed: next"));
        server.abort();
    }

    #[tokio::test]
    async fn completed_stream_drop_does_not_cancel_a_subsequent_turn() {
        let (agent, mut started_rx, mut dropped_rx) = streaming_test_agent();
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"sse-done-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test(
            Arc::new(agent),
            pairing,
            None,
            None,
            GatewayConfig::default(),
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let session_id = "sse-completed-generation";

        let mut first = openai_http_request(address, session_id, "complete", true).await;
        assert!(first.status().is_success());
        while timeout(Duration::from_secs(2), first.chunk())
            .await
            .unwrap()
            .unwrap()
            .is_some()
        {}
        drop(first);

        let mut second = openai_http_request(address, session_id, "park-second", true).await;
        assert!(second.status().is_success());
        let _initial = timeout(Duration::from_secs(2), second.chunk())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            timeout(Duration::from_secs(2), started_rx.recv())
                .await
                .unwrap(),
            Some("park-second".to_owned())
        );
        assert!(
            timeout(Duration::from_millis(200), dropped_rx.recv())
                .await
                .is_err(),
            "completed SSE guard cancelled the newer turn"
        );

        drop(second);
        assert_eq!(
            timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap(),
            Some("park-second".to_owned())
        );
        server.abort();
    }

    #[tokio::test]
    async fn empty_chat_messages_are_rejected() {
        let fixture = fixture(None, None);
        let body = json!({ "messages": [] }).to_string();
        let response = request(fixture.router, "POST", "/v1/chat/completions", &body, &[]).await;
        assert_eq!(response.status, 400);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn valid_signed_webhook_runs_an_agent_turn() {
        let fixture = paired_fixture();
        let body =
            json!({ "sender_id": "alice", "event_id": "event-hello", "text": "hello" }).to_string();
        let headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &body);
        let response = request(fixture.router, "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(response.json()["response"], "gateway test response");
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tampered_webhook_is_rejected_before_agent_execution() {
        let fixture = paired_fixture();
        let body =
            json!({ "sender_id": "alice", "event_id": "event-hello", "text": "hello" }).to_string();
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[
                ("x-hermes-signature", "00".repeat(32)),
                (
                    "x-webhook-timestamp",
                    time::OffsetDateTime::now_utc().unix_timestamp().to_string(),
                ),
            ],
        )
        .await;
        assert_eq!(response.status, 401);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn unpaired_webhook_sender_is_rejected() {
        let fixture = fixture(None, Some("webhook-test-secret"));
        let body = json!({ "sender_id": "mallory", "event_id": "event-unpaired", "text": "hello" })
            .to_string();
        let headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &body);
        let response = request(fixture.router, "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(response.status, 403);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn signed_pairing_command_authorizes_subsequent_turns() {
        let fixture = fixture(None, Some("webhook-test-secret"));
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        let pair = json!({ "sender_id": "bob", "event_id": "event-pair", "text": format!("/pair {code}") }).to_string();
        let pair_headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &pair);
        let response = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &pair,
            &pair_headers,
        )
        .await;
        assert_eq!(response.status, 200);
        assert!(
            fixture
                .pairing
                .lock()
                .unwrap()
                .is_authorized("webhook", "bob")
        );
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn pairing_is_scoped_single_use_and_revocable() {
        let mut gate = PairingGate::new(b"pairing-test").unwrap();
        let code = gate.issue_code().unwrap();
        gate.pair("telegram", "alice", &code).unwrap();
        assert!(gate.is_authorized("telegram", "alice"));
        assert!(!gate.is_authorized("discord", "alice"));
        assert!(gate.pair("telegram", "bob", &code).is_err());
        assert!(gate.revoke("telegram", "alice"));
        assert!(!gate.is_authorized("telegram", "alice"));
    }

    #[test]
    fn hmac_helpers_accept_hex_sha256_prefix_and_base64() {
        let body = br#"{"sender_id":"alice"}"#;
        let hex_signature = signature("hmac-secret", std::str::from_utf8(body).unwrap());
        assert!(verify_webhook_signature(
            b"hmac-secret",
            body,
            &hex_signature
        ));
        assert!(verify_webhook_signature(
            b"hmac-secret",
            body,
            &format!("sha256={hex_signature}")
        ));
        let mut mac = HmacSha256::new_from_slice(b"hmac-secret").unwrap();
        mac.update(body);
        let base64 = base64::engine::general_purpose::STANDARD.encode(mac.finalize().into_bytes());
        assert!(verify_webhook_signature(b"hmac-secret", body, &base64));
    }

    #[test]
    fn hmac_helpers_reject_modified_payloads_and_secrets() {
        let signature = signature("hmac-secret", "original");
        assert!(!verify_webhook_signature(
            b"hmac-secret",
            b"tampered",
            &signature
        ));
        assert!(!verify_webhook_signature(
            b"other-secret",
            b"original",
            &signature
        ));
        assert!(!verify_webhook_signature(
            b"hmac-secret",
            b"original",
            "not-a-signature"
        ));
    }

    #[tokio::test]
    async fn layer_one_stop_bypasses_the_agent() {
        let fixture = paired_fixture();
        let body = json!({ "sender_id": "alice", "event_id": "control-event", "text": "/stop" })
            .to_string();
        let headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &body);
        let response = request(fixture.router, "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(response.status, 200);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn webhook_stop_stays_durable_during_shutdown_while_other_work_is_rejected() {
        let fixture = scripted_agent_fixture(&["unused"]);
        let session_id = SessionId(format!(
            "webhook-{}",
            &hex::encode(Sha256::digest(b"webhook:alice"))[..32]
        ));
        fixture
            .agent
            .ensure_session(&session_id, "webhook")
            .unwrap();
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"shutdown-stop-pairing").unwrap(),
        ));
        let code = pairing.lock().unwrap().issue_code().unwrap();
        pairing
            .lock()
            .unwrap()
            .pair("webhook", "alice", &code)
            .unwrap();
        let (_shutdown_tx, shutdown_rx) = watch::channel(true);
        let (router, store, _controls) = build_router_for_test_with_options(
            fixture.agent.clone(),
            pairing.clone(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("shutdown-stop-webhook".to_owned())),
                store: Some(fixture.store.clone()),
                shutdown: Some(shutdown_rx),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let stop = json!({ "sender_id": "alice", "event_id": "shutdown-stop", "text": "/stop" })
            .to_string();
        let stop_headers = signed_webhook_headers("shutdown-stop-webhook", "webhook", None, &stop);
        let response = request(
            router.clone(),
            "POST",
            "/webhooks/webhook",
            &stop,
            &stop_headers,
        )
        .await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(
            store
                .session_stop(&session_id)
                .unwrap()
                .map(|stop| stop.reason),
            Some("session stop requested".to_owned())
        );

        for (event_id, text, sender_id) in [
            ("shutdown-approve", "/approve session", "alice"),
            ("shutdown-turn", "hello", "alice"),
            ("shutdown-pair", "/pair unused-code", "bob"),
        ] {
            let body = json!({
                "sender_id": sender_id,
                "event_id": event_id,
                "text": text,
            })
            .to_string();
            let headers = signed_webhook_headers("shutdown-stop-webhook", "webhook", None, &body);
            let response =
                request(router.clone(), "POST", "/webhooks/webhook", &body, &headers).await;
            assert_eq!(response.status, 503, "{text}: {}", response.body);
        }
        assert!(!pairing.lock().unwrap().is_authorized("webhook", "bob"));
    }

    #[tokio::test]
    async fn layer_one_approve_bypasses_the_agent() {
        let fixture = paired_fixture();
        let body = json!({ "sender_id": "alice", "event_id": "control-event", "text": "/approve session" }).to_string();
        let headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &body);
        let response = request(fixture.router, "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(response.status, 200);
        assert_eq!(response.json()["accepted"], true);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn layer_two_controls_cannot_reach_the_agent_as_prompts() {
        for prompt in ["/stop", "/approve once", "/approve deny"] {
            let agent = MockAgent::new("should not run");
            let controls = Arc::new(TurnControls::default());
            let backend: Arc<dyn GatewayAgent> = Arc::new(agent.clone());
            let result = run_controlled_turn(
                backend,
                controls,
                SessionId("control-test".to_owned()),
                prompt.to_owned(),
                None,
            )
            .await;
            let _ = result;
            assert_eq!(agent.calls.load(Ordering::SeqCst), 0, "{prompt}");
        }
    }

    #[tokio::test]
    async fn active_turn_can_be_cancelled_through_shared_controls() {
        let agent = MockAgent::new("too late").slow(Duration::from_secs(2));
        let controls = Arc::new(TurnControls::default());
        let backend: Arc<dyn GatewayAgent> = Arc::new(agent);
        let session_id = SessionId("cancel-me".to_owned());
        let task = tokio::spawn(run_controlled_turn(
            backend,
            controls.clone(),
            session_id.clone(),
            "work".to_owned(),
            None,
        ));
        sleep(Duration::from_millis(20)).await;
        assert!(controls.cancel(&session_id));
        let result = timeout(Duration::from_secs(1), task)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, Err(HermesError::Cancelled(_))));
    }

    #[test]
    fn prefix_stable_streamer_monotonic_chunking() {
        let mut expected = String::new();
        for _ in 0..100 {
            expected.push_str("Hermes streams UTF-8 text. ");
        }
        let chunks = stable_chunks(&expected);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 96));
        assert_eq!(chunks.concat(), expected);
        let mut prefix = String::new();
        for chunk in chunks {
            prefix.push_str(&chunk);
            assert!(expected.starts_with(&prefix));
        }
    }

    #[test]
    fn stable_chunking_preserves_unicode_and_empty_text() {
        let text = "é🦀".repeat(100);
        assert_eq!(stable_chunks(&text).concat(), text);
        assert!(stable_chunks("").is_empty());
    }

    #[test]
    fn si_layer_one_command_parser_has_strict_boundaries() {
        assert!(matches!(
            server::control_action(" /stop now"),
            server::ControlAction::Stop
        ));
        assert!(matches!(
            server::control_action("/approve deny"),
            server::ControlAction::Approve(ApprovalChoice::Deny)
        ));
        assert!(matches!(
            server::control_action("/approve session"),
            server::ControlAction::Approve(ApprovalChoice::ApproveSession)
        ));
        assert!(matches!(
            server::control_action("/stopping"),
            server::ControlAction::None
        ));
        assert!(matches!(
            server::control_action("please /stop"),
            server::ControlAction::None
        ));
    }

    #[test]
    fn public_gateway_types_satisfy_send_sync_contracts() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<GatewayState>();
        assert_send_sync::<GatewayApprovalBroker>();
        assert_send_sync::<PrefixStableStreamer>();
        assert_send_sync::<SessionTurnCoordinator>();
        assert_send_sync::<TelegramAdapter>();
        assert_send_sync::<DiscordAdapter>();
        assert_send_sync::<SlackAdapter>();
        assert_send_sync::<WebhookAdapter>();
    }

    struct AcpClient {
        reader: Lines<BufReader<ReadHalf<DuplexStream>>>,
        writer: WriteHalf<DuplexStream>,
        server: JoinHandle<HermesResult<()>>,
    }

    impl AcpClient {
        fn new(agent: MockAgent) -> Self {
            Self::new_with_backend(Arc::new(agent))
        }

        fn new_with_backend(backend: Arc<dyn GatewayAgent>) -> Self {
            let (client, server) = tokio::io::duplex(16 * 1024);
            let (reader, writer) = tokio::io::split(client);
            let (server_reader, server_writer) = tokio::io::split(server);
            Self {
                reader: BufReader::new(reader).lines(),
                writer,
                server: tokio::spawn(acp::serve_acp_io_with_agent(
                    BufReader::new(server_reader),
                    server_writer,
                    backend,
                )),
            }
        }

        async fn send_raw(&mut self, line: &str) {
            self.writer.write_all(line.as_bytes()).await.unwrap();
            self.writer.write_all(b"\n").await.unwrap();
            self.writer.flush().await.unwrap();
        }

        async fn send(&mut self, value: Value) {
            self.send_raw(&value.to_string()).await;
        }

        async fn next(&mut self) -> Value {
            timeout(Duration::from_secs(2), self.reader.next_line())
                .await
                .unwrap()
                .unwrap()
                .map(|line| serde_json::from_str(&line).unwrap())
                .unwrap()
        }

        async fn next_response(&mut self, id: i64) -> Value {
            timeout(Duration::from_secs(2), async {
                loop {
                    let next = self.next().await;
                    if next.get("id").and_then(Value::as_i64) == Some(id) {
                        return next;
                    }
                }
            })
            .await
            .unwrap()
        }

        async fn initialize(&mut self) -> Value {
            self.send(json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {} }))
                .await;
            self.next_response(1).await
        }

        async fn new_session(&mut self) -> String {
            self.send(json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": { "cwd": "/", "mcpServers": [] } })).await;
            self.next_response(2).await["result"]["sessionId"]
                .as_str()
                .unwrap()
                .to_owned()
        }

        async fn close(mut self) {
            self.writer.shutdown().await.unwrap();
            timeout(Duration::from_secs(2), self.server)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        }
    }

    #[tokio::test]
    async fn acp_initialize_uses_jsonrpc_and_advertises_capabilities() {
        let mut client = AcpClient::new(MockAgent::new("unused"));
        let response = client.initialize().await;
        assert_eq!(response["jsonrpc"], "2.0");
        assert_eq!(response["result"]["serverInfo"]["name"], "hermes-agent");
        assert!(response["result"]["agentCapabilities"].is_object());
        client.close().await;
    }

    #[tokio::test]
    async fn acp_session_new_returns_a_unique_session_id() {
        let mut client = AcpClient::new(MockAgent::new("unused"));
        client.initialize().await;
        let session_id = client.new_session().await;
        assert!(!session_id.is_empty());
        assert!(uuid::Uuid::parse_str(&session_id).is_ok());
        client.close().await;
    }

    #[tokio::test]
    async fn acp_rejects_new_session_before_initialize() {
        let mut client = AcpClient::new(MockAgent::new("unused"));
        client
            .send(json!({ "jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {} }))
            .await;
        assert_eq!(client.next_response(2).await["error"]["code"], -32002);
        client.close().await;
    }

    #[tokio::test]
    async fn acp_duplex_prompt_emits_updates_and_final_response() {
        let mut client = AcpClient::new(MockAgent::new("ACP response"));
        client.initialize().await;
        let session_id = client.new_session().await;
        client.send(json!({
            "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "Hello editor" }] }
        })).await;
        let response = client.next_response(3).await;
        assert_eq!(response["result"]["stopReason"], "end_turn");
        client.close().await;
    }

    #[tokio::test]
    async fn acp_cancellation_finishes_a_running_prompt() {
        let mut client = AcpClient::new(MockAgent::new("too late").slow(Duration::from_secs(3)));
        client.initialize().await;
        let session_id = client.new_session().await;
        client.send(json!({
            "jsonrpc": "2.0", "id": 3, "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "Long work" }] }
        })).await;
        client
            .send(json!({
                "jsonrpc": "2.0", "method": "session/cancel", "params": { "sessionId": session_id }
            }))
            .await;
        let response = client.next_response(3).await;
        assert_eq!(response["result"]["stopReason"], "cancelled");
        client.close().await;
    }

    #[tokio::test]
    async fn acp_parse_error_and_unknown_method_are_jsonrpc_errors() {
        let mut client = AcpClient::new(MockAgent::new("unused"));
        client.send_raw("not-json").await;
        assert_eq!(client.next().await["error"]["code"], -32700);
        client
            .send(json!({ "jsonrpc": "2.0", "id": 9, "method": "does/not/exist" }))
            .await;
        assert_eq!(client.next_response(9).await["error"]["code"], -32601);
        client.close().await;
    }

    #[tokio::test]
    async fn acp_rejects_unknown_sessions_and_non_text_prompts() {
        let mut client = AcpClient::new(MockAgent::new("unused"));
        client.initialize().await;
        let session_id = client.new_session().await;
        client.send(json!({
            "jsonrpc": "2.0", "id": 4, "method": "session/prompt",
            "params": { "sessionId": "missing", "prompt": [{ "type": "text", "text": "hello" }] }
        })).await;
        assert_eq!(client.next_response(4).await["error"]["code"], -32602);
        client.send(json!({
            "jsonrpc": "2.0", "id": 5, "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "image", "data": "..." }] }
        })).await;
        assert_eq!(client.next_response(5).await["error"]["code"], -32602);
        client.close().await;
    }

    async fn spawn_router(router: Router) -> (SocketAddr, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let task = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        (address, task)
    }

    async fn openai_http_request(
        address: SocketAddr,
        session_id: &str,
        prompt: &str,
        stream: bool,
    ) -> reqwest::Response {
        timeout(
            Duration::from_secs(5),
            reqwest::Client::new()
                .post(format!("http://{address}/v1/chat/completions"))
                .header("x-hermes-session-id", session_id)
                .json(&json!({
                    "messages": [{ "role": "user", "content": prompt }],
                    "stream": stream
                }))
                .send(),
        )
        .await
        .unwrap()
        .unwrap()
    }

    struct WsClient {
        stream: TcpStream,
        pending: Vec<u8>,
    }

    impl WsClient {
        async fn connect(address: SocketAddr) -> Self {
            Self::connect_with_headers(address, "/api/ws", &[]).await
        }

        async fn connect_with_headers(
            address: SocketAddr,
            path: &str,
            headers: &[(&str, &str)],
        ) -> Self {
            let mut stream = TcpStream::connect(address).await.unwrap();
            let key =
                base64::engine::general_purpose::STANDARD.encode(uuid::Uuid::new_v4().as_bytes());
            let mut request = format!(
                "GET {path} HTTP/1.1\r\nHost: {address}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            );
            for (name, value) in headers {
                let _ = write!(request, "{name}: {value}\r\n");
            }
            request.push_str("\r\n");
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut response = Vec::new();
            loop {
                let mut buffer = [0_u8; 1024];
                let read = stream.read(&mut buffer).await.unwrap();
                assert!(read > 0, "websocket handshake closed early");
                response.extend_from_slice(&buffer[..read]);
                if let Some(position) = response.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    let head = String::from_utf8_lossy(&response[..position + 4]).to_string();
                    assert!(head.starts_with("HTTP/1.1 101"), "{head}");
                    return Self {
                        stream,
                        pending: response[position + 4..].to_vec(),
                    };
                }
            }
        }

        async fn send_text(&mut self, text: &str) {
            let payload = text.as_bytes();
            let mut frame = Vec::new();
            frame.push(0x81);
            if payload.len() < 126 {
                frame.push(0x80 | u8::try_from(payload.len()).unwrap());
            } else if let Ok(len16) = u16::try_from(payload.len()) {
                frame.push(0x80 | 0x7e);
                frame.extend_from_slice(&len16.to_be_bytes());
            } else {
                frame.push(0x80 | 0x7f);
                frame.extend_from_slice(&u64::try_from(payload.len()).unwrap().to_be_bytes());
            }
            let mask = [0x12_u8, 0x34, 0x56, 0x78];
            frame.extend_from_slice(&mask);
            frame.extend(
                payload
                    .iter()
                    .enumerate()
                    .map(|(index, byte)| byte ^ mask[index % 4]),
            );
            self.stream.write_all(&frame).await.unwrap();
            self.stream.flush().await.unwrap();
        }

        async fn read_bytes(&mut self, len: usize) -> Vec<u8> {
            let mut output = Vec::with_capacity(len);
            while output.len() < len {
                if self.pending.is_empty() {
                    let mut buffer = [0_u8; 1024];
                    let read = self.stream.read(&mut buffer).await.unwrap();
                    assert!(read > 0, "websocket closed mid-frame");
                    self.pending.extend_from_slice(&buffer[..read]);
                }
                let take = (len - output.len()).min(self.pending.len());
                output.extend(self.pending.drain(..take));
            }
            output
        }

        async fn next_text(&mut self) -> String {
            loop {
                let header = self.read_bytes(2).await;
                let opcode = header[0] & 0x0f;
                let masked = header[1] & 0x80 != 0;
                let mut len = usize::from(header[1] & 0x7f);
                if len == 126 {
                    let extended = self.read_bytes(2).await;
                    len = usize::from(u16::from_be_bytes([extended[0], extended[1]]));
                } else if len == 127 {
                    let extended = self.read_bytes(8).await;
                    let mut bytes = [0_u8; 8];
                    bytes.copy_from_slice(&extended);
                    len = usize::try_from(u64::from_be_bytes(bytes)).unwrap();
                }
                let mut mask = None;
                if masked {
                    mask = Some(self.read_bytes(4).await);
                }
                let mut payload = self.read_bytes(len).await;
                if let Some(mask) = mask {
                    for (index, byte) in payload.iter_mut().enumerate() {
                        *byte ^= mask[index % 4];
                    }
                }
                match opcode {
                    0x1 => return String::from_utf8(payload).unwrap(),
                    0x8 => return String::new(),
                    _ => {}
                }
            }
        }
    }

    async fn ws_responses(client: &mut WsClient, ids: &[i64]) -> Vec<Value> {
        timeout(Duration::from_secs(3), async {
            let mut found: Vec<Value> = Vec::new();
            while found.len() < ids.len() {
                let text = client.next_text().await;
                if text.is_empty() {
                    break;
                }
                let value: Value = serde_json::from_str(&text).unwrap();
                let id = value.get("id").and_then(Value::as_i64);
                if let Some(id) = id
                    && ids.contains(&id)
                    && !found
                        .iter()
                        .any(|existing| existing.get("id").and_then(Value::as_i64) == Some(id))
                {
                    found.push(value);
                }
            }
            found
        })
        .await
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn websocket_slow_read_does_not_hold_the_following_turn_send() {
        let (read_started_tx, read_started_rx) = std::sync::mpsc::channel();
        let (read_release_tx, read_release_rx) = std::sync::mpsc::channel();
        let read_release_rx = Arc::new(Mutex::new(read_release_rx));
        let read_hook = move |method: &str| {
            if method == "session.list" {
                let _ = read_started_tx.send(());
                let _ = read_release_rx.lock().unwrap().recv();
            }
        };
        let agent = MockAgent::new("read-lane response");
        let calls = Arc::clone(&agent.calls);
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"ws-concurrent-read-pairing").unwrap(),
        ));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                ws_read_hook: Some(Arc::new(read_hook)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;
        let read_started = tokio::task::spawn_blocking(move || read_started_rx.recv());
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 1, "method": "session.list" }).to_string())
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "turn.send",
                    "params": { "session_id": "read-lane", "prompt": "run beside the read" }
                })
                .to_string(),
            )
            .await;
        timeout(Duration::from_secs(2), read_started)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let turn_started = timeout(Duration::from_secs(2), async {
            while calls.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        let _ = read_release_tx.send(());
        turn_started.unwrap();

        let responses = ws_responses(&mut client, &[1, 2]).await;
        let read = responses
            .iter()
            .find(|response| response["id"] == json!(1))
            .unwrap();
        assert!(read["result"].is_array());
        let turn = responses
            .iter()
            .find(|response| response["id"] == json!(2))
            .unwrap();
        assert_eq!(turn["result"]["response"], "read-lane response");
        server.abort();
    }

    #[tokio::test]
    async fn websocket_first_text_delta_bypasses_any_coalescing_delay() {
        let session_id = SessionId("first-delta".to_owned());
        let (events_tx, events_rx) = mpsc::channel(16);
        let (outgoing_tx, mut outgoing_rx) = mpsc::channel(16);
        spawn_ws_event_forwarder(events_rx, &outgoing_tx, session_id, None);
        events_tx
            .send(AgentEvent::TextDelta {
                delta: "first token".to_owned(),
            })
            .await
            .unwrap();

        let message = timeout(Duration::from_secs(1), outgoing_rx.recv())
            .await
            .unwrap()
            .unwrap();
        let axum::extract::ws::Message::Text(text) = message else {
            panic!("expected a text WebSocket frame");
        };
        let notification: Value = serde_json::from_str(text.as_str()).unwrap();
        assert_eq!(notification["method"], "event");
        assert_eq!(notification["params"]["event"]["type"], "text_delta");
        assert_eq!(notification["params"]["event"]["delta"], "first token");
        assert_eq!(notification["params"]["event"]["offset"], 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn websocket_saturated_read_lane_rejects_excess_without_blocking_turns() {
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let read_hook = move |method: &str| {
            if method == "session.list" {
                let _ = started_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        };
        let agent = MockAgent::new("turn under saturated reads");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"ws-saturated-read-pairing").unwrap(),
        ));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                ws_read_hook: Some(Arc::new(read_hook)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;
        let two_running = tokio::task::spawn_blocking(move || {
            started_rx.recv().unwrap();
            started_rx.recv().unwrap();
        });
        for id in 1..=18 {
            client
                .send_text(
                    &json!({ "jsonrpc": "2.0", "id": id, "method": "session.list" }).to_string(),
                )
                .await;
        }
        timeout(Duration::from_secs(2), two_running)
            .await
            .unwrap()
            .unwrap();
        // 19th read exceeds the 2+16 admission cap and must fail fast with -32029 without blocking select!
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 19, "method": "session.list" }).to_string())
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 20,
                    "method": "turn.send",
                    "params": { "session_id": "sat-lane", "prompt": "must not stall" }
                })
                .to_string(),
            )
            .await;

        let fast_responses = ws_responses(&mut client, &[19, 20]).await;
        let overflow = fast_responses
            .iter()
            .find(|response| response["id"] == json!(19))
            .unwrap();
        assert_eq!(overflow["error"]["code"], -32029);
        let turn = fast_responses
            .iter()
            .find(|response| response["id"] == json!(20))
            .unwrap();
        assert_eq!(turn["result"]["response"], "turn under saturated reads");

        for _ in 0..18 {
            let _ = release_tx.send(());
        }
        drop(release_tx);
        server.abort();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn websocket_read_after_write_sees_created_session_and_disconnect_cleans_up() {
        let fixture = fixture(None, None);
        let (address, server) = spawn_router(fixture.router.clone()).await;
        let mut client = WsClient::connect(address).await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.create",
                    "params": { "session_id": "rw-ordered", "model": "hermes" }
                })
                .to_string(),
            )
            .await;
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 2, "method": "session.list" }).to_string())
            .await;
        let responses = ws_responses(&mut client, &[1, 2]).await;
        let listed = responses
            .iter()
            .find(|response| response["id"] == json!(2))
            .unwrap();
        let sessions = listed["result"].as_array().unwrap();
        assert!(
            sessions
                .iter()
                .any(|session| session["id"] == json!("rw-ordered")),
            "session.list sent after session.create must observe the created session"
        );
        drop(client);
        server.abort();

        // Client disconnect while concurrent reads are blocked must tear down cleanly without panic.
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let read_hook = move |method: &str| {
            if method == "session.list" {
                let _ = started_tx.send(());
                let _ = release_rx.lock().unwrap().recv();
            }
        };
        let agent = MockAgent::new("unused");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"ws-disconnect-read-pairing").unwrap(),
        ));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                ws_read_hook: Some(Arc::new(read_hook)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 1, "method": "session.list" }).to_string())
            .await;
        let started = tokio::task::spawn_blocking(move || started_rx.recv());
        timeout(Duration::from_secs(2), started)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(client);
        let _ = release_tx.send(());
        drop(release_tx);
        // A second client can still connect and get health immediately after disconnect.
        let mut client2 = WsClient::connect(address).await;
        client2
            .send_text(&json!({ "jsonrpc": "2.0", "id": 7, "method": "health" }).to_string())
            .await;
        let responses = ws_responses(&mut client2, &[7]).await;
        assert_eq!(responses[0]["result"]["status"], "ok");
        server.abort();
    }

    #[tokio::test]
    async fn websocket_invalid_json_returns_parse_error() {
        let fixture = fixture(None, None);
        let (address, server) = spawn_router(fixture.router.clone()).await;
        let mut client = WsClient::connect(address).await;
        client.send_text("not-json").await;
        let text = timeout(Duration::from_secs(2), client.next_text())
            .await
            .unwrap();
        let response: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(response["error"]["code"], -32700);
        assert_ne!(response["error"]["code"], -32600);
        server.abort();
    }

    #[tokio::test]
    async fn websocket_turn_send_and_immediate_cancel_are_race_free() {
        let agent = MockAgent::new("too late").slow(Duration::from_secs(2));
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"ws-cancel-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test(
            Arc::new(agent),
            pairing,
            None,
            None,
            GatewayConfig::default(),
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.create",
                    "params": { "session_id": "ws-cancel" }
                })
                .to_string(),
            )
            .await;
        let created = ws_responses(&mut client, &[1]).await;
        assert_eq!(created[0]["result"]["id"], "ws-cancel");
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "turn.send",
                    "params": { "session_id": "ws-cancel", "prompt": "work" }
                })
                .to_string(),
            )
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "turn.cancel",
                    "params": { "session_id": "ws-cancel" }
                })
                .to_string(),
            )
            .await;
        let responses = ws_responses(&mut client, &[2, 3]).await;
        let cancel = responses
            .iter()
            .find(|response| response["id"] == json!(3))
            .unwrap();
        assert_eq!(cancel["result"]["cancelled"], true);
        let send = responses
            .iter()
            .find(|response| response["id"] == json!(2))
            .unwrap();
        assert_eq!(send["error"]["code"], -32603);
        assert!(
            send["error"]["message"]
                .as_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains("cancel")
        );
        server.abort();
    }

    #[tokio::test]
    async fn real_agent_forwards_live_events_through_gateway() {
        let fixture = scripted_agent_fixture(&["live event response"]);
        let session = fixture
            .agent
            .ensure_session(&SessionId("live-events".to_owned()), "ws")
            .unwrap();
        let (events_tx, mut events_rx) = mpsc::channel(32);
        let backend: Arc<dyn GatewayAgent> = fixture.agent.clone();
        let output = run_controlled_turn(
            backend,
            Arc::new(TurnControls::default()),
            session.id,
            "hello".to_owned(),
            Some(events_tx),
        )
        .await
        .unwrap();
        assert_eq!(output.content, "live event response");
        let mut events = Vec::new();
        while let Ok(event) = events_rx.try_recv() {
            events.push(event);
        }
        let streamed = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::TextDelta { delta } => Some(delta.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert!(streamed.contains("live event response"));
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { final_response, .. }
                if final_response == "live event response"
        )));
    }

    #[tokio::test]
    async fn real_acp_agent_persists_session_and_completes_prompt() {
        let fixture = scripted_agent_fixture(&["real ACP response"]);
        let backend: Arc<dyn GatewayAgent> = fixture.agent.clone();
        let mut client = AcpClient::new_with_backend(backend);
        client.initialize().await;
        let session_id = client.new_session().await;
        let session_key = SessionId(session_id.clone());
        let metadata = fixture.store.get_session(&session_key).unwrap().unwrap();
        assert_eq!(metadata.id, session_key);
        let messages = fixture.store.load_messages(&session_key).unwrap();
        assert!(
            messages
                .first()
                .is_some_and(|message| message.content.contains("# Hermes Agent"))
        );
        client
            .send(json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {
                    "sessionId": session_id,
                    "prompt": [{ "type": "text", "text": "Hello ACP" }]
                }
            }))
            .await;
        let response = client.next_response(3).await;
        assert_eq!(response["result"]["stopReason"], "end_turn");
        assert!(response.get("error").is_none());
        client.close().await;
    }

    #[tokio::test]
    async fn serve_rejects_unauthenticated_non_loopback_bind() {
        let fixture = scripted_agent_fixture(&["unused"]);
        let cron = Arc::new(
            CronScheduler::new(Arc::clone(&fixture.store), 1, MissedRunPolicy::RunOnce).unwrap(),
        );
        let config = GatewayConfig {
            bind: "0.0.0.0".to_owned(),
            port: 0,
            ..GatewayConfig::default()
        };
        let state = Arc::new(GatewayState {
            agent: fixture.agent.clone(),
            store: fixture.store.clone(),
            cron,
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(PairingGate::new(b"serve-pairing").unwrap())),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config,
        });
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let error = serve(state, shutdown_rx).await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
    }

    #[test]
    fn openai_prompt_preserves_multi_turn_context() {
        let request = json!({
            "messages": [
                { "role": "system", "content": "system rules" },
                { "role": "user", "content": "first question" },
                { "role": "assistant", "content": "first answer" },
                { "role": "user", "content": "final question" }
            ]
        });
        let prompt = server::openai_prompt(&request).unwrap();
        assert!(prompt.contains("system rules"));
        assert!(prompt.contains("first question"));
        assert!(prompt.contains("first answer"));
        assert!(prompt.ends_with("final question"));
    }

    #[test]
    fn in_memory_cron_and_shutdown_watch_start_ready() {
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(true);
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let cron = Arc::new(CronScheduler::new(store, 1, MissedRunPolicy::RunOnce).unwrap());
        assert!(cron.list_jobs().unwrap().is_empty());
        assert!(*shutdown_rx.borrow());
        shutdown_tx.send(true).unwrap();
    }

    #[tokio::test]
    async fn openai_route_creates_real_agent_session_with_workspace_system_prompt() {
        let fixture = scripted_agent_fixture(&["openai real reply"]);
        let cron = Arc::new(
            CronScheduler::new(Arc::clone(&fixture.store), 1, MissedRunPolicy::RunOnce).unwrap(),
        );
        let state = Arc::new(GatewayState {
            agent: fixture.agent.clone(),
            store: fixture.store.clone(),
            cron,
            coordinator: Arc::new(crate::guard::SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(PairingGate::new(b"openai-real").unwrap())),
            bearer_token: None,
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig::default(),
        });
        let router = build_router(state);
        let body = json!({
            "model": "hermes",
            "messages": [{ "role": "user", "content": "hello real agent" }]
        })
        .to_string();
        let response = request(
            router,
            "POST",
            "/v1/chat/completions",
            &body,
            &[("x-hermes-session-id", "openai-real-session".to_owned())],
        )
        .await;
        assert_eq!(response.status, 200);
        let session_id = SessionId("openai-real-session".to_owned());
        let metadata = fixture.store.get_session(&session_id).unwrap().unwrap();
        assert_ne!(metadata.cwd, "/");
        let messages = fixture.store.load_messages(&session_id).unwrap();
        assert!(
            messages
                .first()
                .is_some_and(|message| message.content.contains("# Hermes Agent")),
            "gateway OpenAI route must initialize sessions via AIAgent::ensure_session"
        );
    }

    #[tokio::test]
    async fn real_agent_gateway_streams_are_isolated_per_session() {
        let fixture = scripted_agent_fixture(&["stream-one", "stream-two"]);
        let s1 = fixture
            .agent
            .ensure_session(&SessionId("iso-one".to_owned()), "ws")
            .unwrap();
        let s2 = fixture
            .agent
            .ensure_session(&SessionId("iso-two".to_owned()), "ws")
            .unwrap();
        let (tx1, mut rx1) = mpsc::channel(32);
        let (tx2, mut rx2) = mpsc::channel(32);
        let backend: Arc<dyn GatewayAgent> = fixture.agent.clone();
        let controls = Arc::new(TurnControls::default());

        let (r1, r2) = tokio::join!(
            run_controlled_turn(
                Arc::clone(&backend),
                Arc::clone(&controls),
                s1.id.clone(),
                "first".to_owned(),
                Some(tx1),
            ),
            run_controlled_turn(
                backend,
                controls,
                s2.id.clone(),
                "second".to_owned(),
                Some(tx2),
            ),
        );
        r1.unwrap();
        r2.unwrap();

        let mut events1 = Vec::new();
        while let Ok(event) = rx1.try_recv() {
            events1.push(event);
        }
        let mut events2 = Vec::new();
        while let Ok(event) = rx2.try_recv() {
            events2.push(event);
        }

        assert!(events1.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, .. } if session_id == &s1.id
        )));
        assert!(!events1.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &s2.id
        )));
        assert!(events2.iter().any(|event| matches!(
            event,
            AgentEvent::TurnCompleted { session_id, .. } if session_id == &s2.id
        )));
        assert!(!events2.iter().any(|event| matches!(
            event,
            AgentEvent::TurnStarted { session_id, .. }
                | AgentEvent::TurnCompleted { session_id, .. }
                | AgentEvent::TurnFailed { session_id, .. }
                if session_id == &s1.id
        )));
    }

    #[tokio::test]
    async fn dashboard_serves_static_assets_spa_fallback_security_headers_and_preserves_api_precedence()
     {
        /// Every dashboard response (root, static asset, SPA fallback) MUST carry
        /// the single hardened policy, with no inline-style or WebSocket wildcards.
        fn assert_dashboard_csp(header: Option<&str>) {
            let Some(csp) = header else {
                panic!("dashboard responses must carry a Content-Security-Policy");
            };
            assert_eq!(csp, DASHBOARD_CSP);
            assert!(csp.contains("connect-src 'self'"), "{csp}");
            assert!(csp.contains("style-src 'self'"), "{csp}");
            assert!(!csp.contains("unsafe-inline"), "{csp}");
            assert!(!csp.contains(" ws:"), "{csp}");
            assert!(!csp.contains(" wss:"), "{csp}");
        }

        let dist = tempdir().unwrap();
        let assets = dist.path().join("assets");
        fs::create_dir_all(&assets).unwrap();
        fs::write(
            dist.path().join("index.html"),
            "<!doctype html><html><body><div id=\"root\">Hermes Web</div></body></html>",
        )
        .unwrap();
        fs::write(assets.join("app.js"), "console.log('hermes-dashboard');").unwrap();

        let agent = MockAgent::new("api response");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"dashboard-pairing-secret").unwrap(),
        ));
        let (router, _store, _controls) = build_router_for_test_with_web_dist(
            Arc::new(agent),
            pairing,
            None,
            Some(Zeroizing::new("wa-secret".to_owned())),
            GatewayConfig::default(),
            Some(dist.path().to_path_buf()),
        )
        .unwrap();

        let root = request(router.clone(), "GET", "/", "", &[]).await;
        assert_eq!(root.status, 200);
        assert!(root.body.contains("Hermes Web"));
        assert_eq!(root.header("x-content-type-options"), Some("nosniff"));
        assert_eq!(root.header("x-frame-options"), Some("DENY"));
        assert_eq!(root.header("referrer-policy"), Some("no-referrer"));
        assert_dashboard_csp(root.header("content-security-policy"));

        let asset = request(router.clone(), "GET", "/assets/app.js", "", &[]).await;
        assert_eq!(asset.status, 200);
        assert!(asset.body.contains("hermes-dashboard"));
        assert_eq!(asset.header("x-content-type-options"), Some("nosniff"));
        assert_eq!(asset.header("x-frame-options"), Some("DENY"));
        assert_eq!(asset.header("referrer-policy"), Some("no-referrer"));
        assert_dashboard_csp(asset.header("content-security-policy"));

        let spa = request(
            router.clone(),
            "GET",
            "/sessions/session-42/canvas",
            "",
            &[],
        )
        .await;
        assert_eq!(spa.status, 200);
        assert!(spa.body.contains("Hermes Web"));
        assert_eq!(spa.header("x-content-type-options"), Some("nosniff"));
        assert_eq!(spa.header("x-frame-options"), Some("DENY"));
        assert_eq!(spa.header("referrer-policy"), Some("no-referrer"));
        assert_dashboard_csp(spa.header("content-security-policy"));

        // API routes MUST take precedence over SPA fallback.
        let health = request(router.clone(), "GET", "/healthz", "", &[]).await;
        assert_eq!(health.status, 200);
        assert_eq!(health.json()["status"], "ok");

        let models = request(router.clone(), "GET", "/v1/models", "", &[]).await;
        assert_eq!(models.status, 200);
        assert_eq!(models.json()["object"], "list");

        // `/ws` WebSocket route takes precedence over SPA fallback.
        let (address, server) = spawn_router(router).await;
        let mut stream = TcpStream::connect(address).await.unwrap();
        let key = base64::engine::general_purpose::STANDARD.encode(uuid::Uuid::new_v4().as_bytes());
        let upgrade = format!(
            "GET /ws HTTP/1.1\r\nHost: {address}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(upgrade.as_bytes()).await.unwrap();
        let mut head = [0_u8; 512];
        let read = stream.read(&mut head).await.unwrap();
        let head = String::from_utf8_lossy(&head[..read]);
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        server.abort();
    }

    const RAW_ENV_FALLBACK_CHILD: &str = "HERMES_TEST_RAW_ENV_FALLBACK_CHILD";

    #[test]
    fn connector_secrets_do_not_fall_back_to_the_parent_process_environment() {
        if std::env::var_os(RAW_ENV_FALLBACK_CHILD).is_some() {
            return;
        }
        let test_binary = std::env::current_exe().unwrap();
        let output = std::process::Command::new(test_binary)
            .args([
                "--exact",
                "tests::connector_secret_process_environment_child",
                "--nocapture",
            ])
            .env(RAW_ENV_FALLBACK_CHILD, "1")
            .env("WHATSAPP_APP_SECRET", "process-only-app-secret")
            .env("WHATSAPP_VERIFY_TOKEN", "process-only-verify-token")
            .env("MSGRAPH_CLIENT_STATE", "process-only-graph-state")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "isolated connector secret fallback test failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[tokio::test]
    async fn connector_secret_process_environment_child() {
        if std::env::var_os(RAW_ENV_FALLBACK_CHILD).is_none() {
            return;
        }
        let agent = MockAgent::new("must not run");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"raw-env-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing,
            TestRouterOptions::default(),
        )
        .unwrap();

        let body = r#"{"object":"whatsapp_business_account","entry":[]}"#;
        let app_signature = format!(
            "sha256={}",
            signature(&std::env::var("WHATSAPP_APP_SECRET").unwrap(), body)
        );
        let app_response = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            body,
            &[("X-Hub-Signature-256", app_signature)],
        )
        .await;
        assert_eq!(app_response.status, 503);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 0);

        let verify_token = std::env::var("WHATSAPP_VERIFY_TOKEN").unwrap();
        let verify_response = request(
            router.clone(),
            "GET",
            &format!(
                "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token={verify_token}&hub.challenge=echo"
            ),
            "",
            &[],
        )
        .await;
        assert_eq!(verify_response.status, 503);

        let graph_body = format!(
            "{{\"value\":[{{\"clientState\":{:?}}}]}}",
            std::env::var("MSGRAPH_CLIENT_STATE").unwrap()
        );
        let graph_response = request(router, "POST", "/webhooks/msgraph", &graph_body, &[]).await;
        assert_eq!(graph_response.status, 503);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn whatsapp_webhook_verify_validates_token_and_rejects_xss_or_oversized_challenge() {
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"whatsapp-verify-pairing").unwrap(),
        ));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(MockAgent::new("unused")),
            pairing,
            TestRouterOptions {
                whatsapp_verify_token: Some(Zeroizing::new("whatsapp-verify-token".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let ok = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=whatsapp-verify-token&hub.challenge=challenge-12345",
            "",
            &[],
        )
        .await;
        assert_eq!(ok.status, 200, "{}", ok.body);
        assert_eq!(ok.body, "challenge-12345");
        assert!(
            ok.header("content-type")
                .is_some_and(|ct| ct.starts_with("text/plain"))
        );
        assert_eq!(ok.header("x-content-type-options"), Some("nosniff"));

        // Wrong verify token -> 403.
        let bad_token = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=abc",
            "",
            &[],
        )
        .await;
        assert_eq!(bad_token.status, 403);

        // Wrong mode -> 403.
        let bad_mode = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=unsubscribe&hub.verify_token=whatsapp-verify-token&hub.challenge=abc",
            "",
            &[],
        )
        .await;
        assert_eq!(bad_mode.status, 403);

        // XSS challenge -> 400.
        let xss = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=whatsapp-verify-token&hub.challenge=%3Cscript%3Ealert(1)%3C/script%3E",
            "",
            &[],
        )
        .await;
        assert_eq!(xss.status, 400);

        // Control character challenge -> 400.
        let ctrl = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=whatsapp-verify-token&hub.challenge=ok%0d%0aX-Injected:1",
            "",
            &[],
        )
        .await;
        assert_eq!(ctrl.status, 400);

        // Oversized (>512 chars) challenge -> 400.
        let long = "c".repeat(513);
        let too_long = request(
            router,
            "GET",
            &format!(
                "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=whatsapp-verify-token&hub.challenge={long}"
            ),
            "",
            &[],
        )
        .await;
        assert_eq!(too_long.status, 400);

        // Unconfigured webhook secret -> 503.
        let unconfigured = request(
            fixture(None, None).router,
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=any&hub.challenge=abc",
            "",
            &[],
        )
        .await;
        assert_eq!(unconfigured.status, 503);
    }

    #[tokio::test]
    async fn msgraph_webhook_validation_token_echoes_plain_text_and_rejects_xss_control_and_oversized()
     {
        let router = fixture(None, Some("msgraph-secret")).router;

        let ok = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph?validationToken=Validation%3AToken-42",
            "",
            &[],
        )
        .await;
        assert_eq!(ok.status, 200, "{}", ok.body);
        assert_eq!(ok.body, "Validation:Token-42");
        assert!(
            ok.header("content-type")
                .is_some_and(|ct| ct.starts_with("text/plain"))
        );
        assert_eq!(ok.header("x-content-type-options"), Some("nosniff"));

        // Reject XSS payload.
        let xss = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph?validationToken=%3Cimg%20src=x%20onerror=alert(1)%3E",
            "",
            &[],
        )
        .await;
        assert_eq!(xss.status, 400);

        // Reject control characters (CRLF response splitting).
        let ctrl = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph?validationToken=abc%0d%0aSet-Cookie:evil=1",
            "",
            &[],
        )
        .await;
        assert_eq!(ctrl.status, 400);

        // Reject > 512 chars.
        let long = "v".repeat(513);
        let too_long = request(
            router.clone(),
            "POST",
            &format!("/webhooks/msgraph?validationToken={long}"),
            "",
            &[],
        )
        .await;
        assert_eq!(too_long.status, 400);

        // Reject empty token.
        let empty = request(
            router,
            "POST",
            "/webhooks/msgraph?validationToken=",
            "",
            &[],
        )
        .await;
        assert_eq!(empty.status, 400);
    }

    #[test]
    fn dashboard_csp_is_strictly_same_origin_without_inline_styles_or_ws_wildcards() {
        let csp = DASHBOARD_CSP;
        assert!(csp.contains("default-src 'self'"), "{csp}");
        // CSP3 matches the same-origin `/ws` upgrade against `'self'`, so no
        // `ws:`/`wss:` schemes are permitted in `connect-src`.
        assert!(csp.contains("connect-src 'self'"), "{csp}");
        assert!(csp.contains("style-src 'self'"), "{csp}");
        assert!(csp.contains("img-src 'self' data: blob:"), "{csp}");
        assert!(csp.contains("object-src 'none'"), "{csp}");
        assert!(csp.contains("frame-ancestors 'none'"), "{csp}");
        assert!(csp.contains("base-uri 'none'"), "{csp}");
        assert!(csp.contains("form-action 'self'"), "{csp}");
        // Wildcard WebSocket schemes and inline-style allowances MUST NOT return.
        assert!(!csp.contains("unsafe-inline"), "{csp}");
        assert!(!csp.contains(" ws:"), "{csp}");
        assert!(!csp.contains(" wss:"), "{csp}");
        // Exactly one directive each, so a second permissive copy cannot hide.
        assert_eq!(csp.matches("connect-src").count(), 1, "{csp}");
        assert_eq!(csp.matches("style-src").count(), 1, "{csp}");
    }

    #[tokio::test]
    async fn websocket_rejects_cross_origin_and_dns_rebinding_without_bearer() {
        let fixture = fixture(None, None);
        let (address, server) = spawn_router(fixture.router).await;

        let same_origin = format!("http://{address}");
        let mut client =
            WsClient::connect_with_headers(address, "/ws", &[("Origin", same_origin.as_str())])
                .await;
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 1, "method": "health" }).to_string())
            .await;
        let response = ws_responses(&mut client, &[1]).await;
        assert_eq!(response[0]["result"]["status"], "ok");
        drop(client);

        for (host, extra_headers) in [
            (
                address.to_string(),
                "Origin: https://attacker.example\r\n".to_owned(),
            ),
            (
                "attacker.example".to_owned(),
                "Origin: http://attacker.example\r\n".to_owned(),
            ),
            (address.to_string(), "Origin: null\r\n".to_owned()),
            (
                address.to_string(),
                format!("Origin: http://user@{address}\r\n"),
            ),
            (
                format!("user@{address}"),
                format!("Origin: http://{address}\r\n"),
            ),
            (
                address.to_string(),
                format!("Origin: http://{address}/\r\n"),
            ),
            (
                address.to_string(),
                format!("Origin: http://{address}/?x=1\r\n"),
            ),
            (
                address.to_string(),
                format!("Origin: http://{address}\r\nOrigin: https://attacker.example\r\n"),
            ),
        ] {
            let mut stream = TcpStream::connect(address).await.unwrap();
            let key =
                base64::engine::general_purpose::STANDARD.encode(uuid::Uuid::new_v4().as_bytes());
            let upgrade = format!(
                "GET /ws HTTP/1.1\r\nHost: {host}\r\n{extra_headers}Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
            );
            stream.write_all(upgrade.as_bytes()).await.unwrap();
            let mut head = [0_u8; 512];
            let read = stream.read(&mut head).await.unwrap();
            let head = String::from_utf8_lossy(&head[..read]);
            assert!(head.starts_with("HTTP/1.1 403"), "{head}");
        }

        // Valid IPv6 loopback Host + Origin matching port is accepted.
        let ipv6_host = format!("[::1]:{}", address.port());
        let mut ipv6_stream = TcpStream::connect(address).await.unwrap();
        let key = base64::engine::general_purpose::STANDARD.encode(uuid::Uuid::new_v4().as_bytes());
        let upgrade = format!(
            "GET /ws HTTP/1.1\r\nHost: {ipv6_host}\r\nOrigin: http://{ipv6_host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        ipv6_stream.write_all(upgrade.as_bytes()).await.unwrap();
        let mut head = [0_u8; 512];
        let read = ipv6_stream.read(&mut head).await.unwrap();
        let head = String::from_utf8_lossy(&head[..read]);
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");

        server.abort();
    }

    #[tokio::test]
    async fn browser_ws_first_frame_auth_succeeds_and_rejects_unauthenticated_requests() {
        let agent = MockAgent::new("authed");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"ws-auth-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                bearer_token: Some(Zeroizing::new("browser-secret".to_owned())),
                ws_auth_timeout: Duration::from_millis(120),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;

        // 1. Browser WS (no Authorization header) authenticates with first-frame `auth` RPC.
        let mut client = WsClient::connect_with_headers(address, "/ws", &[]).await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "auth",
                    "params": { "token": "browser-secret" }
                })
                .to_string(),
            )
            .await;
        let auth_resp = ws_responses(&mut client, &[1]).await;
        assert_eq!(auth_resp[0]["result"]["authenticated"], true);
        client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 2, "method": "health" }).to_string())
            .await;
        let health_resp = ws_responses(&mut client, &[2]).await;
        assert_eq!(health_resp[0]["result"]["status"], "ok");

        // 2. Non-auth RPC before `auth` returns -32001 Unauthorized and closes socket.
        let mut unauth = WsClient::connect_with_headers(address, "/ws", &[]).await;
        unauth
            .send_text(&json!({ "jsonrpc": "2.0", "id": 10, "method": "session.list" }).to_string())
            .await;
        let err_frame: Value = serde_json::from_str(
            &timeout(Duration::from_secs(2), unauth.next_text())
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(err_frame["id"], 10);
        assert_eq!(err_frame["error"]["code"], -32001);
        assert_eq!(
            timeout(Duration::from_secs(2), unauth.next_text())
                .await
                .unwrap(),
            ""
        );

        // 3. Invalid token in `auth` returns -32001 Unauthorized and closes socket.
        let mut bad_token = WsClient::connect_with_headers(address, "/api/ws", &[]).await;
        bad_token
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "auth",
                    "params": { "token": "wrong-secret" }
                })
                .to_string(),
            )
            .await;
        let bad_frame: Value = serde_json::from_str(
            &timeout(Duration::from_secs(2), bad_token.next_text())
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(bad_frame["id"], 11);
        assert_eq!(bad_frame["error"]["code"], -32001);

        // 4. First-frame auth timeout returns -32001 and closes socket.
        let mut idle = WsClient::connect_with_headers(address, "/ws", &[]).await;
        let timeout_frame: Value = serde_json::from_str(
            &timeout(Duration::from_secs(2), idle.next_text())
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(timeout_frame["error"]["code"], -32001);

        // 5. Non-browser Authorization header still authenticates immediately on upgrade.
        let mut header_client = WsClient::connect_with_headers(
            address,
            "/ws",
            &[("Authorization", "Bearer browser-secret")],
        )
        .await;
        header_client
            .send_text(&json!({ "jsonrpc": "2.0", "id": 20, "method": "health" }).to_string())
            .await;
        let header_resp = ws_responses(&mut header_client, &[20]).await;
        assert_eq!(header_resp[0]["result"]["status"], "ok");

        // 6. Wrong Authorization header is rejected with HTTP 401 before upgrade.
        let mut stream = TcpStream::connect(address).await.unwrap();
        let key = base64::engine::general_purpose::STANDARD.encode(uuid::Uuid::new_v4().as_bytes());
        let bad_upgrade = format!(
            "GET /ws HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer wrong\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(bad_upgrade.as_bytes()).await.unwrap();
        let mut head = [0_u8; 512];
        let read = stream.read(&mut head).await.unwrap();
        let head = String::from_utf8_lossy(&head[..read]);
        assert!(head.starts_with("HTTP/1.1 401"), "{head}");

        server.abort();
    }

    #[tokio::test]
    async fn whatsapp_post_verifies_meta_hub_signature_and_parses_cloud_api_payload() {
        let agent = MockAgent::new("whatsapp reply");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"wa-pairing-secret").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("whatsapp", "15551234567", &code).unwrap();
        }
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing,
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("generic-fallback-secret".to_owned())),
                whatsapp_app_secret: Some(Zeroizing::new("meta-app-secret".to_owned())),
                whatsapp_verify_token: Some(Zeroizing::new("meta-verify-token".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        // Dedicated WHATSAPP_VERIFY_TOKEN takes precedence on GET /webhooks/whatsapp.
        let verify_ok = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=meta-verify-token&hub.challenge=echo-ok",
            "",
            &[],
        )
        .await;
        assert_eq!(verify_ok.status, 200);
        assert_eq!(verify_ok.body, "echo-ok");

        let verify_wrong = request(
            router.clone(),
            "GET",
            "/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=generic-fallback-secret&hub.challenge=echo-ok",
            "",
            &[],
        )
        .await;
        assert_eq!(verify_wrong.status, 403);

        // Real Meta Cloud API envelope with status change + image message + text message.
        let body = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "id": "BIZ-1",
                "changes": [
                    { "field": "messages", "value": { "statuses": [{ "id": "wamid.status" }] } },
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                { "from": "15551234567", "type": "image", "image": { "id": "img-1" } },
                                { "from": "15551234567", "id": "wamid.test.1", "type": "text", "text": { "body": "hello from meta" } }
                            ]
                        }
                    }
                ]
            }]
        })
        .to_string();
        let hub_sig = format!("sha256={}", signature("meta-app-secret", &body));

        let ok = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            &body,
            &[("X-Hub-Signature-256", hub_sig)],
        )
        .await;
        assert_eq!(ok.status, 200, "{}", ok.body);
        assert_eq!(ok.json()["response"], "whatsapp reply");
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);

        // Status-only Meta delivery receipt returns 202 without invoking the agent.
        let status_only = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{ "value": { "statuses": [{ "id": "wamid.1", "status": "read" }] } }]
            }]
        })
        .to_string();
        let status_sig = format!("sha256={}", signature("meta-app-secret", &status_only));
        let accepted = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            &status_only,
            &[("X-Hub-Signature-256", status_sig)],
        )
        .await;
        assert_eq!(accepted.status, 202, "{}", accepted.body);
        assert_eq!(accepted.json()["processed"], 0);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);

        // Tampered X-Hub-Signature-256 -> 401 before agent execution.
        let tampered = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            &body,
            &[("X-Hub-Signature-256", format!("sha256={}", "00".repeat(32)))],
        )
        .await;
        assert_eq!(tampered.status, 401);

        // Missing sha256= prefix on X-Hub-Signature-256 -> 401.
        let no_prefix = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            &body,
            &[("X-Hub-Signature-256", signature("meta-app-secret", &body))],
        )
        .await;
        assert_eq!(no_prefix.status, 401);

        // Missing signature header altogether -> 401.
        let unsigned = request(router, "POST", "/webhooks/whatsapp", &body, &[]).await;
        assert_eq!(unsigned.status, 401);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn msgraph_post_verifies_client_state_and_rejects_mismatched_or_missing() {
        let agent = MockAgent::new("teams reply");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"msgraph-pairing-secret").unwrap(),
        ));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("msgraph", "teams-user-1", &code).unwrap();
        }
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing,
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("fallback-secret".to_owned())),
                msgraph_client_state: Some(Zeroizing::new("graph-client-state-secret".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        // Valid Microsoft Graph notification authenticated via constant-time clientState.
        let valid_body = json!({
            "value": [{
                "subscriptionId": "sub-1",
                "clientState": "graph-client-state-secret",
                "resourceData": {
                    "chatId": "19:chat@thread.tacv2",
                    "id": "graph-message-valid",
                    "from": { "user": { "id": "teams-user-1" } },
                    "body": { "content": "hello teams" }
                }
            }]
        })
        .to_string();
        let ok = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph",
            &valid_body,
            &[],
        )
        .await;
        assert_eq!(ok.status, 200, "{}", ok.body);
        assert_eq!(ok.json()["response"], "teams reply");
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);

        // Mismatched clientState -> 401 before agent execution.
        let wrong_state = json!({
            "value": [{
                "clientState": "wrong-state",
                "resourceData": {
                    "from": { "user": { "id": "teams-user-1" } },
                    "body": { "content": "spoofed" }
                }
            }]
        })
        .to_string();
        let rejected = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph",
            &wrong_state,
            &[],
        )
        .await;
        assert_eq!(rejected.status, 401);

        // Mixed batch with one valid and one mismatched clientState -> fail closed 401.
        let mixed_batch = json!({
            "value": [
                {
                    "clientState": "graph-client-state-secret",
                    "resourceData": {
                        "from": { "user": { "id": "teams-user-1" } },
                        "body": { "content": "legit" }
                    }
                },
                {
                    "clientState": "attacker-guess",
                    "resourceData": {
                        "from": { "user": { "id": "teams-user-1" } },
                        "body": { "content": "injected" }
                    }
                }
            ]
        })
        .to_string();
        let mixed_resp = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph",
            &mixed_batch,
            &[],
        )
        .await;
        assert_eq!(mixed_resp.status, 401);

        // Missing clientState without x-hermes-signature -> 401.
        let missing_state = json!({
            "value": [{
                "resourceData": {
                    "id": "graph-message-fallback",
                    "from": { "user": { "id": "teams-user-1" } },
                    "body": { "content": "unsigned" }
                }
            }]
        })
        .to_string();
        let missing_resp = request(
            router.clone(),
            "POST",
            "/webhooks/msgraph",
            &missing_state,
            &[],
        )
        .await;
        assert_eq!(missing_resp.status, 401);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);

        // Explicit x-hermes-signature fallback still works when signed with webhook_secret.
        let fallback_headers =
            signed_webhook_headers("fallback-secret", "msgraph", None, &missing_state);
        let fallback_ok = request(
            router,
            "POST",
            "/webhooks/msgraph",
            &missing_state,
            &fallback_headers,
        )
        .await;
        assert_eq!(fallback_ok.status, 200, "{}", fallback_ok.body);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn generic_and_whatsapp_replays_are_deduplicated_across_store_reopens() {
        let directory = tempdir().unwrap();
        let database = directory.path().join("webhook-replay.db");
        let agent = MockAgent::new("replay-safe reply");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"replay-pairing").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            let generic_code = gate.issue_code().unwrap();
            gate.pair("webhook", "alice", &generic_code).unwrap();
            let whatsapp_code = gate.issue_code().unwrap();
            gate.pair("whatsapp", "15551234567", &whatsapp_code)
                .unwrap();
        }
        let generic_body = json!({
            "sender_id": "alice",
            "event_id": "generic-replay-1",
            "text": "run once"
        })
        .to_string();
        let generic_headers =
            signed_webhook_headers("webhook-test-secret", "webhook", None, &generic_body);
        let whatsapp_body = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [{
                            "from": "15551234567",
                            "id": "wamid.replay.1",
                            "type": "text",
                            "text": { "body": "run once" }
                        }]
                    }
                }]
            }]
        })
        .to_string();
        let whatsapp_signature = format!("sha256={}", signature("meta-app-secret", &whatsapp_body));

        for expected_outcome in ["accepted", "duplicate"] {
            let store = Arc::new(StateStore::open(&database).unwrap());
            let (router, store_handle, controls) = build_router_for_test_with_options(
                Arc::new(agent.clone()),
                pairing.clone(),
                TestRouterOptions {
                    webhook_secret: Some(Zeroizing::new("webhook-test-secret".to_owned())),
                    whatsapp_app_secret: Some(Zeroizing::new("meta-app-secret".to_owned())),
                    store: Some(store),
                    ..TestRouterOptions::default()
                },
            )
            .unwrap();
            let generic = request(
                router.clone(),
                "POST",
                "/webhooks/webhook",
                &generic_body,
                &generic_headers,
            )
            .await;
            assert_eq!(generic.status, 200, "{}", generic.body);
            assert_eq!(generic.json()["outcome"], expected_outcome);

            let whatsapp = request(
                router.clone(),
                "POST",
                "/webhooks/whatsapp",
                &whatsapp_body,
                &[("x-hub-signature-256", whatsapp_signature.clone())],
            )
            .await;
            assert_eq!(whatsapp.status, 200, "{}", whatsapp.body);
            assert_eq!(whatsapp.json()["outcome"], expected_outcome);
            drop(controls);
            drop(store_handle);
            drop(router);
        }
        assert_eq!(agent.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn saturated_webhook_claim_is_released_for_a_successful_retry() {
        let agent = MockAgent::new("retry succeeded");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"retry-pairing").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("webhook", "alice", &code).unwrap();
        }
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let (router, first_store, first_controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing.clone(),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("webhook-test-secret".to_owned())),
                store: Some(store.clone()),
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let body = json!({
            "sender_id": "alice",
            "event_id": "retry-after-saturation",
            "text": "retry me"
        })
        .to_string();
        let headers = signed_webhook_headers("webhook-test-secret", "webhook", None, &body);
        let rejected = request(router.clone(), "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(rejected.status, 429, "{}", rejected.body);
        assert_eq!(agent.calls.load(Ordering::SeqCst), 0);
        drop(first_controls);
        drop(first_store);
        drop(router);

        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing,
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("webhook-test-secret".to_owned())),
                store: Some(store),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let retried = request(router, "POST", "/webhooks/webhook", &body, &headers).await;
        assert_eq!(retried.status, 200, "{}", retried.body);
        assert_eq!(retried.json()["outcome"], "accepted");
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn optional_webhook_timestamp_is_fresh_and_hmac_bound() {
        let fixture = paired_fixture();
        let body = json!({ "sender_id": "alice", "text": "timestamped" }).to_string();
        let timestamp = time::OffsetDateTime::now_utc().unix_timestamp().to_string();
        let signed_headers = signed_webhook_headers_at(
            "webhook-test-secret",
            "webhook",
            &timestamp,
            Some("timestamp-event-1"),
            &body,
        );
        let accepted = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &body,
            &signed_headers,
        )
        .await;
        assert_eq!(accepted.status, 200, "{}", accepted.body);
        assert_eq!(accepted.json()["event_id"], "timestamp-event-1");
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 1);

        // Tampering or injecting an unsigned X-Event-Id header cannot bypass replay protection.
        let legacy_body = json!({
            "sender_id": "alice",
            "event_id": "payload-id-1",
            "text": "hello"
        })
        .to_string();
        let mut injected_headers = signed_webhook_headers_at(
            "webhook-test-secret",
            "webhook",
            &timestamp,
            None,
            &legacy_body,
        );
        injected_headers.push(("x-event-id", "forged-replay-id".to_owned()));
        let injected = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &legacy_body,
            &injected_headers,
        )
        .await;
        assert_eq!(injected.status, 401);

        // Changing X-Event-Id on a timestamp+event-id signed webhook returns 401.
        let mut tampered_headers = signed_headers;
        tampered_headers[2].1 = "timestamp-event-tampered".to_owned();
        let tampered = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &body,
            &tampered_headers,
        )
        .await;
        assert_eq!(tampered.status, 401);

        // Signed X-Event-Id conflicting with payload event_id returns 400.
        let conflict_headers = signed_webhook_headers_at(
            "webhook-test-secret",
            "webhook",
            &timestamp,
            Some("header-only-id"),
            &legacy_body,
        );
        let conflict = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &legacy_body,
            &conflict_headers,
        )
        .await;
        assert_eq!(conflict.status, 400);

        // Duplicate X-Event-Id headers return 400.
        let dup_header = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &body,
            &[
                (
                    "x-hermes-signature",
                    signature("webhook-test-secret", &body),
                ),
                ("x-webhook-timestamp", timestamp.clone()),
                ("x-event-id", "dup-a".to_owned()),
                ("x-event-id", "dup-b".to_owned()),
            ],
        )
        .await;
        assert_eq!(dup_header.status, 400);

        let unbound = json!({
            "sender_id": "alice",
            "event_id": "timestamp-event-2",
            "text": "wrong signature payload"
        })
        .to_string();
        let unbound_signature = signature("webhook-test-secret", &unbound);
        let rejected = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &unbound,
            &[
                ("x-hermes-signature", unbound_signature),
                ("x-webhook-timestamp", timestamp),
            ],
        )
        .await;
        assert_eq!(rejected.status, 401);

        let stale_body = json!({
            "sender_id": "alice",
            "event_id": "timestamp-event-3",
            "text": "stale"
        })
        .to_string();
        let stale_timestamp = (time::OffsetDateTime::now_utc().unix_timestamp() - 301).to_string();
        let stale_headers = signed_webhook_headers_at(
            "webhook-test-secret",
            "webhook",
            &stale_timestamp,
            None,
            &stale_body,
        );
        let stale = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &stale_body,
            &stale_headers,
        )
        .await;
        assert_eq!(stale.status, 401);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn mixed_whatsapp_batch_completes_each_item_and_retry_does_not_rerun_successes() {
        let agent = MockAgent::new("batch reply");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"batch-pairing").unwrap()));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("whatsapp", "15551234567", &code).unwrap();
        }
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent.clone()),
            pairing,
            TestRouterOptions {
                whatsapp_app_secret: Some(Zeroizing::new("meta-app-secret".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let body = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [
                            {
                                "from": "15551234567",
                                "id": "wamid.batch.accepted",
                                "type": "text",
                                "text": { "body": "first item" }
                            },
                            {
                                "from": "15550000000",
                                "id": "wamid.batch.rejected",
                                "type": "text",
                                "text": { "body": "second item" }
                            }
                        ]
                    }
                }]
            }]
        })
        .to_string();
        let signature = format!("sha256={}", signature("meta-app-secret", &body));

        let first = request(
            router.clone(),
            "POST",
            "/webhooks/whatsapp",
            &body,
            &[("x-hub-signature-256", signature.clone())],
        )
        .await;
        assert_eq!(first.status, 200, "{}", first.body);
        let first_json = first.json();
        assert_eq!(first_json["summary"]["accepted"], 1);
        assert_eq!(first_json["summary"]["rejected"], 1);
        assert_eq!(first_json["responses"][0]["outcome"], "accepted");
        assert_eq!(first_json["responses"][1]["outcome"], "rejected");
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);

        let retry = request(
            router,
            "POST",
            "/webhooks/whatsapp",
            &body,
            &[("x-hub-signature-256", signature)],
        )
        .await;
        assert_eq!(retry.status, 200, "{}", retry.body);
        let retry_json = retry.json();
        assert_eq!(retry_json["summary"]["duplicate"], 1);
        assert_eq!(retry_json["summary"]["rejected"], 1);
        assert_eq!(retry_json["responses"][0]["outcome"], "duplicate");
        assert_eq!(retry_json["responses"][1]["outcome"], "rejected");
        assert_eq!(agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn replayed_webhook_approve_and_pair_are_deduplicated_without_side_effects() {
        let broker = Arc::new(GatewayApprovalBroker::with_timeout(Duration::from_secs(5)));
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"control-replay-pairing").unwrap(),
        ));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("webhook", "alice", &code).unwrap();
        }
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(MockAgent::new("unused")),
            Arc::clone(&pairing),
            TestRouterOptions {
                webhook_secret: Some(Zeroizing::new("webhook-test-secret".to_owned())),
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();

        let session_digest = {
            use sha2::Digest;
            let mut hasher = Sha256::new();
            hasher.update(b"webhook:alice");
            format!("webhook-{}", &hex::encode(hasher.finalize())[..32])
        };
        let first_prompt = broker.register(&session_digest);
        let approve_body = json!({
            "sender_id": "alice",
            "event_id": "approve-evt-1",
            "text": "/approve"
        })
        .to_string();
        let approve_headers =
            signed_webhook_headers("webhook-test-secret", "webhook", None, &approve_body);
        let first = request(
            router.clone(),
            "POST",
            "/webhooks/webhook",
            &approve_body,
            &approve_headers,
        )
        .await;
        assert_eq!(first.status, 200, "{}", first.body);
        assert_eq!(first.json()["outcome"], "accepted");
        assert_eq!(first_prompt.await.unwrap(), ApprovalChoice::ApproveOnce);

        // Replaying the exact signed /approve must NOT approve a later pending prompt.
        let mut second_prompt = broker.register(&session_digest);
        let replay = request(
            router.clone(),
            "POST",
            "/webhooks/webhook",
            &approve_body,
            &approve_headers,
        )
        .await;
        assert_eq!(replay.status, 200, "{}", replay.body);
        assert_eq!(replay.json()["outcome"], "duplicate");
        assert_eq!(replay.json()["duplicate"], true);
        assert!(second_prompt.try_recv().is_err());

        // Replaying a failing /pair event with the same event_id does not trigger lockout.
        let bad_pair_body = json!({
            "sender_id": "mallory",
            "event_id": "pair-evt-1",
            "text": "/pair WRONG123"
        })
        .to_string();
        let bad_pair_headers =
            signed_webhook_headers("webhook-test-secret", "webhook", None, &bad_pair_body);
        let first_pair = request(
            router.clone(),
            "POST",
            "/webhooks/webhook",
            &bad_pair_body,
            &bad_pair_headers,
        )
        .await;
        assert_eq!(first_pair.status, 403);
        for _ in 0..6 {
            let dup = request(
                router.clone(),
                "POST",
                "/webhooks/webhook",
                &bad_pair_body,
                &bad_pair_headers,
            )
            .await;
            assert_eq!(dup.status, 200, "{}", dup.body);
            assert_eq!(dup.json()["outcome"], "duplicate");
        }
        assert!(
            !pairing
                .lock()
                .unwrap()
                .is_sender_locked("webhook", "mallory")
        );
    }

    #[tokio::test]
    async fn webhook_batch_returns_429_on_mixed_saturation_and_500_on_all_server_errors() {
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"batch-status-pairing").unwrap(),
        ));
        {
            let mut gate = pairing.lock().unwrap();
            let code = gate.issue_code().unwrap();
            gate.pair("whatsapp", "15551234567", &code).unwrap();
        }
        // Mixed accepted (/approve bypasses turn permits) + 429 (turn text under cap=0) -> 429.
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(MockAgent::new("unused")),
            Arc::clone(&pairing),
            TestRouterOptions {
                whatsapp_app_secret: Some(Zeroizing::new("meta-app-secret".to_owned())),
                max_concurrent_turns_global: 0,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let mixed_body = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [
                            {
                                "from": "15551234567",
                                "id": "wamid.mix.approve",
                                "type": "text",
                                "text": { "body": "/approve" }
                            },
                            {
                                "from": "15551234567",
                                "id": "wamid.mix.saturated",
                                "type": "text",
                                "text": { "body": "needs permit" }
                            }
                        ]
                    }
                }]
            }]
        })
        .to_string();
        let mixed_sig = format!("sha256={}", signature("meta-app-secret", &mixed_body));
        let mixed = request(
            router,
            "POST",
            "/webhooks/whatsapp",
            &mixed_body,
            &[("x-hub-signature-256", mixed_sig)],
        )
        .await;
        assert_eq!(mixed.status, 429, "{}", mixed.body);
        assert_eq!(mixed.json()["summary"]["accepted"], 1);
        assert_eq!(mixed.json()["summary"]["rejected"], 1);

        // All-5xx batch (poisoned store) must return 500, not 200.
        let (err_router, err_store, _err_controls) = build_router_for_test_with_options(
            Arc::new(MockAgent::new("unused")),
            pairing,
            TestRouterOptions {
                whatsapp_app_secret: Some(Zeroizing::new("meta-app-secret".to_owned())),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let poison_store = Arc::clone(&err_store);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            poison_store.poison_lock_for_test();
        }));
        let err_body = json!({
            "object": "whatsapp_business_account",
            "entry": [{
                "changes": [{
                    "value": {
                        "messages": [
                            { "from": "15551234567", "id": "wamid.err.1", "type": "text", "text": { "body": "a" } },
                            { "from": "15551234567", "id": "wamid.err.2", "type": "text", "text": { "body": "b" } }
                        ]
                    }
                }]
            }]
        })
        .to_string();
        let err_sig = format!("sha256={}", signature("meta-app-secret", &err_body));
        let err_resp = request(
            err_router,
            "POST",
            "/webhooks/whatsapp",
            &err_body,
            &[("x-hub-signature-256", err_sig)],
        )
        .await;
        assert_eq!(err_resp.status, 500, "{}", err_resp.body);
        assert_eq!(err_resp.json()["summary"]["error"], 2);
    }

    #[tokio::test]
    async fn websocket_turn_steer_reaches_real_agent_steer_session() {
        let fixture = scripted_agent_fixture(&["steered reply"]);
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"steer-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test(
            fixture.agent.clone(),
            pairing,
            None,
            None,
            GatewayConfig::default(),
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "turn.steer",
                    "params": { "session_id": "steer-live", "prompt": "focus on security tests" }
                })
                .to_string(),
            )
            .await;
        let responses = ws_responses(&mut client, &[1]).await;
        assert_eq!(responses[0]["result"]["queued"], true);
        assert_eq!(
            fixture
                .agent
                .drain_steers_for(&SessionId("steer-live".to_owned())),
            vec!["focus on security tests".to_owned()]
        );
        server.abort();
    }

    #[tokio::test]
    async fn websocket_approval_respond_unblocks_broker_and_fails_closed_on_drop_or_timeout() {
        use hermes_agent::{ApprovalHandler, ApprovalRequest};
        use hermes_security::RiskLevel;

        let broker = Arc::new(GatewayApprovalBroker::with_timeout(Duration::from_secs(5)));
        let agent = MockAgent::new("unused");
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"approval-pairing").unwrap()));
        let (router, _store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                approval_broker: Some(Arc::clone(&broker)),
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;
        let mut client = WsClient::connect(address).await;

        // Park a real ApprovalHandler request and associate a tool call_id alias.
        let session_id = SessionId("sess-approve-1".to_owned());
        let broker_task = Arc::clone(&broker);
        let parked = tokio::spawn(async move {
            broker_task
                .request_approval(ApprovalRequest::new(
                    session_id,
                    "terminal".to_owned(),
                    json!({ "command": "rm -rf /tmp/demo" }),
                    "destructive command".to_owned(),
                    RiskLevel::High,
                ))
                .await
                .unwrap()
        });
        // Wait until the approval is parked in the broker.
        timeout(Duration::from_secs(1), async {
            while broker.pending_count() == 0 {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        broker.associate_call_id("sess-approve-1", "call-ws-42");

        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "approval.respond",
                    "params": { "approval_id": "call-ws-42", "choice": "approve_once" }
                })
                .to_string(),
            )
            .await;
        let responses = ws_responses(&mut client, &[1]).await;
        assert_eq!(responses[0]["result"]["accepted"], true);
        assert_eq!(
            timeout(Duration::from_secs(1), parked)
                .await
                .unwrap()
                .unwrap(),
            ApprovalChoice::ApproveOnce
        );

        // Unknown / already-resolved approval returns accepted: false.
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "approval.respond",
                    "params": { "approval_id": "missing-id", "choice": "deny" }
                })
                .to_string(),
            )
            .await;
        let missing = ws_responses(&mut client, &[2]).await;
        assert_eq!(missing[0]["result"]["accepted"], false);

        // Broker fails closed to Deny on timeout.
        let short_broker = GatewayApprovalBroker::with_timeout(Duration::from_millis(40));
        let timed_out = short_broker
            .request_approval(ApprovalRequest::new(
                SessionId("timeout-sess".to_owned()),
                "terminal".to_owned(),
                json!({ "command": "ls" }),
                "timed out".to_owned(),
                RiskLevel::Medium,
            ))
            .await
            .unwrap();
        assert_eq!(timed_out, ApprovalChoice::Deny);
        assert_eq!(short_broker.pending_count(), 0);

        // Broker fails closed to Deny when a pending approval is superseded/dropped.
        let drop_broker = Arc::new(GatewayApprovalBroker::with_timeout(Duration::from_secs(5)));
        let rx = drop_broker.register("superseded-id");
        let _replacement = drop_broker.register("superseded-id");
        assert!(rx.await.is_err());

        server.abort();
    }

    #[tokio::test]
    async fn serve_shutdown_cancels_active_turns_and_closes_idle_websocket() {
        struct BlockingShutdownAgent {
            started: Arc<tokio::sync::Notify>,
            cancelled: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl GatewayAgent for BlockingShutdownAgent {
            async fn execute_turn(
                &self,
                _session_id: &SessionId,
                _prompt: &str,
                _events: Option<crate::server::EventSender>,
                mut cancel: watch::Receiver<bool>,
            ) -> HermesResult<TurnOutput> {
                self.started.notify_one();
                loop {
                    if *cancel.borrow_and_update() {
                        self.cancelled.store(true, Ordering::SeqCst);
                        return Err(HermesError::Cancelled("shutdown".to_owned()));
                    }
                    if cancel.changed().await.is_err() {
                        return Err(HermesError::Cancelled("channel closed".to_owned()));
                    }
                }
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let agent: Arc<dyn GatewayAgent> = Arc::new(BlockingShutdownAgent {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
        });
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server_task = tokio::spawn(crate::server::serve_for_test(listener, agent, shutdown_rx));

        // Keep an idle WebSocket client open (never closed by the client).
        let mut idle_ws = WsClient::connect(address).await;

        // Start a parked HTTP turn that only returns once cancelled.
        let http_task = tokio::spawn(openai_http_request(address, "sess-shutdown", "hold", false));
        timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();

        // A false update must not trigger shutdown or cancel the active turn.
        let _ = shutdown_tx.send(false);
        sleep(Duration::from_millis(20)).await;
        assert!(!cancelled.load(Ordering::SeqCst));
        assert!(!server_task.is_finished());

        // Triggering shutdown must cancel the active turn, close the idle WS,
        // and let `serve` return Ok(()) promptly without hanging.
        let _ = shutdown_tx.send(true);
        timeout(Duration::from_secs(2), server_task)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(cancelled.load(Ordering::SeqCst));

        // The idle WebSocket must be closed by the server (Close frame or EOF).
        let mut buffer = [0_u8; 64];
        let mut closed = false;
        timeout(Duration::from_secs(2), async {
            loop {
                match idle_ws.stream.read(&mut buffer).await {
                    Ok(0) | Err(_) => {
                        closed = true;
                        break;
                    }
                    Ok(n) => {
                        // RFC 6455 close frame opcode is 0x8.
                        if (buffer[0] & 0x0f) == 0x08 || n == 0 {
                            closed = true;
                            break;
                        }
                    }
                }
            }
        })
        .await
        .unwrap();
        assert!(closed);

        let response = timeout(Duration::from_secs(2), http_task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn global_turn_permit_exhaustion_rejects_excess_without_creating_sessions() {
        let (agent, mut started_rx, mut dropped_rx) = streaming_test_agent();
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"global-cap-pairing").unwrap()));
        let (router, store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                max_concurrent_turns_global: 2,
                max_concurrent_turns_per_conn: 2,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;

        // 1. Occupy slot 1 with a parked SSE turn.
        let mut sse = openai_http_request(address, "sess-http-1", "park-http", true).await;
        assert_eq!(sse.status(), reqwest::StatusCode::OK);
        let _initial = timeout(Duration::from_secs(2), sse.chunk())
            .await
            .unwrap()
            .unwrap();

        // 2. Occupy slot 2 with a parked WS turn.
        let mut ws = WsClient::connect(address).await;
        ws.send_text(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "turn.send",
                "params": { "session_id": "sess-ws-1", "prompt": "park-ws" }
            })
            .to_string(),
        )
        .await;

        let mut started = Vec::new();
        for _ in 0..2 {
            started.push(
                timeout(Duration::from_secs(2), started_rx.recv())
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        started.sort();
        assert_eq!(started, vec!["park-http", "park-ws"]);

        // 3. Excess HTTP (sync & SSE) and WS turns are rejected without creating sessions.
        let rejected_http =
            openai_http_request(address, "sess-http-rejected", "hello", false).await;
        assert_eq!(
            rejected_http.status(),
            reqwest::StatusCode::TOO_MANY_REQUESTS
        );
        assert!(
            store
                .get_session(&SessionId("sess-http-rejected".to_owned()))
                .unwrap()
                .is_none()
        );

        let rejected_sse = openai_http_request(address, "sess-sse-rejected", "hello", true).await;
        assert_eq!(
            rejected_sse.status(),
            reqwest::StatusCode::TOO_MANY_REQUESTS
        );
        assert!(
            store
                .get_session(&SessionId("sess-sse-rejected".to_owned()))
                .unwrap()
                .is_none()
        );

        ws.send_text(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "turn.send",
                "params": { "session_id": "sess-ws-rejected", "prompt": "hello" }
            })
            .to_string(),
        )
        .await;
        let ws_err = ws_responses(&mut ws, &[2]).await;
        assert_eq!(ws_err[0]["error"]["code"], -32029);
        assert!(
            store
                .get_session(&SessionId("sess-ws-rejected".to_owned()))
                .unwrap()
                .is_none()
        );

        // 4. Cancelling the WS turn still succeeds under saturation and frees its permit.
        ws.send_text(
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "turn.cancel",
                "params": { "session_id": "sess-ws-1" }
            })
            .to_string(),
        )
        .await;
        let cancel_resp = ws_responses(&mut ws, &[1, 3]).await;
        let cancel_ack = cancel_resp.iter().find(|r| r["id"] == json!(3)).unwrap();
        assert_eq!(cancel_ack["result"]["cancelled"], true);
        assert_eq!(
            timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap(),
            Some("park-ws".to_owned())
        );
        let recovered = openai_http_request(address, "sess-after-cancel", "ok", false).await;
        assert_eq!(recovered.status(), reqwest::StatusCode::OK);

        // 5. Dropping the SSE stream cancels it and frees its permit too.
        drop(sse);
        assert_eq!(
            timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap(),
            Some("park-http".to_owned())
        );
        // Yield briefly for SSE abort task cleanup to release its permit.
        let mut admitted = false;
        for _ in 0..40 {
            let mut s1 = openai_http_request(address, "sess-recheck-1", "park-r1", true).await;
            if s1.status() != reqwest::StatusCode::OK {
                sleep(Duration::from_millis(10)).await;
                continue;
            }
            let _ = s1.chunk().await;
            let s2 = openai_http_request(address, "sess-recheck-2", "ok", false).await;
            if s2.status() == reqwest::StatusCode::OK {
                admitted = true;
                drop(s1);
                break;
            }
            drop(s1);
            sleep(Duration::from_millis(10)).await;
        }
        assert!(admitted, "SSE permit was not released after drop");
        server.abort();
    }

    #[tokio::test]
    async fn per_connection_ws_turn_permit_exhaustion_isolates_other_connections() {
        let (agent, mut started_rx, mut dropped_rx) = streaming_test_agent();
        let pairing = Arc::new(Mutex::new(PairingGate::new(b"conn-cap-pairing").unwrap()));
        let (router, store, _controls) = build_router_for_test_with_options(
            Arc::new(agent),
            pairing,
            TestRouterOptions {
                max_concurrent_turns_global: 3,
                max_concurrent_turns_per_conn: 1,
                ..TestRouterOptions::default()
            },
        )
        .unwrap();
        let (address, server) = spawn_router(router).await;

        let mut client_a = WsClient::connect(address).await;
        let mut client_b = WsClient::connect(address).await;
        client_a
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "turn.send",
                    "params": { "session_id": "sess-a1", "prompt": "park-a1" }
                })
                .to_string(),
            )
            .await;
        assert_eq!(
            timeout(Duration::from_secs(2), started_rx.recv())
                .await
                .unwrap(),
            Some("park-a1".to_owned())
        );

        // Second concurrent turn on client_a is rejected without creating a session.
        client_a
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "turn.send",
                    "params": { "session_id": "sess-a2", "prompt": "park-a2" }
                })
                .to_string(),
            )
            .await;
        let a_err = ws_responses(&mut client_a, &[2]).await;
        assert_eq!(a_err[0]["error"]["code"], -32029);
        assert!(
            store
                .get_session(&SessionId("sess-a2".to_owned()))
                .unwrap()
                .is_none()
        );

        // client_b still has its own per-connection permit and global headroom.
        client_b
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 10,
                    "method": "turn.send",
                    "params": { "session_id": "sess-b1", "prompt": "ok-b1" }
                })
                .to_string(),
            )
            .await;
        let b_ok = ws_responses(&mut client_b, &[10]).await;
        assert_eq!(b_ok[0]["result"]["response"], "completed: ok-b1");

        // Disconnecting client_a cancels park-a1 cleanly and drops its permits.
        drop(client_a);
        assert_eq!(
            timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap(),
            Some("park-a1".to_owned())
        );
        server.abort();
    }

    #[tokio::test]
    async fn websocket_session_history_paginates_and_clamps_limit_preserving_legacy_array() {
        let fixture = fixture(None, None);
        let session_id = SessionId("sess-hist".to_owned());
        let now = time::OffsetDateTime::now_utc();
        fixture
            .store
            .create_session(&hermes_core::SessionMetadata {
                id: session_id.clone(),
                title: "History".to_owned(),
                platform: "ws".to_owned(),
                provider: "mock".to_owned(),
                model: "hermes".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            })
            .unwrap();
        for index in 1..=5 {
            fixture
                .store
                .append_message(
                    &session_id,
                    &hermes_core::Message::user(format!("h-{index}")),
                )
                .unwrap();
        }
        let big_id = SessionId("sess-hist-big".to_owned());
        fixture
            .store
            .create_session(&hermes_core::SessionMetadata {
                id: big_id.clone(),
                title: "Big History".to_owned(),
                platform: "ws".to_owned(),
                provider: "mock".to_owned(),
                model: "hermes".to_owned(),
                cwd: "/".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            })
            .unwrap();
        for index in 1..=205 {
            fixture
                .store
                .append_message(&big_id, &hermes_core::Message::user(format!("b-{index}")))
                .unwrap();
        }

        let (address, server) = spawn_router(fixture.router).await;
        let mut client = WsClient::connect(address).await;

        // Legacy call (no pagination params) returns a JSON array capped at default 200.
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "session.history",
                    "params": { "session_id": "sess-hist" }
                })
                .to_string(),
            )
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "session.history",
                    "params": { "session_id": "sess-hist-big" }
                })
                .to_string(),
            )
            .await;
        // Paginated calls return { messages, has_more, next_after_seq }.
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "session.history",
                    "params": { "session_id": "sess-hist", "limit": 2 }
                })
                .to_string(),
            )
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "session.history",
                    "params": { "session_id": "sess-hist", "after_seq": 2, "limit": 2 }
                })
                .to_string(),
            )
            .await;
        client
            .send_text(
                &json!({
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "session.history",
                    "params": { "session_id": "sess-hist", "offset": 4, "limit": 999_999 }
                })
                .to_string(),
            )
            .await;

        let responses = ws_responses(&mut client, &[1, 2, 3, 4, 5]).await;
        let by_id = |id: i64| responses.iter().find(|r| r["id"] == json!(id)).unwrap();
        assert_eq!(by_id(1)["result"].as_array().unwrap().len(), 5);
        assert_eq!(by_id(2)["result"].as_array().unwrap().len(), 200);
        assert_eq!(by_id(3)["result"]["messages"].as_array().unwrap().len(), 2);
        assert_eq!(by_id(3)["result"]["has_more"], true);
        assert_eq!(by_id(3)["result"]["next_after_seq"], 2);
        assert_eq!(by_id(4)["result"]["messages"][0]["content"], "h-3");
        assert_eq!(by_id(4)["result"]["messages"][1]["content"], "h-4");
        assert_eq!(by_id(4)["result"]["has_more"], true);
        assert_eq!(by_id(5)["result"]["messages"].as_array().unwrap().len(), 1);
        assert_eq!(by_id(5)["result"]["messages"][0]["content"], "h-5");
        assert_eq!(by_id(5)["result"]["has_more"], false);
        server.abort();
    }
}
