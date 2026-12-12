//! Hermes network gateway.
//!
//! This crate exposes an OpenAI-compatible HTTP API, a versioned JSON-RPC
//! WebSocket API, signed messaging-platform webhooks, and an Agent Client
//! Protocol transport over arbitrary asynchronous byte streams.

#![forbid(unsafe_code)]

pub mod acp;
pub mod adapters;
pub mod guard;
pub mod protocol;
pub mod server;
pub mod stream;

pub use acp::*;
pub use adapters::*;
pub use guard::*;
pub use protocol::*;
pub use server::*;
pub use stream::*;

/// Crate semantic version.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use axum::Router;
    use base64::Engine;
    use hermes_core::{
        ApprovalChoice, GatewayConfig, HermesError, HermesResult, SessionId, TokenUsage,
    };
    use hermes_cron::{CronScheduler, MissedRunPolicy};
    use hermes_security::PairingGate;
    use hermes_storage::StateStore;
    use hmac::{Hmac, Mac};
    use serde_json::{Value, json};
    use sha2::Sha256;
    use tokio::io::{
        AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf,
        WriteHalf,
    };
    use tokio::net::{TcpListener, TcpStream};
    use tokio::task::JoinHandle;
    use tokio::time::{sleep, timeout};
    use zeroize::Zeroizing;

    use super::*;
    use crate::server::{
        GatewayAgent, TurnControls, TurnOutput, build_router_for_test, run_controlled_turn,
        stable_chunks, verify_webhook_signature,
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
        ) -> HermesResult<TurnOutput> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if !self.delay.is_zero() {
                sleep(self.delay).await;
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

    #[allow(dead_code)]
    struct Fixture {
        router: Router,
        agent: MockAgent,
        pairing: Arc<Mutex<PairingGate>>,
        controls: Arc<TurnControls>,
        store: Arc<StateStore>,
    }

    fn fixture(bearer: Option<&str>, webhook: Option<&str>) -> Fixture {
        let agent = MockAgent::new("gateway test response");
        let pairing = Arc::new(Mutex::new(
            PairingGate::new(b"test-pairing-secret").unwrap(),
        ));
        let (router, store, controls) = build_router_for_test(
            Arc::new(agent.clone()),
            pairing.clone(),
            bearer.map(|token| Zeroizing::new(token.to_owned())),
            webhook.map(|secret| Zeroizing::new(secret.to_owned())),
            GatewayConfig::default(),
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

    struct TestResponse {
        status: u16,
        body: String,
    }

    impl TestResponse {
        fn json(&self) -> Value {
            serde_json::from_str(&self.body).unwrap()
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
        let status = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        TestResponse {
            status,
            body: body.to_owned(),
        }
    }

    fn signature(secret: &str, body: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(secret.as_bytes()).unwrap();
        mac.update(body.as_bytes());
        hex::encode(mac.finalize().into_bytes())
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
        let body = json!({ "sender_id": "alice", "text": "hello" }).to_string();
        let signature = signature("webhook-test-secret", &body);
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[("x-hermes-signature", signature)],
        )
        .await;
        assert_eq!(response.status, 200, "{}", response.body);
        assert_eq!(response.json()["response"], "gateway test response");
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn tampered_webhook_is_rejected_before_agent_execution() {
        let fixture = paired_fixture();
        let body = json!({ "sender_id": "alice", "text": "hello" }).to_string();
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[("x-hermes-signature", "00".repeat(32))],
        )
        .await;
        assert_eq!(response.status, 401);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn unpaired_webhook_sender_is_rejected() {
        let fixture = fixture(None, Some("webhook-test-secret"));
        let body = json!({ "sender_id": "mallory", "text": "hello" }).to_string();
        let signature = signature("webhook-test-secret", &body);
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[("x-hermes-signature", signature)],
        )
        .await;
        assert_eq!(response.status, 403);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn signed_pairing_command_authorizes_subsequent_turns() {
        let fixture = fixture(None, Some("webhook-test-secret"));
        let code = fixture.pairing.lock().unwrap().issue_code().unwrap();
        let pair = json!({ "sender_id": "bob", "text": format!("/pair {code}") }).to_string();
        let pair_signature = signature("webhook-test-secret", &pair);
        let response = request(
            fixture.router.clone(),
            "POST",
            "/webhooks/webhook",
            &pair,
            &[("x-hermes-signature", pair_signature)],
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
        let body = json!({ "sender_id": "alice", "text": "/stop" }).to_string();
        let signature = signature("webhook-test-secret", &body);
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[("x-hermes-signature", signature)],
        )
        .await;
        assert_eq!(response.status, 200);
        assert_eq!(fixture.agent.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn layer_one_approve_bypasses_the_agent() {
        let fixture = paired_fixture();
        let body = json!({ "sender_id": "alice", "text": "/approve session" }).to_string();
        let signature = signature("webhook-test-secret", &body);
        let response = request(
            fixture.router,
            "POST",
            "/webhooks/webhook",
            &body,
            &[("x-hermes-signature", signature)],
        )
        .await;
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
            let (client, server) = tokio::io::duplex(16 * 1024);
            let (reader, writer) = tokio::io::split(client);
            let (server_reader, server_writer) = tokio::io::split(server);
            let backend: Arc<dyn GatewayAgent> = Arc::new(agent);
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

    #[test]
    fn in_memory_cron_and_shutdown_watch_start_ready() {
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(true);
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let cron = Arc::new(CronScheduler::new(store, 1, MissedRunPolicy::RunOnce).unwrap());
        assert!(cron.list_jobs().unwrap().is_empty());
        assert!(*shutdown_rx.borrow());
        shutdown_tx.send(true).unwrap();
    }
}
