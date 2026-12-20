#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Deterministic WebSocket turn-method and streamed-event contract checks.

use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig, TurnObserver, TurnStartInfo};
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, SessionId};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{
    GatewayState, PROTOCOL_VERSION, SessionTurnCoordinator, TurnControls, build_router,
    build_router_with_prompt_submit_chunks_for_test,
};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use zeroize::Zeroizing;

const UPSTREAM_SHA: &str = "37ed0a66f956e69c7d05689d7cdaa23feedd1cee";
const UPSTREAM_PATHS: [&str; 3] = [
    "tui_gateway/contracts/prompt_voice.py",
    "tui_gateway/contracts/sessions.py",
    "tui_gateway/contracts/events.py",
];

type ClientStream = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

struct WsFixture {
    _directory: TempDir,
    agent: Arc<AIAgent>,
    client: ClientStream,
    server: JoinHandle<()>,
}

impl WsFixture {
    async fn connect(responses: &[&str]) -> Self {
        Self::connect_with_webhook_secret(responses, None).await
    }

    async fn connect_with_webhook_secret(responses: &[&str], webhook_secret: Option<&str>) -> Self {
        Self::connect_inner(responses, webhook_secret, None).await
    }

    async fn connect_with_streaming_chunks(chunks: &[&str], webhook_secret: &str) -> Self {
        Self::connect_inner(&[], Some(webhook_secret), Some(chunks)).await
    }

    async fn connect_inner(
        responses: &[&str],
        webhook_secret: Option<&str>,
        streaming_chunks: Option<&[&str]>,
    ) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config: HermesConfig::default(),
                    context_window: 32_768,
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
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent: Arc::clone(&agent),
            store,
            cron,
            coordinator: Arc::new(SessionTurnCoordinator::new()),
            controls: Arc::new(TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"prompt-contract-pairing").unwrap(),
            )),
            bearer_token: None,
            webhook_secret: webhook_secret.map(|secret| Zeroizing::new(secret.to_owned())),
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig::default(),
        });
        let router = match streaming_chunks {
            Some(chunks) => build_router_with_prompt_submit_chunks_for_test(
                &state,
                chunks.iter().map(|chunk| (*chunk).to_owned()).collect(),
            ),
            None => build_router(state),
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        let (client, _) = connect_async(format!("ws://{address}/ws")).await.unwrap();
        Self {
            _directory: directory,
            agent,
            client,
            server,
        }
    }

    async fn send_request(&mut self, id: i64, method: &str, params: Value) {
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        });
        self.client
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
    }

    async fn call(&mut self, id: i64, method: &str, params: Value) -> Value {
        self.send_request(id, method, params).await;
        self.next_frame().await
    }

    async fn next_frame(&mut self) -> Value {
        loop {
            let message = timeout(Duration::from_secs(3), self.client.next())
                .await
                .unwrap()
                .expect("WebSocket closed before the expected frame")
                .unwrap();
            match message {
                Message::Text(text) => return serde_json::from_str(text.as_str()).unwrap(),
                Message::Close(_) => panic!("WebSocket closed before the expected frame"),
                _ => {}
            }
        }
    }

    async fn read_events(&mut self, count: usize) -> Vec<Value> {
        let mut events = Vec::with_capacity(count);
        while events.len() < count {
            let frame = self.next_frame().await;
            assert_eq!(frame["method"], "event", "expected an event: {frame}");
            events.push(frame);
        }
        events
    }
}

impl Drop for WsFixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct BlockingTurnObserver {
    started: tokio::sync::mpsc::UnboundedSender<SessionId>,
    release: Mutex<std_mpsc::Receiver<()>>,
}

impl TurnObserver for BlockingTurnObserver {
    fn on_turn_start(&self, info: &TurnStartInfo) {
        let _ = self.started.send(info.session_id.clone());
        if let Ok(release) = self.release.lock() {
            let _ = release.recv_timeout(Duration::from_secs(30));
        }
    }
}

fn install_blocking_observer(
    fixture: &WsFixture,
) -> (
    std_mpsc::Sender<()>,
    tokio::sync::mpsc::UnboundedReceiver<SessionId>,
) {
    let (started_tx, started_rx) = tokio::sync::mpsc::unbounded_channel();
    let (release_tx, release_rx) = std_mpsc::channel();
    fixture
        .agent
        .add_turn_observer(Arc::new(BlockingTurnObserver {
            started: started_tx,
            release: Mutex::new(release_rx),
        }));
    (release_tx, started_rx)
}

async fn start_blocked_prompt(
    fixture: &mut WsFixture,
    started_rx: &mut tokio::sync::mpsc::UnboundedReceiver<SessionId>,
    id: i64,
    session_id: &str,
) {
    fixture
        .send_request(
            id,
            "prompt.submit",
            json!({ "session_id": session_id, "text": "start turn" }),
        )
        .await;
    let acknowledgement = fixture.next_frame().await;
    assert_eq!(acknowledgement["id"], json!(id));
    assert_eq!(acknowledgement["result"], json!({ "status": "streaming" }));
    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let started = timeout(Duration::from_secs(3), started_rx.recv())
        .await
        .expect("turn did not start")
        .expect("turn observer channel closed");
    assert_eq!(started, SessionId(session_id.to_owned()));
}

async fn next_message_complete(fixture: &mut WsFixture) -> Value {
    loop {
        let frame = fixture.next_frame().await;
        if frame["params"]["type"] == "message.complete" {
            return frame;
        }
    }
}

fn usage() -> Value {
    json!({
        "input": 0,
        "output": 0,
        "reasoning": 0,
        "prompt": 0,
        "completion": 0,
        "total": 0,
        "cache_read": 0,
        "cache_write": 0
    })
}

fn upstream_events(session_id: &str, reply: &str) -> Vec<Value> {
    vec![
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.start",
                "session_id": session_id,
                "payload": {}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.delta",
                "session_id": session_id,
                "payload": {"text": reply}
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {
                "type": "message.complete",
                "session_id": session_id,
                "payload": {
                    "text": reply,
                    "usage": usage(),
                    "status": "complete"
                }
            }
        }),
    ]
}

#[tokio::test]
async fn prompt_submit_starts_a_turn_with_upstream_result_shape() {
    let mut fixture = WsFixture::connect(&["first reply", "native reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({
                "session_id": "submit-shape",
                "text": "first input",
                "profile": null,
                "goal_resume": null
            }),
        )
        .await;
    assert_eq!(
        response,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "protocol": PROTOCOL_VERSION,
            "result": {"status": "streaming"}
        })
    );
    assert_eq!(
        fixture.read_events(3).await,
        upstream_events("submit-shape", "first reply")
    );

    fixture
        .send_request(
            2,
            "turn.send",
            json!({"session_id": "native-shape", "prompt": "native input"}),
        )
        .await;
    let mut native_events = Vec::new();
    let native_response = loop {
        let frame = fixture.next_frame().await;
        if frame["id"] == json!(2) {
            break frame;
        }
        native_events.push(frame);
    };
    assert_eq!(native_response["result"]["response"], "native reply");
    assert_eq!(native_response["result"]["session_id"], "native-shape");
    assert!(native_response["result"].get("status").is_none());
    let event_types: Vec<&str> = native_events
        .iter()
        .map(|event| event["params"]["event"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        event_types,
        ["turn_started", "text_delta", "turn_completed"]
    );
}

#[tokio::test]
async fn prompt_submit_refuses_unimplemented_parameters() {
    let mut fixture = WsFixture::connect(&["accepted reply"]).await;
    let mut id = 1_i64;
    let prompt_cases = [
        ("goal_resume", json!("resume")),
        ("profile", json!("other")),
        ("reply_to", json!({"row_id": 1})),
        ("attachments", json!([])),
        ("skill", json!("review")),
        ("force_new_session", json!(true)),
        ("_hosted_task", Value::Null),
        ("_turn_author", Value::Null),
        ("_hosted_terminal_callback", Value::Null),
        ("_hosted_images", Value::Null),
        ("unknown_parameter", json!(true)),
        ("sessionId", json!("alias")),
        ("text", json!({"parts": []})),
    ];
    for (key, value) in prompt_cases {
        let mut params = json!({"session_id": "strict-params", "text": "not admitted"});
        params[key] = value;
        let response = fixture.call(id, "prompt.submit", params).await;
        assert_eq!(response["error"]["code"], -32602, "prompt.submit {key}");
        assert!(
            response["error"]["message"].as_str().unwrap().contains(key),
            "prompt.submit must name {key}: {response}"
        );
        id += 1;
    }

    for (key, value) in [
        ("profile", json!("other")),
        ("expected_hosted_task_id", json!("hosted-task")),
        ("resume", json!(true)),
    ] {
        let mut params = json!({"session_id": "strict-params"});
        params[key] = value;
        let response = fixture.call(id, "session.interrupt", params).await;
        assert_eq!(response["error"]["code"], -32602, "session.interrupt {key}");
        assert!(
            response["error"]["message"].as_str().unwrap().contains(key),
            "session.interrupt must name {key}: {response}"
        );
        id += 1;
    }

    let steer = fixture
        .call(
            id,
            "session.steer",
            json!({
                "session_id": "strict-params",
                "text": "not admitted",
                "attachments": []
            }),
        )
        .await;
    assert_eq!(steer["error"]["code"], -32602);
    assert!(
        steer["error"]["message"]
            .as_str()
            .unwrap()
            .contains("attachments"),
        "session.steer must name attachments: {steer}"
    );
    id += 1;

    let accepted = fixture
        .call(
            id,
            "prompt.submit",
            json!({"session_id": "strict-params", "text": "accepted input"}),
        )
        .await;
    assert_eq!(accepted["result"], json!({"status": "streaming"}));
    assert_eq!(
        fixture.read_events(3).await,
        upstream_events("strict-params", "accepted reply")
    );
}

#[tokio::test]
async fn session_interrupt_reports_not_interrupted_when_idle() {
    let mut fixture = WsFixture::connect(&[]).await;
    let response = fixture
        .call(
            1,
            "session.interrupt",
            json!({"session_id": "idle-session"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "not_interrupted"}));

    let native = fixture
        .call(2, "turn.cancel", json!({"session_id": "idle-session"}))
        .await;
    assert_eq!(
        native["result"],
        json!({"session_id": "idle-session", "cancelled": false})
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_steer_returns_upstream_result_shape() {
    let mut fixture = WsFixture::connect(&["steered reply"]).await;
    let session = SessionId("steering-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let response = fixture
        .call(
            2,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    assert_eq!(
        response["result"],
        json!({"status": "queued", "text": "course correction"})
    );
    assert_eq!(
        fixture.agent.drain_steers_for(&session),
        ["course correction".to_owned()]
    );

    let native = fixture
        .call(
            3,
            "turn.steer",
            json!({"session_id": session.as_str(), "text": "native correction"}),
        )
        .await;
    assert_eq!(
        native["result"],
        json!({"session_id": session.as_str(), "queued": true})
    );
    assert_eq!(
        fixture.agent.drain_steers_for(&session),
        ["native correction".to_owned()]
    );

    let oversized = "x".repeat(65_537);
    let rejected = fixture
        .call(
            4,
            "session.steer",
            json!({"session_id": session.as_str(), "text": oversized.clone()}),
        )
        .await;
    assert_eq!(
        rejected["result"],
        json!({"status": "rejected", "text": ""})
    );
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);

    release_tx.send(()).unwrap();
    let events = fixture.read_events(2).await;
    assert_eq!(events[0]["params"]["type"], "message.delta");
    assert_eq!(events[0]["params"]["payload"]["text"], "steered reply");
    assert_eq!(events[1]["params"]["type"], "message.complete");
    assert_eq!(events[1]["params"]["payload"]["status"], "complete");
}

#[tokio::test]
async fn session_steer_rejects_unknown_session() {
    let mut fixture = WsFixture::connect(&[]).await;
    let session = SessionId("missing-session".to_owned());
    let response = fixture
        .call(
            1,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    assert_eq!(response["error"]["code"], -32004);
    assert_eq!(response["error"]["message"], "Session not found");
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);
}

#[tokio::test]
async fn session_steer_returns_rejected_when_session_is_idle() {
    let mut fixture = WsFixture::connect(&[]).await;
    let session = SessionId("idle-stored-session".to_owned());
    fixture.agent.ensure_session(&session, "fixture").unwrap();
    let response = fixture
        .call(
            1,
            "session.steer",
            json!({"session_id": session.as_str(), "text": "course correction"}),
        )
        .await;
    assert_eq!(
        response["result"],
        json!({"status": "rejected", "text": "course correction"})
    );
    assert_eq!(fixture.agent.drain_steers_for(&session), [] as [String; 0]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn session_interrupt_cancels_active_turn() {
    let mut fixture = WsFixture::connect(&["should not complete"]).await;
    let session = SessionId("interrupt-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let response = fixture
        .call(
            2,
            "session.interrupt",
            json!({"session_id": session.as_str()}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "interrupted"}));

    release_tx.send(()).unwrap();
    let complete = next_message_complete(&mut fixture).await;
    assert_eq!(complete["params"]["payload"]["status"], "interrupted");
    assert_eq!(complete["params"]["payload"]["text"], json!(""));
    assert!(!complete.to_string().contains("should not complete"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_submit_rejects_concurrent_turn_as_busy() {
    let mut fixture = WsFixture::connect(&["first completion"]).await;
    let session = SessionId("busy-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    let second = fixture
        .call(
            2,
            "prompt.submit",
            json!({"session_id": session.as_str(), "text": "second input"}),
        )
        .await;
    assert_eq!(second["error"]["code"], -32029);
    assert!(
        second["error"]["message"]
            .as_str()
            .unwrap()
            .contains("running turn"),
        "busy error must explain the running turn: {second}"
    );

    release_tx.send(()).unwrap();
    let events = fixture.read_events(2).await;
    assert_eq!(events[0]["params"]["type"], "message.delta");
    assert_eq!(events[0]["params"]["payload"]["text"], "first completion");
    assert_eq!(events[1]["params"]["type"], "message.complete");
    assert_eq!(events[1]["params"]["payload"]["status"], "complete");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_submit_does_not_shortcut_control_commands_for_active_turn() {
    let mut fixture = WsFixture::connect(&["original completion"]).await;
    let session = SessionId("prompt-control-session".to_owned());
    let (release_tx, mut started_rx) = install_blocking_observer(&fixture);
    start_blocked_prompt(&mut fixture, &mut started_rx, 1, session.as_str()).await;

    for (id, command) in [(2, "/stop"), (3, "/approve once")] {
        let response = fixture
            .call(
                id,
                "prompt.submit",
                json!({ "session_id": session.as_str(), "text": command }),
            )
            .await;
        assert_eq!(response["error"]["code"], -32029, "{command}: {response}");
        assert!(
            response["error"]["message"]
                .as_str()
                .unwrap()
                .contains("running turn"),
            "prompt.submit {command} must not bypass turn admission: {response}"
        );
    }

    release_tx.send(()).unwrap();
    let events = fixture.read_events(2).await;
    assert_eq!(events[0]["params"]["type"], "message.delta");
    assert_eq!(
        events[0]["params"]["payload"]["text"],
        "original completion"
    );
    assert_eq!(events[1]["params"]["type"], "message.complete");
    assert_eq!(events[1]["params"]["payload"]["status"], "complete");
}

#[tokio::test]
async fn prompt_submit_error_event_redacts_secrets() {
    // No scripted reply remains, so the turn fails with a Provider error whose
    // text contains the registered gateway secret below.
    const PROVIDER_FAILURE_SECRET: &str = "mock provider has no queued response remaining";
    let mut fixture =
        WsFixture::connect_with_webhook_secret(&[], Some(PROVIDER_FAILURE_SECRET)).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "redaction-session", "text": "trigger provider error"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));
    let start = fixture.next_frame().await;
    assert_eq!(start["params"]["type"], "message.start");
    let complete = next_message_complete(&mut fixture).await;
    assert_eq!(complete["params"]["payload"]["status"], "error");
    assert!(
        !complete.to_string().contains(PROVIDER_FAILURE_SECRET),
        "message.complete leaked a registered secret: {complete}"
    );
    assert!(
        complete["params"]["payload"]["error"]
            .as_str()
            .unwrap()
            .contains("[REDACTED]"),
        "message.complete error must be redacted: {complete}"
    );
    for frame in [response, start, complete] {
        assert!(
            !frame.to_string().contains(PROVIDER_FAILURE_SECRET),
            "frames must never contain a registered secret: {frame}"
        );
    }
}

#[tokio::test]
async fn prompt_submit_redacts_secrets_in_delta_and_complete_events() {
    const ECHOED_SECRET: &str = "zq7pLm2Vn8Xc4Bt6";
    let reply = format!("reply echoes {ECHOED_SECRET} here");
    let mut fixture =
        WsFixture::connect_with_webhook_secret(&[reply.as_str()], Some(ECHOED_SECRET)).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "redaction-events", "text": "echo the registered secret"}),
        )
        .await;
    assert_eq!(response["result"], json!({ "status": "streaming" }));
    let events = fixture.read_events(3).await;
    assert_eq!(events[0]["params"]["type"], "message.start");
    assert_eq!(events[1]["params"]["type"], "message.delta");
    assert_eq!(
        events[1]["params"]["payload"]["text"],
        "reply echoes [REDACTED] here"
    );
    assert_eq!(events[2]["params"]["type"], "message.complete");
    assert_eq!(
        events[2]["params"]["payload"]["text"],
        "reply echoes [REDACTED] here"
    );
    for event in &events {
        assert!(
            !event.to_string().contains(ECHOED_SECRET),
            "event frames must never contain a registered secret: {event}"
        );
    }
}

#[tokio::test]
async fn prompt_submit_redacts_registered_and_pattern_secrets_split_across_deltas() {
    const REGISTERED_SECRET: &str = "registered-split-secret-98765";
    let prefix = "streaming prefix stays intact. ".repeat(8);
    let suffix = " streaming suffix stays intact.".repeat(4);
    let chunks = [
        format!("{prefix}registered-split-"),
        "secret-98765 and sk-test-split-secret-part".to_owned(),
        "-tail-99999".to_owned(),
        format!(" suffix{suffix}"),
    ];
    assert!(chunks.len() >= 4);
    assert!(chunks.concat().len() > 200);
    assert_eq!(
        chunks.concat(),
        format!(
            "{prefix}{REGISTERED_SECRET} and sk-test-split-secret-part-tail-99999 suffix{suffix}"
        )
    );
    let chunk_refs = chunks.iter().map(String::as_str).collect::<Vec<_>>();

    let mut fixture =
        WsFixture::connect_with_streaming_chunks(&chunk_refs, REGISTERED_SECRET).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "split-redaction-events", "text": "stream split secrets"}),
        )
        .await;
    assert_eq!(response["result"], json!({ "status": "streaming" }));

    let mut events = Vec::new();
    loop {
        let event = fixture.next_frame().await;
        assert_eq!(event["method"], "event", "expected an event frame");
        let is_complete = event["params"]["type"] == "message.complete";
        events.push(event);
        if is_complete {
            break;
        }
    }
    assert_eq!(events.first().unwrap()["params"]["type"], "message.start");
    assert_eq!(events.last().unwrap()["params"]["type"], "message.complete");

    let deltas = events
        .iter()
        .filter(|event| event["params"]["type"] == "message.delta")
        .collect::<Vec<_>>();
    let delta_count = deltas.len();
    assert!(delta_count >= 2);
    let streamed = deltas
        .iter()
        .filter_map(|event| event["params"]["payload"]["text"].as_str())
        .collect::<String>();
    let complete = events.last().unwrap();
    let complete_text = complete["params"]["payload"]["text"].as_str().unwrap();
    let expected = format!("{prefix}[REDACTED] and [REDACTED] suffix{suffix}");
    assert_eq!(streamed, complete_text);
    assert_eq!(streamed, expected);
    assert_eq!(complete["params"]["payload"]["status"], "complete");
    assert!(streamed.starts_with(&prefix));
    assert!(streamed.ends_with(&suffix));
    assert_eq!(streamed.matches("[REDACTED]").count(), 2);
    assert_eq!(complete_text.matches("[REDACTED]").count(), 2);

    for fragment in [
        REGISTERED_SECRET,
        "registered-split-",
        "secret-98765",
        "sk-test-split-secret-part",
        "-tail-99999",
    ] {
        for event in &events {
            assert!(
                !event.to_string().contains(fragment),
                "event frame contained secret material"
            );
        }
        assert!(
            !streamed.contains(fragment),
            "concatenated delta stream contained secret material"
        );
    }
}

#[tokio::test]
async fn prompt_submit_turn_emits_upstream_message_events_in_order() {
    let mut fixture = WsFixture::connect(&["ordered reply"]).await;
    let response = fixture
        .call(
            1,
            "prompt.submit",
            json!({"session_id": "ordered-events", "text": "ordered input"}),
        )
        .await;
    assert_eq!(response["result"], json!({"status": "streaming"}));
    let events = fixture.read_events(3).await;
    assert_eq!(events, upstream_events("ordered-events", "ordered reply"));
    let names: Vec<&str> = events
        .iter()
        .map(|event| event["params"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["message.start", "message.delta", "message.complete"]
    );
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    session_id: String,
    reply: String,
    requests: Vec<Value>,
    results: Vec<Value>,
    events: Vec<Value>,
}

async fn evaluate_golden(contract: &GoldenFixture) -> Value {
    let mut fixture = WsFixture::connect(&[&contract.reply]).await;
    for request in &contract.requests {
        fixture
            .client
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
    }
    let mut results = Vec::with_capacity(contract.results.len());
    let mut events = Vec::with_capacity(contract.events.len());
    while results.len() < contract.results.len() || events.len() < contract.events.len() {
        let frame = fixture.next_frame().await;
        if frame["method"] == "event" {
            events.push(frame);
        } else {
            results.push(frame);
        }
    }
    json!({"results": results, "events": events})
}

#[tokio::test]
async fn gateway_prompt_submit_contract_matches_golden_twice() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_prompt_submit_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let contract: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(contract.upstream_sha, UPSTREAM_SHA);
    assert_eq!(contract.upstream_paths, UPSTREAM_PATHS);
    assert_eq!(contract.family, "gateway_prompt_submit_contract");
    assert_ne!(contract.description.trim(), "");
    assert_eq!(contract.session_id, "golden-session");
    assert_eq!(contract.requests.len(), 1);
    assert_eq!(contract.results.len(), 1);
    assert_eq!(contract.events.len(), 3);

    let first = serde_json::to_vec(&evaluate_golden(&contract).await).unwrap();
    let second = serde_json::to_vec(&evaluate_golden(&contract).await).unwrap();
    let expected = serde_json::to_vec(&json!({
        "results": contract.results,
        "events": contract.events
    }))
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(first, expected);
}
