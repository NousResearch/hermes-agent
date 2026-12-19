//! Real HTTP discovery and WebSocket round trips against a loopback CDP peer.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::StreamExt;
use hermes_browser::{BrowserUrlPolicy, CdpClient, CdpConfig};
use hermes_core::HermesError;
use serde_json::{Value, json};
use tokio::sync::{Mutex, RwLock};
use tokio::task::JoinHandle;

const DOM: &str =
    "<html><head><title>Loopback</title></head><body>password=hunter2secret</body></html>";
const PNG_BASE64: &str = "iVBORw0KGgo=";

#[derive(Debug, Clone)]
struct RecordedCommand {
    method: String,
    params: Value,
    session_id: Option<String>,
}

type Commands = Arc<Mutex<Vec<RecordedCommand>>>;
type SharedSocketUrl = Arc<RwLock<String>>;
type PausedQueue = Arc<Mutex<Vec<(Option<String>, String, String)>>>;
type AttachedQueue = Arc<Mutex<Vec<Option<String>>>>;
type RawEventQueue = Arc<Mutex<Vec<Value>>>;

#[derive(Clone)]
struct MockCdpState {
    socket_url: SharedSocketUrl,
    commands: Commands,
    next_id: Arc<AtomicU64>,
    paused_fetches: PausedQueue,
    attached_targets: AttachedQueue,
    raw_navigate_events: RawEventQueue,
}

struct MockCdpServer {
    endpoint: String,
    socket_url: SharedSocketUrl,
    commands: Commands,
    paused_fetches: PausedQueue,
    attached_targets: AttachedQueue,
    raw_navigate_events: RawEventQueue,
    task: JoinHandle<()>,
}

impl MockCdpServer {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let socket_url: SharedSocketUrl = Arc::new(RwLock::new(format!(
            "ws://{address}/devtools/browser/hermes"
        )));
        let commands = Commands::default();
        let paused_fetches = PausedQueue::default();
        let attached_targets = AttachedQueue::default();
        let raw_navigate_events = RawEventQueue::default();
        let state = MockCdpState {
            socket_url: Arc::clone(&socket_url),
            commands: Arc::clone(&commands),
            next_id: Arc::new(AtomicU64::new(1)),
            paused_fetches: Arc::clone(&paused_fetches),
            attached_targets: Arc::clone(&attached_targets),
            raw_navigate_events: Arc::clone(&raw_navigate_events),
        };
        let app = Router::new()
            .route("/json/version", get(version))
            .route("/json/list", get(targets))
            .route("/devtools/browser/hermes", get(upgrade))
            .with_state(state);
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            endpoint,
            socket_url,
            commands,
            paused_fetches,
            attached_targets,
            raw_navigate_events,
            task,
        }
    }

    fn config(&self) -> CdpConfig {
        let mut config = CdpConfig::new(self.endpoint.clone());
        config.timeout = Duration::from_secs(5);
        config
    }

    async fn commands(&self) -> Vec<RecordedCommand> {
        self.commands.lock().await.clone()
    }

    /// Point the advertised `webSocketDebuggerUrl` at an arbitrary origin,
    /// emulating a compromised or malicious discovery endpoint.
    async fn set_socket_url(&self, url: &str) {
        *self.socket_url.write().await = url.to_owned();
    }

    async fn socket_url(&self) -> String {
        self.socket_url.read().await.clone()
    }
}

impl Drop for MockCdpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn version(State(state): State<MockCdpState>) -> Json<Value> {
    let socket_url = state.socket_url.read().await.clone();
    Json(json!({
        "Browser": "HermesMock/1.0",
        "Protocol-Version": "1.3",
        "webSocketDebuggerUrl": socket_url,
    }))
}

async fn targets(State(state): State<MockCdpState>) -> Json<Value> {
    let socket_url = state.socket_url.read().await.clone();
    Json(json!([{
        "id": "hermes",
        "type": "page",
        "title": "Loopback test page",
        "url": "about:blank",
        "webSocketDebuggerUrl": socket_url,
    }]))
}

async fn upgrade(
    State(state): State<MockCdpState>,
    websocket: WebSocketUpgrade,
) -> impl IntoResponse {
    websocket.on_upgrade(move |socket| serve_socket(socket, state))
}

async fn send_json_frame(socket: &mut WebSocket, value: &Value) -> bool {
    socket
        .send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

async fn serve_socket(mut socket: WebSocket, state: MockCdpState) {
    while let Some(Ok(message)) = socket.next().await {
        let Message::Text(text) = message else {
            continue;
        };
        let Ok(request) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(id) = request.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let method = request
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
        let session_id = request
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::to_owned);
        state.commands.lock().await.push(RecordedCommand {
            method: method.clone(),
            params: params.clone(),
            session_id: session_id.clone(),
        });

        let event = json!({
            "method": "Runtime.consoleAPICalled",
            "params": {"type": "debug", "args": []},
        });
        if socket
            .send(Message::Text(event.to_string().into()))
            .await
            .is_err()
        {
            break;
        }

        if method == "Page.navigate" {
            let queued_attaches = std::mem::take(&mut *state.attached_targets.lock().await);
            for child_sid in queued_attaches {
                let mut params = json!({"waitingForDebugger": true});
                if let Some(child_sid) = child_sid {
                    params["sessionId"] = Value::String(child_sid);
                }
                let mut attached = json!({
                    "method": "Target.attachedToTarget",
                    "params": params,
                });
                if let Some(sid) = session_id.as_deref() {
                    attached["sessionId"] = Value::String(sid.to_owned());
                }
                if socket
                    .send(Message::Text(attached.to_string().into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
            let queued = std::mem::take(&mut *state.paused_fetches.lock().await);
            for (override_sid, request_id, url) in queued {
                let mut paused = json!({
                    "method": "Fetch.requestPaused",
                    "params": {
                        "requestId": request_id,
                        "request": {"url": url, "method": "GET"},
                    },
                });
                if let Some(sid) = override_sid.as_deref().or(session_id.as_deref()) {
                    paused["sessionId"] = Value::String(sid.to_owned());
                }
                if !send_json_frame(&mut socket, &paused).await {
                    return;
                }
            }
            let raw_events = std::mem::take(&mut *state.raw_navigate_events.lock().await);
            for raw_event in raw_events {
                if !send_json_frame(&mut socket, &raw_event).await {
                    return;
                }
            }
        }

        let response = if method == "Hermes.invalid" {
            json!({"id": id, "error": {"code": -32601, "message": "Unknown method"}})
        } else if method == "Hermes.hang" {
            // Emulate an unresponsive peer: the command is recorded but never
            // answered, so the client's deadline is what fires next.
            continue;
        } else {
            let result = match method.as_str() {
                "Target.createBrowserContext" => {
                    let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                    json!({"browserContextId": format!("ctx-{seq}")})
                }
                "Target.getTargets" => json!({"targetInfos": []}),
                "Target.createTarget" => {
                    let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                    json!({"targetId": format!("target-{seq}")})
                }
                "Target.attachToTarget" => {
                    let seq = state.next_id.fetch_add(1, Ordering::SeqCst);
                    json!({"sessionId": format!("sid-{seq}")})
                }
                "Page.navigate" => json!({
                    "frameId": "main",
                    "loaderId": "loader-1",
                    "title": "Navigated loopback page",
                }),
                "Runtime.evaluate" => {
                    let expression = params
                        .get("expression")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    let value = if expression.contains("document.documentElement.outerHTML") {
                        json!(DOM)
                    } else if expression.contains("document.querySelector") {
                        json!({"x": 12.5, "y": 24.0})
                    } else {
                        json!(42)
                    };
                    json!({"result": {"type": "object", "value": value}})
                }
                "Page.captureScreenshot" => json!({"data": PNG_BASE64}),
                _ => json!({}),
            };
            json!({"id": id, "result": result})
        };
        if socket
            .send(Message::Text(response.to_string().into()))
            .await
            .is_err()
        {
            break;
        }
    }
}

#[tokio::test]
async fn discovery_and_websocket_navigation_roundtrip() {
    let server = MockCdpServer::start().await;
    let client = CdpClient::connect(server.config()).await.unwrap();

    let version = client.discover_version().await.unwrap();
    assert_eq!(version.browser, "HermesMock/1.0");
    assert_eq!(version.protocol_version, "1.3");
    assert_eq!(
        version.web_socket_debugger_url.as_deref(),
        Some(server.socket_url().await.as_str())
    );
    let targets = client.list_targets().await.unwrap();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets[0].id, "hermes");
    assert_eq!(targets[0].kind, "page");

    let response = client.navigate("http://example.test/start").await.unwrap();
    assert_eq!(response["frameId"], "main");
    assert_eq!(response["title"], "Navigated loopback page");
    let commands = server.commands().await;
    assert_eq!(
        commands
            .iter()
            .map(|c| c.method.as_str())
            .collect::<Vec<_>>(),
        vec![
            "Target.createBrowserContext",
            "Fetch.enable",
            "Target.createTarget",
            "Target.attachToTarget",
            "Fetch.enable",
            "Target.setAutoAttach",
            "Page.navigate",
        ]
    );
    assert_eq!(commands[1].session_id, None);
    assert_eq!(
        commands[1].params,
        json!({"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
    );
    assert_eq!(commands[3].params["flatten"], true);
    assert!(commands[4].session_id.is_some());
    assert_eq!(commands[5].session_id, commands[4].session_id);
    assert_eq!(
        commands[5].params,
        json!({
            "autoAttach": true,
            "waitForDebuggerOnStart": true,
            "flatten": true,
        })
    );
    assert_eq!(commands[6].session_id, commands[4].session_id);
    assert_eq!(commands[6].params["url"], "http://example.test/start");
    client.close().await.unwrap();
    let after_close = server.commands().await;
    assert!(after_close.iter().any(|c| c.method == "Target.closeTarget"));
    assert!(
        after_close
            .iter()
            .any(|c| c.method == "Target.disposeBrowserContext")
    );
}

#[tokio::test]
async fn evaluation_snapshot_and_screenshot_roundtrip() {
    let server = MockCdpServer::start().await;
    let client = CdpClient::connect(server.config()).await.unwrap();

    let evaluation = client.evaluate_js("40 + 2").await.unwrap();
    assert_eq!(evaluation["result"]["value"], 42);
    let dom = client.dom_snapshot(1_024).await.unwrap();
    assert_eq!(dom, DOM);
    let truncated = client.dom_snapshot(24).await.unwrap();
    assert_eq!(truncated.chars().count(), 24);
    assert!(truncated.contains("truncated"));
    let screenshot = client.screenshot_png_base64(true).await.unwrap();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(screenshot)
        .unwrap();
    assert_eq!(decoded, b"\x89PNG\r\n\x1a\n");

    let commands = server.commands().await;
    let non_setup: Vec<_> = commands
        .iter()
        .filter(|c| !c.method.starts_with("Target.") && c.method != "Fetch.enable")
        .collect();
    assert_eq!(non_setup.len(), 4);
    assert_eq!(non_setup[3].method, "Page.captureScreenshot");
    assert_eq!(non_setup[3].params["captureBeyondViewport"], true);
    client.close().await.unwrap();
}

#[tokio::test]
async fn click_type_and_dialog_commands_roundtrip() {
    let server = MockCdpServer::start().await;
    let client = CdpClient::connect(server.config()).await.unwrap();

    client.click(2.5, 3.5).await.unwrap();
    client.click_selector("#submit").await.unwrap();
    client.type_text("héllo").await.unwrap();
    client
        .handle_dialog(true, Some("typed answer"))
        .await
        .unwrap();

    let commands = server.commands().await;
    let non_setup: Vec<_> = commands
        .iter()
        .filter(|c| !c.method.starts_with("Target.") && c.method != "Fetch.enable")
        .collect();
    assert_eq!(non_setup.len(), 7);
    let click = commands
        .iter()
        .find(|command| {
            command.method == "Input.dispatchMouseEvent" && command.params["type"] == "mousePressed"
        })
        .unwrap();
    assert_eq!(click.params["x"], 2.5);
    assert_eq!(click.params["y"], 3.5);
    assert_eq!(click.params["button"], "left");
    assert!(
        commands
            .iter()
            .any(|command| command.params["text"] == "héllo")
    );
    let dialog = commands.last().unwrap();
    assert_eq!(dialog.method, "Page.handleJavaScriptDialog");
    assert_eq!(dialog.params["accept"], true);
    assert_eq!(dialog.params["promptText"], "typed answer");
    client.close().await.unwrap();
}

#[tokio::test]
async fn protocol_errors_and_close_are_clean_and_idempotent() {
    let server = MockCdpServer::start().await;
    let client = CdpClient::connect(server.config()).await.unwrap();

    let error = client
        .command("Hermes.invalid", json!({}))
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Protocol(_)));
    assert!(!hermes_browser::CdpTransport::is_closed(&client));
    client.close().await.unwrap();
    client.close().await.unwrap();
    let error = client
        .command("Page.stopLoading", json!({}))
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Cancelled(_)));
}

#[tokio::test]
async fn websocket_peer_close_marks_client_closed_and_drops_socket() {
    async fn peer_close_upgrade(websocket: WebSocketUpgrade) -> impl IntoResponse {
        websocket.on_upgrade(|mut socket| async move {
            if socket.next().await.is_some() {
                let _ = socket.send(Message::Close(None)).await;
            }
        })
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new().route("/ws", get(peer_close_upgrade));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    let config = CdpConfig::new(format!("http://{address}"));
    let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
        .await
        .unwrap();

    let error = client
        .command("Runtime.evaluate", json!({"expression": "1"}))
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Cancelled(_)), "{error}");
    assert!(hermes_browser::CdpTransport::is_closed(&client));
    let error = client
        .command("Page.stopLoading", json!({}))
        .await
        .unwrap_err();
    assert!(matches!(&error, HermesError::Cancelled(_)), "{error}");
    client.close().await.unwrap();
    server.abort();
}

#[tokio::test]
async fn outbound_payload_limit_is_enforced_before_sending() {
    let server = MockCdpServer::start().await;
    let mut config = server.config();
    config.max_payload_bytes = 256;
    let client = CdpClient::connect_websocket(config, &server.socket_url().await)
        .await
        .unwrap();

    let error = client
        .command("Runtime.evaluate", json!({"expression": "x".repeat(1_024)}))
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)));
    assert_eq!(server.commands().await.len(), 0);

    client.command("Page.stopLoading", json!({})).await.unwrap();
    assert_eq!(server.commands().await.len(), 1);
    client.close().await.unwrap();
}

#[tokio::test]
async fn websocket_security_checks_happen_before_connecting() {
    for url in [
        "wss://127.0.0.1:9222/devtools/page/1",
        "ws://user:password@127.0.0.1:9222/devtools/page/1",
    ] {
        let error = CdpClient::connect_websocket(CdpConfig::default(), url)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{url}: {error}");
    }
}

#[tokio::test]
async fn discovered_websocket_url_pivots_across_origin_are_refused() {
    let server = MockCdpServer::start().await;
    let legitimate = server.socket_url().await;

    // `/json/list` and `/json/version` pivot onto a different port.
    server
        .set_socket_url("ws://127.0.0.1:1/devtools/page/evil")
        .await;
    let error = CdpClient::connect(server.config()).await.unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    // The advertised URL pivots onto a different host entirely.
    server
        .set_socket_url("ws://127.0.0.2:9222/devtools/page/evil")
        .await;
    let error = CdpClient::connect(server.config()).await.unwrap_err();
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    assert_eq!(server.commands().await.len(), 0);

    // Restoring the endpoint-matching URL connects as before.
    server.set_socket_url(&legitimate).await;
    let client = CdpClient::connect(server.config()).await.unwrap();
    client.close().await.unwrap();
}

#[tokio::test]
async fn remote_config_refuses_loopback_and_cross_origin_websockets() {
    // No network access is required: the origin pin fires before any
    // resolution or connection attempt.
    let remote = CdpConfig::new("http://browser.example.test:9222");
    for socket_url in [
        // Pivot the discovered webSocketDebuggerUrl onto loopback.
        "ws://127.0.0.1:9222/devtools/page/1",
        "ws://localhost:9222/devtools/page/1",
        // Pivot onto the same host but a different port.
        "ws://browser.example.test:9223/devtools/page/1",
        // Pivot onto a different host entirely.
        "ws://other.example.test:9222/devtools/page/1",
    ] {
        let error = CdpClient::connect_websocket(remote.clone(), socket_url)
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Security(_)),
            "{socket_url}: {error}"
        );
    }
}

#[tokio::test]
async fn command_timeouts_close_socket_for_clean_subsequent_failures() {
    let server = MockCdpServer::start().await;
    let mut config = server.config();
    config.timeout = Duration::from_millis(250);
    let client = CdpClient::connect(config).await.unwrap();

    let error = client.command("Hermes.hang", json!({})).await.unwrap_err();
    assert!(matches!(error, HermesError::Timeout(_)), "{error}");

    // The desynchronized socket is dropped: the next command fails cleanly as
    // closed instead of correlating against the stale response id.
    let error = client
        .command("Page.stopLoading", json!({}))
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
    // Only the hung command (after the 7 isolated target setup commands) reached the server.
    let commands = server.commands().await;
    let non_setup: Vec<_> = commands
        .iter()
        .filter(|c| !c.method.starts_with("Target.") && c.method != "Fetch.enable")
        .collect();
    assert_eq!(non_setup.len(), 1);
}

#[tokio::test]
async fn fetch_request_paused_fails_closed_on_denied_urls_and_continues_allowed() {
    let server = MockCdpServer::start().await;
    let policy = BrowserUrlPolicy::new()
        .with_domain_denylist(["evil.example"])
        .unwrap();
    let client = CdpClient::connect(server.config())
        .await
        .unwrap()
        .with_url_policy(policy);
    *server.paused_fetches.lock().await = vec![
        (
            None,
            "req-meta".to_owned(),
            "http://169.254.169.254/latest/meta-data/".to_owned(),
        ),
        (
            None,
            "req-loopback".to_owned(),
            "http://127.0.0.1:8080/internal".to_owned(),
        ),
        (
            None,
            "req-denied".to_owned(),
            "https://evil.example/redirect".to_owned(),
        ),
        (
            None,
            "req-allowed".to_owned(),
            "https://8.8.8.8/ok".to_owned(),
        ),
    ];

    let response = client.navigate("https://8.8.8.8/start").await.unwrap();
    assert_eq!(response["frameId"], "main");
    // Flush one more round trip so the mock has received every Fetch reply before inspecting.
    client
        .command("Runtime.evaluate", json!({"expression": "1"}))
        .await
        .unwrap();

    let commands = server.commands().await;
    let nav_sid = commands
        .iter()
        .find(|c| c.method == "Page.navigate")
        .and_then(|c| c.session_id.clone());
    for blocked in ["req-meta", "req-loopback", "req-denied"] {
        let reply = commands
            .iter()
            .find(|c| {
                c.method == "Fetch.failRequest" && c.params["requestId"].as_str() == Some(blocked)
            })
            .unwrap_or_else(|| panic!("missing Fetch.failRequest for {blocked}: {commands:?}"));
        assert_eq!(reply.params["errorReason"], "BlockedByClient");
        assert_eq!(reply.session_id, nav_sid);
    }
    let allowed = commands
        .iter()
        .find(|c| {
            c.method == "Fetch.continueRequest"
                && c.params["requestId"].as_str() == Some("req-allowed")
        })
        .unwrap_or_else(|| panic!("missing Fetch.continueRequest: {commands:?}"));
    assert_eq!(allowed.session_id, nav_sid);
    client.close().await.unwrap();
}

#[tokio::test]
async fn target_attached_enables_fetch_resumes_and_blocks_denied_child_requests() {
    let server = MockCdpServer::start().await;
    let policy = BrowserUrlPolicy::new()
        .with_domain_denylist(["evil.example"])
        .unwrap();
    let client = CdpClient::connect(server.config())
        .await
        .unwrap()
        .with_url_policy(policy);

    // Include one malformed `Target.attachedToTarget` lacking `sessionId` to verify
    // it is ignored cleanly without hanging, followed by a real child session.
    *server.attached_targets.lock().await = vec![None, Some("child-sid-1".to_owned())];
    *server.paused_fetches.lock().await = vec![
        (
            Some("child-sid-1".to_owned()),
            "child-req-meta".to_owned(),
            "http://169.254.169.254/latest/meta-data/".to_owned(),
        ),
        (
            Some("child-sid-1".to_owned()),
            "child-req-ok".to_owned(),
            "https://8.8.8.8/child-ok".to_owned(),
        ),
    ];

    let response = client.navigate("https://8.8.8.8/start").await.unwrap();
    assert_eq!(response["frameId"], "main");
    // Flush one round trip so the mock records every mid-command message before assertions.
    client
        .command("Runtime.evaluate", json!({"expression": "1"}))
        .await
        .unwrap();

    let commands = server.commands().await;
    let child_fetch_enable_pos = commands
        .iter()
        .position(|c| c.method == "Fetch.enable" && c.session_id.as_deref() == Some("child-sid-1"))
        .unwrap_or_else(|| panic!("missing Fetch.enable for child-sid-1: {commands:?}"));
    assert_eq!(
        commands[child_fetch_enable_pos].params,
        json!({"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
    );
    let child_auto_attach_pos = commands
        .iter()
        .position(|c| {
            c.method == "Target.setAutoAttach" && c.session_id.as_deref() == Some("child-sid-1")
        })
        .unwrap_or_else(|| panic!("missing Target.setAutoAttach for child-sid-1: {commands:?}"));
    assert_eq!(
        commands[child_auto_attach_pos].params,
        json!({"autoAttach": true, "waitForDebuggerOnStart": true, "flatten": true})
    );
    let child_resume_pos = commands
        .iter()
        .position(|c| {
            c.method == "Runtime.runIfWaitingForDebugger"
                && c.session_id.as_deref() == Some("child-sid-1")
        })
        .unwrap_or_else(|| {
            panic!("missing Runtime.runIfWaitingForDebugger for child-sid-1: {commands:?}")
        });
    assert!(
        child_auto_attach_pos > child_fetch_enable_pos && child_resume_pos > child_auto_attach_pos,
        "Fetch.enable -> Target.setAutoAttach -> Runtime.runIfWaitingForDebugger order required on child session"
    );

    let denied = commands
        .iter()
        .find(|c| {
            c.method == "Fetch.failRequest"
                && c.params["requestId"].as_str() == Some("child-req-meta")
        })
        .unwrap_or_else(|| panic!("missing Fetch.failRequest for child-req-meta: {commands:?}"));
    assert_eq!(denied.session_id.as_deref(), Some("child-sid-1"));
    assert_eq!(denied.params["errorReason"], "BlockedByClient");

    let allowed = commands
        .iter()
        .find(|c| {
            c.method == "Fetch.continueRequest"
                && c.params["requestId"].as_str() == Some("child-req-ok")
        })
        .unwrap_or_else(|| panic!("missing Fetch.continueRequest for child-req-ok: {commands:?}"));
    assert_eq!(allowed.session_id.as_deref(), Some("child-sid-1"));
    client.close().await.unwrap();
}

#[tokio::test]
async fn browser_level_fetch_intercepts_sessionless_and_redirect_requests() {
    let server = MockCdpServer::start().await;
    let policy = BrowserUrlPolicy::new()
        .with_domain_denylist(["evil.example"])
        .unwrap();
    let client = CdpClient::connect(server.config())
        .await
        .unwrap()
        .with_url_policy(policy);

    // Browser-level `Fetch.enable` (omitting `sessionId`) is issued once on connect.
    let initial = server.commands().await;
    let browser_fetch_enables: Vec<_> = initial
        .iter()
        .filter(|c| c.method == "Fetch.enable" && c.session_id.is_none())
        .collect();
    assert_eq!(browser_fetch_enables.len(), 1);
    assert_eq!(
        browser_fetch_enables[0].params,
        json!({"patterns": [{"urlPattern": "*", "requestStage": "Request"}]})
    );

    // Queue sessionless (browser-level, e.g. ServiceWorker/SharedWorker) paused
    // requests, including both Request-stage and 3xx Location redirect cases.
    *server.raw_navigate_events.lock().await = vec![
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-meta",
                "request": {"url": "http://169.254.169.254/latest/meta-data", "method": "GET"},
            },
        }),
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-redir-stage",
                "redirectedRequestId": "sw-req-orig",
                "request": {"url": "http://127.0.0.1:8080/internal", "method": "GET"},
            },
        }),
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-redir-header",
                "request": {"url": "https://8.8.8.8/hop", "method": "GET"},
                "responseStatusCode": 302,
                "responseHeaders": [
                    {"name": "Location", "value": "http://169.254.169.254/latest/meta-data"},
                ],
            },
        }),
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-redir-rel-denied",
                "request": {"url": "https://8.8.8.8/hop", "method": "GET"},
                "responseStatusCode": 302,
                "responseHeaders": [
                    {"name": "location", "value": "//169.254.169.254/latest/meta-data"},
                ],
            },
        }),
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-ok",
                "request": {"url": "https://8.8.8.8/sw.js", "method": "GET"},
            },
        }),
        json!({
            "method": "Fetch.requestPaused",
            "params": {
                "requestId": "sw-req-redir-rel-ok",
                "request": {"url": "https://8.8.8.8/hop", "method": "GET"},
                "responseStatusCode": 302,
                "responseHeaders": [
                    {"name": "Location", "value": "/next"},
                ],
            },
        }),
    ];

    client.navigate("https://8.8.8.8/start").await.unwrap();
    client
        .command("Runtime.evaluate", json!({"expression": "1"}))
        .await
        .unwrap();

    let commands = server.commands().await;
    for blocked in [
        "sw-req-meta",
        "sw-req-redir-stage",
        "sw-req-redir-header",
        "sw-req-redir-rel-denied",
    ] {
        let reply = commands
            .iter()
            .find(|c| {
                c.method == "Fetch.failRequest" && c.params["requestId"].as_str() == Some(blocked)
            })
            .unwrap_or_else(|| panic!("missing Fetch.failRequest for {blocked}: {commands:?}"));
        assert_eq!(reply.session_id, None);
        assert_eq!(reply.params["errorReason"], "BlockedByClient");
    }
    for ok in ["sw-req-ok", "sw-req-redir-rel-ok"] {
        let reply = commands
            .iter()
            .find(|c| {
                c.method == "Fetch.continueRequest" && c.params["requestId"].as_str() == Some(ok)
            })
            .unwrap_or_else(|| panic!("missing Fetch.continueRequest for {ok}: {commands:?}"));
        assert_eq!(reply.session_id, None);
    }
    client.close().await.unwrap();
}

#[tokio::test]
async fn cdp_client_close_times_out_when_peer_stalls_close_handshake() {
    async fn stall_upgrade(websocket: WebSocketUpgrade) -> impl IntoResponse {
        websocket.on_upgrade(|socket| async move {
            // Keep socket alive without reading so no WebSocket Close frame is echoed.
            let _held = socket;
            std::future::pending::<()>().await;
        })
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new().route("/ws", get(stall_upgrade));
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let config = CdpConfig::new(format!("http://{address}"));
    let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
        .await
        .unwrap();
    let started = Instant::now();
    let result = client.close().await;
    let elapsed = started.elapsed();
    // On a stalled peer that never echoes Close, close() must return within the 2s bound.
    assert!(elapsed < Duration::from_secs(4), "close took {elapsed:?}");
    let _ = result;
    // Subsequent close is idempotent and returns immediately.
    client.close().await.unwrap();
    server.abort();
}
