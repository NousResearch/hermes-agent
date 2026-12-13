//! Real HTTP discovery and WebSocket round trips against a loopback CDP peer.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use base64::Engine as _;
use futures_util::StreamExt;
use hermes_browser::{CdpClient, CdpConfig};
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
}

type Commands = Arc<Mutex<Vec<RecordedCommand>>>;
type SharedSocketUrl = Arc<RwLock<String>>;

#[derive(Clone)]
struct MockCdpState {
    socket_url: SharedSocketUrl,
    commands: Commands,
}

struct MockCdpServer {
    endpoint: String,
    socket_url: SharedSocketUrl,
    commands: Commands,
    task: JoinHandle<()>,
}

impl MockCdpServer {
    async fn start() -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let socket_url: SharedSocketUrl =
            Arc::new(RwLock::new(format!("ws://{address}/devtools/page/hermes")));
        let commands = Commands::default();
        let state = MockCdpState {
            socket_url: Arc::clone(&socket_url),
            commands: Arc::clone(&commands),
        };
        let app = Router::new()
            .route("/json/version", get(version))
            .route("/json/list", get(targets))
            .route("/devtools/page/hermes", get(upgrade))
            .with_state(state);
        let task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        Self {
            endpoint,
            socket_url,
            commands,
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
        state.commands.lock().await.push(RecordedCommand {
            method: method.clone(),
            params: params.clone(),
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

        let response = if method == "Hermes.invalid" {
            json!({"id": id, "error": {"code": -32601, "message": "Unknown method"}})
        } else if method == "Hermes.hang" {
            // Emulate an unresponsive peer: the command is recorded but never
            // answered, so the client's deadline is what fires next.
            continue;
        } else {
            let result = match method.as_str() {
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
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0].method, "Page.navigate");
    assert_eq!(commands[0].params["url"], "http://example.test/start");
    client.close().await.unwrap();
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
    assert_eq!(commands.len(), 4);
    assert_eq!(commands[3].method, "Page.captureScreenshot");
    assert_eq!(commands[3].params["captureBeyondViewport"], true);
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
    assert_eq!(commands.len(), 7);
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
    client.close().await.unwrap();
    client.close().await.unwrap();
    let error = client
        .command("Page.stopLoading", json!({}))
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Cancelled(_)));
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
    // Only the hung command ever reached the server.
    assert_eq!(server.commands().await.len(), 1);
}
