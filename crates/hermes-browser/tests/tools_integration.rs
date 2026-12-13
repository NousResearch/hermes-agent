//! Browser/session and computer-use tool tests with deterministic CDP transports.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use hermes_browser::{
    BrowserDesktopBackend, BrowserSessionManager, BrowserTool, BrowserUrlPolicy, CdpConfig,
    CdpTransport, ComputerUseTool, DesktopBackend, MouseButton, SessionConfig,
    VaultPreviewRedactor, Viewport,
};
use hermes_core::{
    ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope, SessionId,
};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
use hermes_tools::{Tool, ToolContext};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;

const PNG_BASE64: &str = "iVBORw0KGgo=";

#[derive(Debug, Clone)]
struct RecordedCommand {
    method: String,
    params: Value,
}

#[derive(Debug)]
struct MockTransport {
    dom: String,
    evaluation: Value,
    commands: Mutex<Vec<RecordedCommand>>,
    closes: AtomicUsize,
}

impl Default for MockTransport {
    fn default() -> Self {
        Self::new("<html><body>Hello</body></html>", json!(42))
    }
}

impl MockTransport {
    fn new(dom: &str, evaluation: Value) -> Self {
        Self {
            dom: dom.to_owned(),
            evaluation,
            commands: Mutex::new(Vec::new()),
            closes: AtomicUsize::new(0),
        }
    }

    async fn commands(&self) -> Vec<RecordedCommand> {
        self.commands.lock().await.clone()
    }

    fn close_count(&self) -> usize {
        self.closes.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl CdpTransport for MockTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        self.commands.lock().await.push(RecordedCommand {
            method: method.to_owned(),
            params: params.clone(),
        });
        let result = match method {
            "Page.navigate" => json!({
                "frameId": "main",
                "loaderId": "loader-1",
                "title": "Mock document",
            }),
            "Runtime.evaluate" => {
                let expression = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let value = if expression.contains("document.documentElement.outerHTML") {
                    self.dom.clone().into()
                } else if expression.contains("document.querySelector") {
                    json!({"x": 30.0, "y": 40.0})
                } else {
                    self.evaluation.clone()
                };
                json!({"result": {"type": "object", "value": value}})
            }
            "Page.captureScreenshot" => json!({"data": PNG_BASE64}),
            _ => json!({}),
        };
        Ok(result)
    }

    async fn close(&self) -> HermesResult<()> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

fn context(root: &Path) -> ToolContext {
    context_with_secrets(root, SecretScope::default())
}

fn context_with_secrets(root: &Path, secrets: SecretScope) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        workspace_root: root.to_path_buf(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Yolo,
            ..ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: SessionId::generate(),
        secrets: Arc::new(secrets),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
    }
}

async fn manager_with_main(
    transport: Arc<MockTransport>,
    session_id: &str,
) -> Arc<BrowserSessionManager> {
    let sessions = Arc::new(BrowserSessionManager::default());
    sessions
        .open_session(session_id, "main", transport)
        .await
        .unwrap();
    sessions
}

async fn execute(tool: &dyn Tool, args: Value, ctx: &ToolContext) -> Value {
    let result = tool.execute(args, ctx).await.unwrap();
    assert!(!result.is_error);
    let output: Value = serde_json::from_str(&result.output).unwrap();
    assert_eq!(output, result.metadata);
    result.metadata
}

#[tokio::test]
async fn browser_navigation_checks_policy_before_every_transport_call() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let result = execute(
        &tool,
        json!({"action": "navigate", "url": "http://127.0.0.1:9222/start"}),
        &ctx,
    )
    .await;
    assert_eq!(result["action"], "navigate");
    assert_eq!(result["url"], "http://127.0.0.1:9222/start");
    assert_eq!(result["title"], "Mock document");
    let info = sessions
        .info(ctx.session_id.as_str(), "main")
        .await
        .unwrap();
    assert_eq!(info.url_history, ["http://127.0.0.1:9222/start"]);
    assert_eq!(info.last_title.as_deref(), Some("Mock document"));

    let file_error = tool
        .execute(
            json!({"action": "navigate", "url": "file:///etc/passwd"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(file_error, HermesError::Security(_)));

    let public_only = BrowserTool::new(sessions, BrowserUrlPolicy::new());
    let loopback_error = public_only
        .execute(
            json!({"action": "navigate", "url": "http://127.0.0.1:9222/private"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(loopback_error, HermesError::Security(_)));
    assert_eq!(transport.commands().await.len(), 1);
}

#[tokio::test]
async fn browser_snapshot_evaluation_and_tabs_redact_nested_secrets() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::new(
        "<html><body>transport-secret-42 password=hunter2secret</body></html>",
        json!({"answer": "transport-secret-42", "nested": ["token=abcdef123456"]}),
    ));
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let mut secrets = SecretScope::in_memory();
    secrets.set("BROWSER_VALUE", "transport-secret-42").unwrap();
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private())
        .with_redactor(VaultPreviewRedactor::with_secrets(Arc::new(secrets)));

    let snapshot = execute(&tool, json!({"action": "snapshot", "max_chars": 512}), &ctx).await;
    assert_eq!(snapshot["action"], "snapshot");
    assert!(!snapshot.to_string().contains("transport-secret-42"));
    assert!(!snapshot.to_string().contains("hunter2secret"));
    assert_eq!(snapshot["truncated"], false);

    let evaluation = execute(
        &tool,
        json!({"action": "evaluate", "expression": "window.secretState"}),
        &ctx,
    )
    .await;
    assert!(!evaluation.to_string().contains("transport-secret-42"));
    assert!(!evaluation.to_string().contains("abcdef123456"));

    sessions
        .set_title(
            ctx.session_id.as_str(),
            "main",
            Some("transport-secret-42".to_owned()),
        )
        .await
        .unwrap();
    let tabs = execute(&tool, json!({"action": "tabs"}), &ctx).await;
    assert_eq!(tabs["count"], 1);
    assert!(!tabs.to_string().contains("transport-secret-42"));
}

#[tokio::test]
async fn browser_input_screenshot_dialog_and_close_actions_execute() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let screenshot = execute(
        &tool,
        json!({"action": "screenshot", "full_page": true}),
        &ctx,
    )
    .await;
    assert_eq!(screenshot["mime_type"], "image/png");
    assert_eq!(screenshot["full_page"], true);
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(screenshot["image_base64"].as_str().unwrap())
        .unwrap();
    assert_eq!(decoded, b"\x89PNG\r\n\x1a\n");

    let click = execute(
        &tool,
        json!({"action": "click", "x": 40.0, "y": 50.0}),
        &ctx,
    )
    .await;
    assert_eq!(click["target"]["x"], 40.0);
    let selector = execute(
        &tool,
        json!({"action": "click", "selector": "#submit"}),
        &ctx,
    )
    .await;
    assert_eq!(selector["target"]["selector"], "#submit");
    let typed = execute(&tool, json!({"action": "type", "text": "héllo"}), &ctx).await;
    assert_eq!(typed["characters"], 5);
    assert!(typed.get("text").is_none());
    let dialog = execute(&tool, json!({"action": "dialog", "accept": false}), &ctx).await;
    assert_eq!(dialog["accepted"], false);
    assert_eq!(dialog["open"], false);
    let closed = execute(&tool, json!({"action": "close"}), &ctx).await;
    assert_eq!(closed["closed"], true);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(transport.close_count(), 1);

    let commands = transport.commands().await;
    assert!(commands.iter().any(|command| {
        command.method == "Runtime.evaluate"
            && command.params["expression"]
                .as_str()
                .is_some_and(|expression| expression.contains("document.querySelector"))
    }));
    assert!(
        commands
            .iter()
            .any(|command| command.params["text"] == "héllo")
    );
}

#[tokio::test]
async fn browser_tool_rejects_invalid_arguments_without_transport_activity() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let sessions = manager_with_main(Arc::clone(&transport), ctx.session_id.as_str()).await;
    let tool = BrowserTool::new(sessions, BrowserUrlPolicy::new_allow_private());

    for args in [
        json!([]),
        json!({"action": "unknown"}),
        json!({"action": "snapshot", "max_chars": 0}),
        json!({"action": "click", "x": 9_999.0, "y": 0.0}),
        json!({"action": "click", "selector": "#a", "x": 1.0, "y": 2.0}),
        json!({"action": "type", "text": ""}),
        json!({"action": "evaluate", "expression": "  "}),
        json!({"action": "dialog", "accept": false, "prompt_text": "not allowed"}),
        json!({"action": "tabs", "unexpected": true}),
    ] {
        let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    assert_eq!(transport.commands().await.len(), 0);
}

#[tokio::test]
async fn sessions_are_namespaced_and_history_and_lifecycle_are_bounded() {
    let first = Arc::new(MockTransport::default());
    let second = Arc::new(MockTransport::default());
    let sessions = BrowserSessionManager::with_config(SessionConfig {
        max_sessions: 2,
        max_url_history: 2,
        ..SessionConfig::default()
    });
    sessions
        .open_session("one", "main", first.clone())
        .await
        .unwrap();
    sessions
        .open_session("two", "main", second.clone())
        .await
        .unwrap();
    assert!(
        sessions
            .open_session("one", "main", first.clone())
            .await
            .is_err()
    );
    assert!(
        sessions
            .open_session("three", "main", Arc::new(MockTransport::default()))
            .await
            .is_err()
    );

    for index in 0..3 {
        sessions
            .record_navigation(
                "one",
                "main",
                &format!("https://example.test/{index}"),
                Some(format!("Title {index}")),
            )
            .await
            .unwrap();
    }
    let info = sessions.info("one", "main").await.unwrap();
    assert_eq!(
        info.url_history,
        ["https://example.test/1", "https://example.test/2"]
    );
    assert_eq!(info.last_title.as_deref(), Some("Title 2"));
    assert_eq!(sessions.list_sessions(Some("one")).await.len(), 1);
    assert_eq!(sessions.list_sessions(None).await.len(), 2);
    assert!(!sessions.close_session("one", "missing").await.unwrap());
    assert_eq!(sessions.close_all().await.unwrap(), 2);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(first.close_count(), 1);
    assert_eq!(second.close_count(), 1);
}

#[tokio::test]
async fn expired_sessions_are_removed_and_transports_closed() {
    let transport = Arc::new(MockTransport::default());
    let sessions = BrowserSessionManager::new(Duration::from_millis(1));
    sessions
        .open_session("one", "main", transport.clone())
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert_eq!(sessions.cleanup_expired().await.unwrap(), 1);
    assert_eq!(sessions.session_count().await, 0);
    assert_eq!(transport.close_count(), 1);
    assert_eq!(sessions.cleanup_expired().await.unwrap(), 0);
}

#[tokio::test]
async fn computer_use_mouse_keyboard_and_scroll_actions_execute() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(640, 480).unwrap());
    assert_eq!(tool.name(), "computer_use");
    assert_eq!(tool.toolset(), "computer_use");
    assert_eq!(
        tool.parameters_schema()["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .len(),
        9
    );

    for (args, action) in [
        (
            json!({"action": "mouse_move", "x": 10.0, "y": 20.0}),
            "mouse_move",
        ),
        (
            json!({"action": "left_click", "x": 10.0, "y": 20.0}),
            "left_click",
        ),
        (
            json!({"action": "right_click", "x": 10.0, "y": 20.0}),
            "right_click",
        ),
        (
            json!({"action": "double_click", "x": 10.0, "y": 20.0}),
            "double_click",
        ),
        (json!({"action": "type", "text": "hé"}), "type"),
        (json!({"action": "key", "key": "Enter"}), "key"),
        (
            json!({"action": "scroll", "x": 10.0, "y": 20.0, "delta_y": -120.0}),
            "scroll",
        ),
    ] {
        let result = execute(&tool, args, &ctx).await;
        assert_eq!(result["action"], action);
    }

    let commands = transport.commands().await;
    assert_eq!(commands.len(), 13);
    assert_eq!(commands[0].params["type"], "mouseMoved");
    assert_eq!(commands[10].method, "Input.dispatchKeyEvent");
    assert_eq!(commands[10].params["key"], "Enter");
    assert_eq!(commands[10].params["text"], "\r");
    assert_eq!(commands[11].params["type"], "keyUp");
    assert_eq!(commands[12].params["type"], "mouseWheel");
    assert_eq!(commands[12].params["deltaY"], -120.0);
    assert!(
        commands
            .iter()
            .any(|command| command.params["text"] == "hé")
    );
}

#[tokio::test]
async fn computer_use_screenshots_and_annotations_redact_and_cleanup() {
    let directory = TempDir::new().unwrap();
    let mut invocation_secrets = SecretScope::in_memory();
    invocation_secrets
        .set("TURN_SECRET", "turn-secret-456")
        .unwrap();
    let ctx = context_with_secrets(directory.path(), invocation_secrets);
    let mut configured_secrets = SecretScope::in_memory();
    configured_secrets
        .set("ANNOTATION_SECRET", "overlay-secret-123")
        .unwrap();
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::default()).with_redactor(
        VaultPreviewRedactor::with_secrets(Arc::new(configured_secrets)),
    );

    let screenshot = execute(&tool, json!({"action": "screenshot"}), &ctx).await;
    assert_eq!(screenshot["action"], "screenshot");
    assert_eq!(screenshot["image_base64"], PNG_BASE64);
    assert_eq!(screenshot["full_page"], false);

    let annotated = execute(
        &tool,
        json!({
            "action": "annotate_preview",
            "annotation": "overlay-secret-123 turn-secret-456",
        }),
        &ctx,
    )
    .await;
    assert_eq!(annotated["full_page"], true);
    assert!(!annotated.to_string().contains("overlay-secret-123"));
    assert!(!annotated.to_string().contains("turn-secret-456"));
    assert_eq!(annotated["image_base64"], PNG_BASE64);

    let commands = transport.commands().await;
    assert_eq!(commands.len(), 4);
    assert_eq!(commands[1].method, "Runtime.evaluate");
    assert!(
        commands[1].params["expression"]
            .as_str()
            .unwrap()
            .contains("note.textContent=")
    );
    assert_eq!(commands[2].method, "Page.captureScreenshot");
    assert_eq!(commands[2].params["captureBeyondViewport"], true);
    assert!(
        commands[3].params["expression"]
            .as_str()
            .unwrap()
            .contains("note.remove()")
    );
}

#[tokio::test]
async fn computer_use_rejects_unsafe_or_invalid_actions_without_backend_calls() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let transport = Arc::new(MockTransport::default());
    let tool = ComputerUseTool::browser(transport.clone(), Viewport::new(100, 50).unwrap());

    for args in [
        json!({"action": "mouse_move", "x": 100.0, "y": 0.0}),
        json!({"action": "left_click", "x": -1.0, "y": 0.0}),
        json!({"action": "right_click", "x": 0.0, "y": 50.0}),
        json!({"action": "key", "key": "Ctrl+L"}),
        json!({"action": "key", "key": ""}),
        json!({"action": "type", "text": ""}),
        json!({"action": "scroll", "x": 0.0, "y": 0.0}),
        json!({"action": "scroll", "x": 0.0, "y": 0.0, "delta_y": 10_001.0}),
        json!({"action": "annotate_preview", "annotation": "  "}),
        json!({"action": "screenshot", "full_page": "yes"}),
        json!({"action": "spawn_shell"}),
    ] {
        let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
        assert!(
            matches!(error, HermesError::Validation(_)),
            "{args}: {error}"
        );
    }
    assert_eq!(transport.commands().await.len(), 0);
}

#[tokio::test]
async fn browser_desktop_backend_validates_direct_calls() {
    let transport = Arc::new(MockTransport::default());
    let backend = BrowserDesktopBackend::new(transport.clone());

    assert!(backend.mouse_move(f64::NAN, 0.0).await.is_err());
    assert!(backend.mouse_move(-1.0, 0.0).await.is_err());
    assert!(backend.click(0.0, 0.0, MouseButton::Left, 0).await.is_err());
    assert!(
        backend
            .click(0.0, 0.0, MouseButton::Right, 3)
            .await
            .is_err()
    );
    assert!(backend.type_text("").await.is_err());
    assert!(backend.scroll(0.0, 0.0, 0.0, 0.0).await.is_err());
    assert!(backend.key("Ctrl+C").await.is_err());
    assert_eq!(transport.commands().await.len(), 0);
}

/// Desktop backend which records every annotation it is asked to paint.
#[derive(Default)]
struct RecordingBackend {
    annotations: Mutex<Vec<String>>,
}

#[async_trait]
impl DesktopBackend for RecordingBackend {
    async fn mouse_move(&self, _x: f64, _y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn click(
        &self,
        _x: f64,
        _y: f64,
        _button: MouseButton,
        _click_count: u8,
    ) -> HermesResult<()> {
        Ok(())
    }

    async fn type_text(&self, _text: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn key(&self, _key: &str) -> HermesResult<()> {
        Ok(())
    }

    async fn scroll(&self, _x: f64, _y: f64, _delta_x: f64, _delta_y: f64) -> HermesResult<()> {
        Ok(())
    }

    async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
        Ok(PNG_BASE64.to_owned())
    }

    async fn annotate_preview(&self, annotation: &str, _full_page: bool) -> HermesResult<String> {
        self.annotations.lock().await.push(annotation.to_owned());
        Ok(PNG_BASE64.to_owned())
    }
}

#[tokio::test]
async fn computer_use_annotate_preview_redacts_before_painting() {
    let directory = TempDir::new().unwrap();
    let mut secrets = SecretScope::in_memory();
    secrets.set("ANNOTATE_SECRET", "paint-secret-789").unwrap();
    let ctx = context_with_secrets(directory.path(), secrets);
    let backend = Arc::new(RecordingBackend::default());
    let tool = ComputerUseTool::new(
        Arc::clone(&backend) as Arc<dyn DesktopBackend>,
        Viewport::default(),
    );

    let annotated = execute(
        &tool,
        json!({
            "action": "annotate_preview",
            "annotation": "annotating paint-secret-789",
        }),
        &ctx,
    )
    .await;
    assert_eq!(annotated["image_base64"], PNG_BASE64);
    assert!(!annotated.to_string().contains("paint-secret-789"));

    // The secret never reached the painter, so it can never be burned into
    // the preview pixels: only the redacted text was painted.
    let painted = backend.annotations.lock().await.clone();
    assert_eq!(painted, ["annotating [REDACTED]"]);
}

/// Minimal loopback CDP peer used by the lazy-connection tool tests.
struct LoopbackCdpServer {
    endpoint: String,
    commands: Arc<Mutex<Vec<RecordedCommand>>>,
    task: JoinHandle<()>,
}

impl LoopbackCdpServer {
    async fn start() -> Self {
        use axum::extract::State;
        use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use axum::{Json, Router};
        use futures_util::StreamExt;

        #[derive(Clone)]
        struct State_ {
            socket_url: String,
            commands: Arc<Mutex<Vec<RecordedCommand>>>,
        }

        async fn version(State(state): State<State_>) -> Json<Value> {
            Json(json!({
                "Browser": "HermesMock/1.0",
                "Protocol-Version": "1.3",
                "webSocketDebuggerUrl": state.socket_url,
            }))
        }

        async fn targets(State(state): State<State_>) -> Json<Value> {
            Json(json!([{
                "id": "hermes",
                "type": "page",
                "title": "Loopback tool page",
                "url": "about:blank",
                "webSocketDebuggerUrl": state.socket_url,
            }]))
        }

        async fn upgrade(
            State(state): State<State_>,
            websocket: WebSocketUpgrade,
        ) -> impl IntoResponse {
            websocket.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: State_) {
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
                state.commands.lock().await.push(RecordedCommand {
                    method: method.clone(),
                    params: request.get("params").cloned().unwrap_or_else(|| json!({})),
                });
                let result = match method.as_str() {
                    "Page.navigate" => json!({
                        "frameId": "main",
                        "loaderId": "loader-1",
                        "title": "Navigated loopback page",
                    }),
                    "Runtime.evaluate" => json!({
                        "result": {"type": "object", "value": "<html><body>ok</body></html>"}
                    }),
                    _ => json!({}),
                };
                let response = json!({"id": id, "result": result});
                if socket
                    .send(Message::Text(response.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let endpoint = format!("http://{address}");
        let socket_url = format!("ws://{address}/devtools/page/hermes");
        let commands: Arc<Mutex<Vec<RecordedCommand>>> = Arc::default();
        let state = State_ {
            socket_url,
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
}

impl Drop for LoopbackCdpServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[tokio::test]
async fn browser_tool_with_cdp_config_lazily_connects_and_opens_tabs() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let server = LoopbackCdpServer::start().await;
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );

    // No tab is registered, yet navigate lazily connects through CDP.
    let target = format!("{}/start", server.endpoint);
    let result = execute(&tool, json!({"action": "navigate", "url": target}), &ctx).await;
    assert_eq!(result["tab"], "main");
    assert_eq!(result["title"], "Navigated loopback page");
    assert_eq!(sessions.session_count().await, 1);
    let commands = server.commands().await;
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0].method, "Page.navigate");
    assert_eq!(commands[0].params["url"], target);
    let info = sessions
        .info(ctx.session_id.as_str(), "main")
        .await
        .unwrap();
    assert_eq!(info.url_history, [target.as_str()]);

    // The explicit open action creates a second tab against the same mock.
    let opened = execute(&tool, json!({"action": "open", "tab": "research"}), &ctx).await;
    assert_eq!(opened["opened"], true);
    assert_eq!(opened["tab"], "research");
    assert_eq!(opened["endpoint"], server.endpoint);
    assert_eq!(sessions.session_count().await, 2);
    let navigated = execute(
        &tool,
        json!({"action": "navigate", "tab": "research", "url": format!("{}/docs", server.endpoint)}),
        &ctx,
    )
    .await;
    assert_eq!(navigated["tab"], "research");
    assert_eq!(
        server
            .commands()
            .await
            .iter()
            .filter(|command| command.method == "Page.navigate")
            .count(),
        2
    );

    // Re-opening a live tab is idempotent and opens no second connection.
    let reopened = execute(&tool, json!({"action": "open", "tab": "research"}), &ctx).await;
    assert_eq!(reopened["opened"], false);
    assert_eq!(sessions.session_count().await, 2);
    assert_eq!(server.commands().await.len(), 2);

    // Closing the lazily opened tab closes its real transport.
    let closed = execute(&tool, json!({"action": "close", "tab": "main"}), &ctx).await;
    assert_eq!(closed["closed"], true);
    assert_eq!(sessions.session_count().await, 1);
}

#[tokio::test]
async fn browser_open_without_endpoint_configuration_and_untrusted_override_are_rejected() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let sessions = Arc::new(BrowserSessionManager::default());
    let tool = BrowserTool::new(Arc::clone(&sessions), BrowserUrlPolicy::new_allow_private());

    let error = tool
        .execute(json!({"action": "open"}), &ctx)
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");

    // Untrusted caller-supplied CDP endpoints must be rejected even when a
    // live loopback server exists (prevents arbitrary loopback/remote SSRF).
    let server = LoopbackCdpServer::start().await;
    let error = tool
        .execute(
            json!({"action": "open", "tab": "probe", "endpoint": server.endpoint}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    assert_eq!(sessions.session_count().await, 0);

    // Even a tool with an operator-configured CDP endpoint must refuse any
    // caller-supplied `endpoint` override.
    let configured = BrowserTool::with_cdp_config(
        Arc::clone(&sessions),
        BrowserUrlPolicy::new_allow_private(),
        server.config(),
    );
    let error = configured
        .execute(
            json!({"action": "open", "tab": "probe", "endpoint": "http://127.0.0.1:8787"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    assert_eq!(sessions.session_count().await, 0);

    // Unknown fields are still rejected for the open action.
    let error = configured
        .execute(
            json!({"action": "open", "tab": "other", "session": "bogus"}),
            &ctx,
        )
        .await
        .unwrap_err();
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
}
