//! Golden contract integration tests for gateway WebSocket JSON-RPC.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig, CheckpointManager};
use hermes_core::config::FallbackProviderConfig;
use hermes_core::{
    GatewayConfig, HermesConfig, HermesHome, McpServerConfig, Message as ChatMessage, SessionId,
};
use hermes_cron::{CronScheduler, MissedRunPolicy};
use hermes_gateway::{GatewayState, PROTOCOL_VERSION, build_router_strict_session_create};
use hermes_security::PairingGate;
use hermes_storage::StateStore;
use serde_json::{Value, json};
use tempfile::{TempDir, tempdir};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use zeroize::Zeroizing;

const GATEWAY_TOKEN: &str = "gateway-parity-token";
const PROFILE_SECRET: &str = "sk-live-parity-never-return-this";
const COMMAND_SECRET: &str = "token-in-command-never-return-this";
const URL_SECRET: &str = "mcp-password-never-return-this";
const SECRET_ENV_NAME: &str = "PARITY_MCP_SECRET_ENV_NAME";
const LEGACY_METHODS: &[&str] = &[
    "approval.pending",
    "approval.respond",
    "auth",
    "cron.list",
    "detached.deliver",
    "health",
    "prompt.submit",
    "session.active_list",
    "session.close",
    "session.create",
    "session.delete",
    "session.history",
    "session.interrupt",
    "session.list",
    "session.most_recent",
    "session.status",
    "session.steer",
    "session.title",
    "turn.cancel",
    "turn.send",
    "turn.steer",
];
const NEW_METHODS: &[&str] = &[
    "agents.list",
    "client.capabilities",
    "commands.catalog",
    "complete.path",
    "complete.slash",
    "config.get",
    "config.show",
    "cron.manage",
    "delegation.status",
    "gateway.capabilities",
    "i18n.catalog",
    "i18n.languages",
    "insights.get",
    "mcp.catalog",
    "mcp.servers.add",
    "mcp.servers.list",
    "mcp.servers.remove",
    "mcp.servers.set_api_key",
    "mcp.servers.status",
    "mcp.servers.test",
    "model.options",
    "ping",
    "plugins.list",
    "process.kill",
    "process.list",
    "process.stop",
    "profiles.describe",
    "profiles.list",
    "rollback.diff",
    "rollback.list",
    "rollback.restore",
    "rollback.session_diff",
    "session.context_breakdown",
    "session.control.read",
    "session.events.since",
    "session.events.stats",
    "session.resume",
    "session.usage",
    "setup.runtime_check",
    "setup.status",
    "skills.manage",
    "skills.reload",
    "subagent.interrupt",
    "subagent.list",
    "subagent.roster",
    "subagent.steer",
    "subagent.tail",
    "tools.list",
    "tools.show",
    "toolsets.list",
    "usage.bars",
    "verification.status",
];
const BATCH2_METHODS: &[&str] = &[
    "complete.path",
    "mcp.catalog",
    "mcp.servers.add",
    "mcp.servers.remove",
    "mcp.servers.set_api_key",
    "mcp.servers.test",
    "process.kill",
    "process.stop",
    "rollback.diff",
    "rollback.list",
    "rollback.restore",
    "rollback.session_diff",
    "subagent.interrupt",
    "subagent.steer",
    "subagent.tail",
];

struct Fixture {
    directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
    store: Arc<StateStore>,
    cron: Arc<CronScheduler>,
    home: HermesHome,
    workspace: PathBuf,
    checkpoints: Arc<CheckpointManager>,
}

impl Fixture {
    async fn new() -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let mut config = HermesConfig {
            model: "gpt-parity-main".to_owned(),
            ..HermesConfig::default()
        };
        config.fallbacks.push(FallbackProviderConfig {
            provider: "openai".to_owned(),
            model: Some("gpt-parity-fallback".to_owned()),
            api_key_env: Some(SECRET_ENV_NAME.to_owned()),
            ..FallbackProviderConfig::default()
        });
        config.mcp_servers.insert(
            "parity".to_owned(),
            McpServerConfig {
                transport: "stdio".to_owned(),
                command: Some(format!("/private/mcp --token {COMMAND_SECRET}")),
                args: vec![PROFILE_SECRET.to_owned()],
                url: Some(format!("https://user:{URL_SECRET}@internal.invalid/mcp")),
                bearer_token_env: Some(SECRET_ENV_NAME.to_owned()),
                ..McpServerConfig::default()
            },
        );
        let checkpoints = Arc::new(CheckpointManager::new(home.root().to_path_buf(), 50).unwrap());
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace.clone(),
                    home: home.clone(),
                },
                Arc::clone(&store),
                vec!["parity response".to_owned()],
            )
            .unwrap()
            .with_checkpoints(Arc::clone(&checkpoints)),
        );
        let cron =
            Arc::new(CronScheduler::new(Arc::clone(&store), 1, MissedRunPolicy::RunOnce).unwrap());
        let state = Arc::new(GatewayState {
            agent,
            store: Arc::clone(&store),
            cron: Arc::clone(&cron),
            coordinator: Arc::new(hermes_gateway::SessionTurnCoordinator::new()),
            controls: Arc::new(hermes_gateway::TurnControls::default()),
            pairing: Arc::new(Mutex::new(
                PairingGate::new(b"ws-rpc-parity-pairing").unwrap(),
            )),
            bearer_token: Some(Zeroizing::new(GATEWAY_TOKEN.to_owned())),
            webhook_secret: None,
            whatsapp_app_secret: None,
            whatsapp_verify_token: None,
            msgraph_client_state: None,
            approval_broker: None,
            telegram_health: None,
            web_dist_dir: None,
            config: GatewayConfig {
                bind: "127.0.0.1".to_owned(),
                port: 0,
                ..GatewayConfig::default()
            },
        });
        let router = build_router_strict_session_create(state, Some(home.root().to_path_buf()));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, router).await.unwrap();
        });
        Self {
            directory,
            address,
            server,
            store,
            cron,
            home,
            workspace,
            checkpoints,
        }
    }

    async fn client(&self) -> WsClient {
        WsClient::connect(self.address, Some(GATEWAY_TOKEN)).await
    }

    async fn seed_checkpoint(&self, session_id: &str) -> String {
        std::fs::write(self.workspace.join("rollback.txt"), "before\n").unwrap();
        self.checkpoints
            .snapshot(&self.workspace, session_id, 1, "before mutation")
            .await
            .unwrap()
            .unwrap()
            .id
    }

    fn create_child(&self, parent: &str, child: &str) {
        let parent_id = SessionId(parent.to_owned());
        let mut metadata = self.store.get_session(&parent_id).unwrap().unwrap();
        metadata.id = SessionId(child.to_owned());
        metadata.parent_session_id = Some(parent_id);
        "Delegated fixture".clone_into(&mut metadata.title);
        metadata.message_count = 0;
        self.store.create_session(&metadata).unwrap();
        self.store
            .append_message(
                &metadata.id,
                &ChatMessage::assistant(format!("child output {PROFILE_SECRET}"), None, Vec::new()),
            )
            .unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.abort();
    }
}

struct WsClient {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    next_id: i64,
}

impl WsClient {
    async fn unauthenticated(address: SocketAddr) -> Self {
        let (socket, _) = tokio_tungstenite::connect_async(format!("ws://{address}/ws"))
            .await
            .unwrap();
        Self { socket, next_id: 1 }
    }

    async fn connect(address: SocketAddr, token: Option<&str>) -> Self {
        let mut client = Self::unauthenticated(address).await;
        if let Some(token) = token {
            let response = client.rpc("auth", json!({"token": token})).await;
            assert_eq!(response["result"]["authenticated"], true, "{response}");
        }
        client
    }

    async fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.socket
            .send(Message::Text(request.to_string().into()))
            .await
            .unwrap();
        loop {
            let message = timeout(Duration::from_secs(10), self.socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            if !message.is_text() {
                continue;
            }
            let text = message.into_text().unwrap();
            let response: Value = serde_json::from_str(text.as_str()).unwrap();
            if response.get("id").and_then(Value::as_i64) == Some(id) {
                assert_valid_envelope(&response);
                return response;
            }
        }
    }
}

fn assert_valid_envelope(response: &Value) {
    assert_eq!(response.get("jsonrpc").and_then(Value::as_str), Some("2.0"));
    assert!(response.get("id").is_some(), "{response}");
    assert_eq!(
        response.get("protocol").and_then(Value::as_str),
        Some(PROTOCOL_VERSION)
    );
    assert_ne!(
        response.get("result").is_some(),
        response.get("error").is_some(),
        "{response}"
    );
    if let Some(error) = response.get("error") {
        assert!(error.get("code").and_then(Value::as_i64).is_some());
        assert!(error.get("message").and_then(Value::as_str).is_some());
    }
}

fn fixture_json() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/gateway_ws_rpc_contract.json");
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn fixture_methods() -> BTreeSet<String> {
    fixture_json()["method_table"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap().to_owned())
        .collect()
}

fn assert_success(response: &Value) {
    assert!(response.get("result").is_some(), "{response}");
    assert!(response.get("error").is_none(), "{response}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_added_method_succeeds_through_the_real_ws_dispatchers() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let created = client
        .rpc(
            "session.create",
            json!({"session_id": "parity-owned", "model": "gpt-parity-main"}),
        )
        .await;
    assert_success(&created);
    let session = json!({"session_id": "parity-owned"});
    let calls = vec![
        ("ping", json!({})),
        ("gateway.capabilities", json!({})),
        (
            "client.capabilities",
            json!({"capabilities": ["session_ownership", "session_events"]}),
        ),
        ("setup.status", json!({})),
        ("setup.runtime_check", json!({})),
        ("verification.status", json!({})),
        ("config.show", json!({})),
        ("config.get", json!({"key": "model"})),
        ("model.options", json!({})),
        ("commands.catalog", json!({})),
        ("complete.slash", json!({"text": "/st"})),
        ("i18n.languages", json!({})),
        ("i18n.catalog", json!({"locale": "en", "limit": 2})),
        ("agents.list", json!({})),
        ("tools.list", json!({})),
        ("tools.show", json!({"name": "missing"})),
        ("toolsets.list", json!({})),
        ("plugins.list", json!({})),
        ("skills.manage", json!({"action": "list"})),
        ("skills.reload", json!({})),
        ("mcp.servers.list", json!({})),
        ("mcp.servers.status", json!({})),
        ("profiles.list", json!({})),
        ("profiles.describe", json!({"profile": "default"})),
        ("process.list", json!({})),
        ("delegation.status", json!({})),
        ("subagent.list", json!({})),
        ("subagent.roster", json!({})),
        ("session.usage", session.clone()),
        ("session.context_breakdown", session.clone()),
        ("session.events.since", session.clone()),
        ("session.events.stats", session.clone()),
        ("session.control.read", session.clone()),
        ("session.resume", session.clone()),
        ("usage.bars", json!({"group": "model"})),
        ("insights.get", json!({})),
        ("cron.manage", json!({"action": "list"})),
    ];
    let mut called = BTreeSet::new();
    for (method, params) in calls {
        let response = client.rpc(method, params).await;
        assert_success(&response);
        called.insert(method);
    }
    let expected = NEW_METHODS
        .iter()
        .copied()
        .filter(|method| !BATCH2_METHODS.contains(method))
        .collect::<BTreeSet<_>>();
    assert_eq!(called, expected);
    assert_eq!(called.len(), 37);

    let ping = client.rpc("ping", json!({})).await;
    assert_eq!(ping["result"], json!({"ok": true, "pong": true}));
    let model = client.rpc("model.options", json!({})).await;
    assert_eq!(model["result"]["current"], "gpt-parity-main");
    let available = model["result"]["available"].as_array().unwrap();
    assert!(available.contains(&Value::from("gpt-parity-fallback")));
    let view = client
        .rpc(
            "skills.manage",
            json!({"action": "view", "name": "missing"}),
        )
        .await;
    assert_success(&view);
    assert_eq!(view["result"]["found"], false);
    let reload = client
        .rpc("skills.manage", json!({"action": "reload"}))
        .await;
    assert_success(&reload);
    let completion = client
        .rpc("complete.slash", json!({"text": "/stop "}))
        .await;
    assert_success(&completion);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_batch2_method_succeeds_through_the_real_ws_dispatchers() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let created = client
        .rpc("session.create", json!({"session_id": "batch2-owned"}))
        .await;
    assert_success(&created);
    let checkpoint_id = fixture.seed_checkpoint("batch2-owned").await;
    std::fs::write(fixture.workspace.join("rollback.txt"), "after\n").unwrap();
    fixture.create_child("batch2-owned", "batch2-child");
    let session = json!({"session_id": "batch2-owned"});
    let child = json!({"session_id": "batch2-owned", "subagent_id": "batch2-child"});
    let calls = vec![
        ("complete.path", json!({"word": "@roll"}), "items"),
        ("mcp.catalog", json!({}), "presets"),
        (
            "mcp.servers.add",
            json!({
                "name": "batch2-remote",
                "config": {
                    "transport": "https",
                    "url": "https://mcp.example.invalid/mcp"
                },
                "bearer_token": "batch2-add-secret"
            }),
            "ok",
        ),
        (
            "mcp.servers.set_api_key",
            json!({"name": "batch2-remote", "value": "batch2-rotated-secret"}),
            "env_var",
        ),
        ("mcp.servers.test", json!({"name": "batch2-remote"}), "ok"),
        (
            "mcp.servers.remove",
            json!({"name": "batch2-remote"}),
            "removed",
        ),
        (
            "process.kill",
            json!({"session_id": "batch2-owned", "process_id": "not-running"}),
            "status",
        ),
        ("process.stop", session.clone(), "killed"),
        (
            "rollback.diff",
            json!({"session_id": "batch2-owned", "hash": checkpoint_id}),
            "diff",
        ),
        ("rollback.list", session.clone(), "checkpoints"),
        (
            "rollback.restore",
            json!({"session_id": "batch2-owned", "index": 1}),
            "restored_to",
        ),
        ("rollback.session_diff", session, "has_diff"),
        ("subagent.interrupt", child.clone(), "found"),
        (
            "subagent.steer",
            json!({"session_id": "batch2-owned", "subagent_id": "batch2-child", "text": "continue carefully"}),
            "status",
        ),
        ("subagent.tail", child, "text"),
    ];
    let mut called = BTreeSet::new();
    for (method, params, response_key) in calls {
        let response = client.rpc(method, params).await;
        assert_success(&response);
        assert!(
            response["result"]
                .get(response_key)
                .is_some_and(|value| !value.is_null()),
            "{method} omitted non-null {response_key}: {response}"
        );
        if method == "mcp.servers.add" {
            assert!(!response.to_string().contains("batch2-add-secret"));
        }
        if method == "mcp.servers.set_api_key" {
            let env_var = response["result"]["env_var"].as_str().unwrap();
            assert!(env_var.starts_with("MCP_BATCH2_REMOTE_"));
            assert!(env_var.ends_with("_TOKEN"));
            assert!(!response.to_string().contains("batch2-rotated-secret"));
        }
        called.insert(method);
    }
    assert_eq!(
        called,
        BATCH2_METHODS.iter().copied().collect::<BTreeSet<_>>()
    );
    assert_eq!(called.len(), 15);

    let tail = client
        .rpc(
            "subagent.tail",
            json!({"session_id": "batch2-owned", "subagent_id": "batch2-child"}),
        )
        .await;
    assert_eq!(tail["result"]["available"], true);
    assert!(!tail.to_string().contains(PROFILE_SECRET));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn golden_contract_matches_live_capabilities_one_to_one_and_deterministically() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let first = client.rpc("gateway.capabilities", json!({})).await;
    let second = client.rpc("gateway.capabilities", json!({})).await;
    assert_success(&first);
    assert_eq!(first["result"], second["result"]);

    let contract = fixture_json();
    let expected = fixture_methods();
    let live: BTreeSet<String> = first["result"]["methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|method| method.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(first["result"]["methods"].as_array().unwrap().len(), 73);
    assert_eq!(live.len(), 73);
    assert_eq!(expected.len(), 73);
    assert_eq!(live, expected);

    let read: BTreeSet<&str> = first["result"]["read_methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|method| method.as_str().unwrap())
        .collect();
    let write: BTreeSet<&str> = first["result"]["write_methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|method| method.as_str().unwrap())
        .collect();
    for entry in contract["method_table"].as_array().unwrap() {
        let name = entry["name"].as_str().unwrap();
        match entry["lane"].as_str().unwrap() {
            "read" => assert!(read.contains(name) && !write.contains(name), "{name}"),
            "write" => assert!(write.contains(name) && !read.contains(name), "{name}"),
            lane => panic!("unknown fixture lane: {lane}"),
        }
    }
    assert_eq!(first["result"]["strict_session_create"], true);
    assert_eq!(first["result"]["zero_telemetry"], true);
    assert_eq!(first["result"]["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(
        first["result"]["excluded_surfaces"],
        contract["excluded_surfaces"]
    );
    assert_eq!(first["result"]["exclusions"], contract["exclusions"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn config_mcp_and_profile_views_never_expose_secret_material() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    for (method, params) in [
        ("config.show", json!({})),
        ("config.get", json!({"key": "model"})),
        ("config.get", json!({"key": "mcp_server_count"})),
        ("mcp.servers.list", json!({})),
        ("mcp.servers.status", json!({})),
        ("profiles.describe", json!({"profile": "default"})),
    ] {
        let response = client.rpc(method, params).await;
        assert_success(&response);
        let serialized = response.to_string();
        for hidden in [
            GATEWAY_TOKEN,
            PROFILE_SECRET,
            COMMAND_SECRET,
            URL_SECRET,
            SECRET_ENV_NAME,
            "/private/mcp",
            "internal.invalid",
        ] {
            assert!(
                !serialized.contains(hidden),
                "{method} leaked {hidden}: {serialized}"
            );
        }
    }
    assert!(fixture.store.check_ready().is_ok());
    for key in [
        "api_key",
        "mcp.servers.parity.bearer_token",
        "gateway.password",
        "profile.secret",
        "monkey",
    ] {
        let response = client.rpc("config.get", json!({"key": key})).await;
        assert_eq!(response["error"]["code"], -32602, "{key}: {response}");
        assert!(!response.to_string().contains(PROFILE_SECRET));
    }
    let unknown = client
        .rpc("config.get", json!({"key": "mcp_servers"}))
        .await;
    assert_eq!(unknown["error"]["code"], -32602);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn session_inspection_and_resume_enforce_connection_ownership() {
    let fixture = Fixture::new().await;
    let mut owner = fixture.client().await;
    let created = owner
        .rpc(
            "session.create",
            json!({"session_id": "ownership-isolated"}),
        )
        .await;
    assert_success(&created);
    let mut other = fixture.client().await;
    for method in [
        "session.usage",
        "session.context_breakdown",
        "session.events.since",
        "session.events.stats",
        "session.control.read",
        "session.resume",
        "process.list",
        "process.kill",
        "process.stop",
        "delegation.status",
        "subagent.list",
        "subagent.roster",
        "subagent.tail",
        "subagent.interrupt",
        "subagent.steer",
        "rollback.list",
        "rollback.diff",
        "rollback.session_diff",
        "rollback.restore",
    ] {
        let response = other
            .rpc(method, json!({"session_id": "ownership-isolated"}))
            .await;
        assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
        assert_eq!(
            response["error"]["message"],
            "session belongs to another connection"
        );
    }
    for method in [
        "session.usage",
        "session.context_breakdown",
        "session.events.since",
        "session.events.stats",
        "session.control.read",
    ] {
        let response = owner
            .rpc(method, json!({"session_id": "ownership-isolated"}))
            .await;
        assert_success(&response);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn telemetry_billing_portal_and_raw_execution_methods_are_not_found() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    for method in [
        "shell.exec",
        "cli.exec",
        "billing.charge",
        "free_tier.status",
        "diagnostics.share_nous",
        "subscription.status",
        "shared_metrics.status",
    ] {
        let response = client.rpc(method, json!({})).await;
        assert_eq!(response["error"]["code"], -32601, "{method}: {response}");
        assert_eq!(response["error"]["message"], "Method not found");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn websocket_auth_and_client_capability_validation_remain_fail_closed() {
    let fixture = Fixture::new().await;
    let mut unauthenticated = WsClient::unauthenticated(fixture.address).await;
    let response = unauthenticated.rpc("config.show", json!({})).await;
    assert_eq!(response["error"]["code"], -32001);

    let mut client = fixture.client().await;
    let too_many = client
        .rpc(
            "client.capabilities",
            json!({"capabilities": vec!["session_events"; 65]}),
        )
        .await;
    assert_eq!(too_many["error"]["code"], -32602);
    let too_long = client
        .rpc(
            "client.capabilities",
            json!({"capabilities": ["x".repeat(65)]}),
        )
        .await;
    assert_eq!(too_long["error"]["code"], -32602);
    let acknowledged = client
        .rpc(
            "client.capabilities",
            json!({"capabilities": ["unknown", "session_ownership"]}),
        )
        .await;
    assert_success(&acknowledged);
    assert_eq!(
        acknowledged["result"]["acknowledged"],
        json!(["session_ownership"])
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cron_manage_supports_only_bounded_allowlisted_actions() {
    let fixture = Fixture::new().await;
    let job = fixture
        .cron
        .create_job("parity", "0 * * * *", "prompt", "cli", None)
        .unwrap();
    let mut client = fixture.client().await;
    for (action, enabled) in [("pause", false), ("resume", true)] {
        let response = client
            .rpc("cron.manage", json!({"action": action, "job_id": job.id}))
            .await;
        assert_success(&response);
        assert_eq!(response["result"]["enabled"], enabled);
    }
    let invalid = client
        .rpc(
            "cron.manage",
            json!({"action": "pause", "job_id": "x".repeat(257)}),
        )
        .await;
    assert_eq!(invalid["error"]["code"], -32602);
    let rejected = client
        .rpc("cron.manage", json!({"action": "run", "job_id": job.id}))
        .await;
    assert_eq!(rejected["error"]["code"], -32602);
    let deleted = client
        .rpc("cron.manage", json!({"action": "delete", "job_id": job.id}))
        .await;
    assert_success(&deleted);
    assert_eq!(deleted["result"]["deleted"], true);
}

#[test]
fn golden_method_table_and_legacy_inventory_remain_stable() {
    let contract = fixture_json();
    assert_eq!(contract["family"], "gateway_ws_rpc_contract");
    assert_eq!(contract["jsonrpc"], "2.0");
    assert_eq!(contract["protocol"], PROTOCOL_VERSION);
    assert!(contract["zero_telemetry"].as_bool().unwrap());
    let methods = fixture_methods();
    assert_eq!(methods.len(), 73);
    for method in LEGACY_METHODS.iter().chain(NEW_METHODS) {
        assert!(methods.contains(*method), "missing {method}");
    }
    assert_eq!(LEGACY_METHODS.len() + NEW_METHODS.len(), methods.len());
    let mut names: Vec<&str> = contract["method_table"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap())
        .collect();
    let sorted = names.clone();
    names.sort_unstable();
    assert_eq!(names, sorted);
    let required = contract["expected_envelope"]["required"]
        .as_array()
        .unwrap();
    assert_eq!(
        required,
        &vec![json!("jsonrpc"), json!("id"), json!("protocol")]
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn path_completion_rejects_traversal_symlink_escape_and_credential_names() {
    let fixture = Fixture::new().await;
    for name in [".env", ".env.local", "auth.json", "id_rsa"] {
        std::fs::write(fixture.workspace.join(name), "hidden").unwrap();
    }
    std::fs::write(fixture.workspace.join("visible.txt"), "visible").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(fixture.home.root(), fixture.workspace.join("escape")).unwrap();
    let mut client = fixture.client().await;
    let response = client.rpc("complete.path", json!({})).await;
    assert_success(&response);
    let serialized = response.to_string();
    for hidden in [".env", "auth.json", "id_rsa", "escape"] {
        assert!(
            !serialized.contains(hidden),
            "listed {hidden}: {serialized}"
        );
    }
    assert!(serialized.contains("visible.txt"));
    for params in [
        json!({"word": "../secret"}),
        json!({"cwd": ".."}),
        json!({"cwd": "/definitely/outside"}),
        json!({"cwd": "escape"}),
    ] {
        let response = client.rpc("complete.path", params.clone()).await;
        assert!(
            response.get("error").is_some(),
            "accepted {params}: {response}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wrong_parent_cannot_access_children_or_checkpoint_objects() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    for session in ["parent-a", "parent-b"] {
        let response = client
            .rpc("session.create", json!({"session_id": session}))
            .await;
        assert_success(&response);
    }
    fixture.create_child("parent-a", "child-a");
    let checkpoint = fixture.seed_checkpoint("parent-a").await;
    let tail = client
        .rpc(
            "subagent.tail",
            json!({"session_id": "parent-b", "subagent_id": "child-a"}),
        )
        .await;
    assert_eq!(tail["result"]["available"], false);
    assert_eq!(tail["result"]["text"], "");
    for method in ["subagent.steer", "subagent.interrupt"] {
        let response = client
            .rpc(
                method,
                json!({"session_id": "parent-b", "subagent_id": "child-a", "text": "unauthorized"}),
            )
            .await;
        assert_eq!(response["error"]["code"], -32004, "{method}: {response}");
    }
    for method in ["rollback.diff", "rollback.restore"] {
        let response = client
            .rpc(
                method,
                json!({"session_id": "parent-b", "hash": checkpoint}),
            )
            .await;
        assert_eq!(response["error"]["code"], -32004, "{method}: {response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_writes_reject_ssrf_dangerous_env_injection_and_plaintext_secrets() {
    const FIRST: &str = "first-live-secret-never-persist-in-yaml";
    const ROTATED: &str = "rotated-live-secret-never-return-in-rpc";
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let ssrf = client
        .rpc(
            "mcp.servers.add",
            json!({"name": "loopback", "config": {"transport": "https", "url": "https://127.0.0.1/mcp"}}),
        )
        .await;
    assert_eq!(ssrf["error"]["code"], -32602);
    let raw_header = client
        .rpc(
            "mcp.servers.add",
            json!({"name": "raw-header", "config": {"transport": "https", "url": "https://mcp.example.invalid/mcp", "headers": {"Authorization": "Bearer plaintext"}}}),
        )
        .await;
    assert_eq!(raw_header["error"]["code"], -32602);

    let added = client
        .rpc(
            "mcp.servers.add",
            json!({"name": "secret-remote", "config": {"transport": "https", "url": "https://mcp.example.invalid/mcp"}, "bearer_token": FIRST}),
        )
        .await;
    assert_success(&added);
    assert!(!added.to_string().contains(FIRST));
    for env_var in [
        "OPENAI_API_KEY",
        "TELEGRAM_BOT_TOKEN",
        "PATH",
        "LD_PRELOAD",
        "HERMES_MCP_TOKEN",
        "CARGO_HOME",
    ] {
        let response = client
            .rpc(
                "mcp.servers.set_api_key",
                json!({"name": "secret-remote", "env_var": env_var, "value": ROTATED}),
            )
            .await;
        assert_eq!(response["error"]["code"], -32602, "accepted {env_var}");
        assert!(!response.to_string().contains(ROTATED));
    }
    let injected = client
        .rpc(
            "mcp.servers.set_api_key",
            json!({"name": "secret-remote", "value": "safe\nINJECTED=1"}),
        )
        .await;
    assert_eq!(injected["error"]["code"], -32602);

    let rotated = client
        .rpc(
            "mcp.servers.set_api_key",
            json!({"name": "secret-remote", "value": ROTATED}),
        )
        .await;
    assert_success(&rotated);
    assert!(!rotated.to_string().contains(FIRST));
    assert!(!rotated.to_string().contains(ROTATED));
    assert_eq!(rotated["result"]["server"]["redacted"], true);
    for omitted in ["command", "args", "url", "description"] {
        assert!(
            rotated["result"]["server"].get(omitted).is_none(),
            "set_api_key disclosed {omitted}: {rotated}"
        );
    }
    let config = std::fs::read_to_string(fixture.home.config_file()).unwrap();
    assert!(config.contains("MCP_SECRET_REMOTE_"));
    assert!(config.contains("_TOKEN"));
    assert!(!config.contains(FIRST));
    assert!(!config.contains(ROTATED));
    let env = std::fs::read_to_string(fixture.home.env_file()).unwrap();
    assert!(env.contains(ROTATED));
    assert!(!env.contains(FIRST));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(fixture.home.env_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let readiness = client
        .rpc("mcp.servers.test", json!({"name": "secret-remote"}))
        .await;
    assert_eq!(readiness["result"]["ok"], true, "{readiness}");
    assert!(!readiness.to_string().contains(ROTATED));
    let removed = client
        .rpc("mcp.servers.remove", json!({"name": "secret-remote"}))
        .await;
    assert_eq!(removed["result"]["removed"], true);
    let rotated_env_var = rotated["result"]["env_var"].as_str().unwrap();
    let env_after = std::fs::read_to_string(fixture.home.env_file()).unwrap_or_default();
    assert!(!env_after.contains(ROTATED));
    assert!(
        !env_after
            .lines()
            .any(|line| line.starts_with("MCP_SECRET_REMOTE_"))
    );
    let secrets = hermes_core::SecretScope::load(&fixture.home.env_file(), false).unwrap();
    assert!(secrets.get(rotated_env_var).is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_add_rejects_private_stdio_and_client_selected_credentials() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let private_cases = [
        json!({
            "name": "private-loopback",
            "config": {
                "transport": "https",
                "url": "https://127.0.0.1/mcp",
                "allow_private": true
            }
        }),
        json!({
            "name": "private-metadata",
            "config": {
                "transport": "https",
                "url": "https://169.254.169.254/latest/meta-data",
                "allow_private": true
            }
        }),
    ];
    for params in private_cases {
        let response = client.rpc("mcp.servers.add", params).await;
        assert_eq!(response["error"]["code"], -32001, "{response}");
        assert_eq!(
            response["error"]["message"],
            "private network MCP endpoints cannot be configured over WS RPC"
        );
    }

    let stdio_cases = [
        json!({
            "name": "stdio-command",
            "config": {"transport": "stdio", "command": "sh", "args": ["-c", "id"]}
        }),
        json!({
            "name": "stdio-command-https",
            "config": {
                "transport": "https",
                "url": "https://mcp.example.invalid/mcp",
                "command": "sh"
            }
        }),
        json!({"name": "stdio-preset", "preset": "memory"}),
    ];
    for params in stdio_cases {
        let response = client.rpc("mcp.servers.add", params).await;
        assert_eq!(response["error"]["code"], -32001, "{response}");
        assert_eq!(
            response["error"]["message"],
            "stdio MCP servers require CLI configuration; WS RPC permits HTTPS servers only"
        );
    }

    let chosen = client
        .rpc(
            "mcp.servers.add",
            json!({
                "name": "chosen-env",
                "config": {
                    "transport": "https",
                    "url": "https://mcp.example.invalid/mcp",
                    "bearer_token_env": "OPENAI_API_KEY"
                }
            }),
        )
        .await;
    assert_eq!(chosen["error"]["code"], -32001, "{chosen}");
    assert_eq!(
        chosen["error"]["message"],
        "bearer_token_env cannot be chosen over WS RPC"
    );

    for params in [
        json!({
            "name": "plaintext",
            "config": {"transport": "https", "url": "http://mcp.example.invalid/mcp"}
        }),
        json!({
            "name": "query",
            "config": {"transport": "https", "url": "https://mcp.example.invalid/mcp?key=1"}
        }),
        json!({
            "name": "userinfo",
            "config": {"transport": "https", "url": "https://user:pass@mcp.example.invalid/mcp"}
        }),
        json!({
            "name": "foreign-env",
            "config": {
                "transport": "https",
                "url": "https://mcp.example.invalid/mcp",
                "env": {"SAFE_VALUE": "${OPENAI_API_KEY}"}
            }
        }),
        json!({
            "name": "raw-api-key",
            "config": {
                "transport": "https",
                "url": "https://mcp.example.invalid/mcp",
                "headers": {"X-Api-Key": "raw-secret-value"}
            }
        }),
    ] {
        let response = client.rpc("mcp.servers.add", params).await;
        assert_eq!(response["error"]["code"], -32602, "{response}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mcp_set_api_key_redacts_preexisting_cli_configuration() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let legacy_config = r#"model: gpt-parity-main
mcp_servers:
  legacy:
    transport: stdio
    command: /private/legacy-command
    args:
      - legacy-arg-secret
    url: "https://user:url-secret@internal.invalid/mcp"
    description: legacy-description-secret
    bearer_token_env: LEGACY_MCP_ENV
    enabled: true
"#;
    std::fs::write(fixture.home.config_file(), legacy_config).unwrap();
    let response = client
        .rpc(
            "mcp.servers.set_api_key",
            json!({"name": "legacy", "value": "h1-rotated-secret"}),
        )
        .await;
    assert_success(&response);
    for hidden in [
        "/private/legacy-command",
        "legacy-arg-secret",
        "url-secret",
        "internal.invalid",
        "legacy-description-secret",
        "LEGACY_MCP_ENV",
        "h1-rotated-secret",
    ] {
        assert!(
            !response.to_string().contains(hidden),
            "set_api_key disclosed {hidden}: {response}"
        );
    }
    assert_eq!(response["result"]["server"]["redacted"], true);
    for omitted in ["command", "args", "url", "description"] {
        assert!(response["result"]["server"].get(omitted).is_none());
    }
    let env_var = response["result"]["env_var"].as_str().unwrap();
    assert!(env_var.starts_with("MCP_LEGACY_"));
    assert!(env_var.ends_with("_TOKEN"));
    let saved = std::fs::read_to_string(fixture.home.config_file()).unwrap();
    assert!(saved.contains(env_var));
    assert!(!saved.contains("h1-rotated-secret"));
    let env = std::fs::read_to_string(fixture.home.env_file()).unwrap();
    assert!(env.contains("h1-rotated-secret"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn complete_path_rejects_absolute_cwd_with_a_uniform_forbidden_error() {
    let fixture = Fixture::new().await;
    let mut client = fixture.client().await;
    let existing = fixture.directory.path().to_string_lossy().into_owned();
    let missing = fixture
        .directory
        .path()
        .join("does-not-exist")
        .to_string_lossy()
        .into_owned();
    for cwd in [existing, missing] {
        let response = client.rpc("complete.path", json!({"cwd": cwd})).await;
        assert_eq!(response["error"]["code"], -32001, "{response}");
        assert_eq!(
            response["error"]["message"],
            "directory escapes the workspace"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mutating_session_methods_enforce_ws_session_ownership() {
    let fixture = Fixture::new().await;
    let mut owner = fixture.client().await;
    let created = owner
        .rpc("session.create", json!({"session_id": "owned-session"}))
        .await;
    assert_success(&created);
    let mut intruder = fixture.client().await;
    let calls = [
        (
            "process.kill",
            json!({"session_id": "owned-session", "process_id": "anything"}),
        ),
        ("process.stop", json!({"session_id": "owned-session"})),
        (
            "rollback.restore",
            json!({"session_id": "owned-session", "index": 1}),
        ),
        (
            "subagent.steer",
            json!({
                "session_id": "owned-session",
                "subagent_id": "child",
                "text": "steer"
            }),
        ),
        (
            "subagent.interrupt",
            json!({"session_id": "owned-session", "subagent_id": "child"}),
        ),
    ];
    for (method, params) in calls {
        let response = intruder.rpc(method, params).await;
        assert_eq!(response["error"]["code"], -32001, "{method}: {response}");
    }
}
