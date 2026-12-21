//! Golden contract integration tests for gateway WebSocket JSON-RPC.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use hermes_agent::{AIAgent, AgentConfig};
use hermes_core::config::FallbackProviderConfig;
use hermes_core::{GatewayConfig, HermesConfig, HermesHome, McpServerConfig};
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
    "complete.slash",
    "config.get",
    "config.show",
    "cron.manage",
    "delegation.status",
    "gateway.capabilities",
    "i18n.catalog",
    "i18n.languages",
    "insights.get",
    "mcp.servers.list",
    "mcp.servers.status",
    "model.options",
    "ping",
    "plugins.list",
    "process.list",
    "profiles.describe",
    "profiles.list",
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
    "subagent.list",
    "subagent.roster",
    "toolsets.list",
    "tools.list",
    "tools.show",
    "usage.bars",
    "verification.status",
];

struct Fixture {
    _directory: TempDir,
    address: SocketAddr,
    server: JoinHandle<()>,
    store: Arc<StateStore>,
    cron: Arc<CronScheduler>,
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
        let agent = Arc::new(
            AIAgent::new_scripted(
                AgentConfig {
                    config,
                    context_window: 128_000,
                    workspace_root: workspace,
                    home: home.clone(),
                },
                Arc::clone(&store),
                vec!["parity response".to_owned()],
            )
            .unwrap(),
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
            _directory: directory,
            address,
            server,
            store,
            cron,
        }
    }

    async fn client(&self) -> WsClient {
        WsClient::connect(self.address, Some(GATEWAY_TOKEN)).await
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
    assert_eq!(called, NEW_METHODS.iter().copied().collect::<BTreeSet<_>>());
    assert_eq!(called.len(), 37);

    let ping = client.rpc("ping", json!({})).await;
    assert_eq!(ping["result"], json!({"ok": true, "pong": true}));
    let model = client.rpc("model.options", json!({})).await;
    assert_eq!(model["result"]["current"], "gpt-parity-main");
    let available = model["result"]["available"].as_array().unwrap();
    assert!(available.iter().any(|model| model == "gpt-parity-fallback"));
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
    assert_eq!(first["result"]["methods"].as_array().unwrap().len(), 58);
    assert_eq!(live.len(), 58);
    assert_eq!(expected.len(), 58);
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
        "delegation.status",
        "subagent.list",
        "subagent.roster",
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
    assert_eq!(methods.len(), 58);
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
