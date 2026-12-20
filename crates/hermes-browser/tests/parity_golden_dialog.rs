#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden checks for native JavaScript dialog response, queue disambiguation,
//! fail-closed errors, and model-visible redaction.

use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use hermes_browser::{BrowserDialogTool, BrowserSessionManager, CdpTransport, PendingDialog};
use hermes_core::{ApprovalConfig, ApprovalMode, HermesHome, HermesResult, SecretScope, SessionId};
use hermes_security::PathPolicy;
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
use hermes_tools::{Tool, ToolContext};
use serde::Deserialize;
use serde_json::{Value, json};
use tempfile::TempDir;

const UPSTREAM_SHA: &str = "89d051cef4283d8006fb52186e751282c05f9d42";
const UPSTREAM_PATHS: &[&str] = &[
    "tools/browser_dialog_tool.py",
    "browser/supervisor.py",
    "browser/supervisor_dialogs.py",
];
const SESSION_ID: &str = "dialog-session";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    upstream_paths: Vec<String>,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<DialogCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DialogCase {
    name: String,
    attached: bool,
    #[serde(default)]
    dialogs: Vec<PendingDialog>,
    args: Value,
    expected: Value,
}

#[derive(Default)]
struct MockTransport {
    commands: Mutex<Vec<(String, Value)>>,
}

#[async_trait]
impl CdpTransport for MockTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        self.commands
            .lock()
            .unwrap()
            .push((method.to_owned(), params));
        Ok(json!({}))
    }

    fn dialog_target_id(&self) -> Option<&str> {
        Some("target-1")
    }

    async fn close(&self) -> HermesResult<()> {
        Ok(())
    }
}

fn context(root: &Path) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: Some("dialog-parity-call".to_owned()),
        workspace_root: root.to_path_buf(),
        path_policy: PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Yolo,
            ..ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        hermes_home: home,
        terminal,
        bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
        session_id: SessionId(SESSION_ID.to_owned()),
        secrets: Arc::new(SecretScope::default()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
    }
}

async fn evaluate(case: &DialogCase) -> Value {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let sessions = Arc::new(BrowserSessionManager::default());
    if case.attached {
        let transport: Arc<dyn CdpTransport> = Arc::new(MockTransport::default());
        sessions
            .open_session(SESSION_ID, "main", transport)
            .await
            .unwrap();
    }
    let tool = BrowserDialogTool::new(Arc::clone(&sessions));
    for dialog in &case.dialogs {
        tool.enqueue_dialog(SESSION_ID, dialog.clone()).unwrap();
    }
    let result = tool.execute(case.args.clone(), &ctx).await.unwrap();
    let parsed: Value = serde_json::from_str(&result.output).unwrap();
    assert_eq!(
        serde_json::to_vec(&parsed).unwrap(),
        serde_json::to_vec(&result.metadata).unwrap(),
        "{} output and metadata differ",
        case.name
    );
    parsed
}

#[tokio::test]
async fn browser_dialog_contract_matches_every_golden_case_twice() {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/browser_dialog_contract.json"
    ))
    .unwrap();
    assert_eq!(fixture.family, "browser_dialog_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.upstream_paths,
        UPSTREAM_PATHS
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>()
    );
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 13);

    let mut names = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect::<Vec<_>>();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let first = evaluate(case).await;
        let second = evaluate(case).await;
        let first_bytes = serde_json::to_vec(&first).unwrap();
        let second_bytes = serde_json::to_vec(&second).unwrap();
        let expected_bytes = serde_json::to_vec(&case.expected).unwrap();
        assert_eq!(
            first_bytes, second_bytes,
            "{} must evaluate byte-identically",
            case.name
        );
        assert_eq!(
            first_bytes, expected_bytes,
            "{} must match the golden output",
            case.name
        );
        assert_eq!(first, case.expected, "{} expected value", case.name);
    }
}

#[test]
fn fixture_errors_remain_structured_and_redacted() {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/browser_dialog_contract.json"
    ))
    .unwrap();
    for case in &fixture.cases {
        if case.expected["success"] == false {
            assert!(
                case.expected["error"]
                    .as_str()
                    .is_some_and(|error| !error.is_empty()),
                "{} must expose a non-empty error string",
                case.name
            );
            assert!(
                case.expected.get("action").is_none(),
                "{} must not report an action on failure",
                case.name
            );
        }
    }
    let redacted = fixture
        .cases
        .iter()
        .find(|case| case.name == "redacted_dialog_metadata")
        .expect("redaction case is required");
    let rendered = redacted.expected.to_string();
    assert!(rendered.contains("[REDACTED]"), "{rendered}");
    for secret in ["supersecret123", "sk-abcdefghijklmnop", "secret123456"] {
        assert!(!rendered.contains(secret), "{rendered}");
    }
}
