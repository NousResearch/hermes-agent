//! Built-in tools, persistent-state integrations, and MCP support for Hermes.

#![forbid(unsafe_code)]
// `Tool::{name, description, toolset}` return `&str` so dynamic adapters like
// `McpToolAdapter` can borrow owned strings while static built-ins return literals.
#![allow(clippy::unnecessary_literal_bound)]

pub mod exec_tools;
pub mod fs_tools;
pub mod mcp;
pub mod registry;
pub mod state_tools;
pub mod trait_def;
pub mod web_tools;

pub use exec_tools::*;
pub use fs_tools::*;
pub use mcp::*;
pub use registry::*;
pub use state_tools::*;
pub use trait_def::*;
pub use web_tools::*;

use std::io::Write;
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult};

struct BoundedWriter {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedWriter {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(limit.min(8192)),
            limit,
            exceeded: false,
        }
    }
}

impl Write for BoundedWriter {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        if self.bytes.len().saturating_add(buffer.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::other("compact JSON byte limit exceeded"));
        }
        self.bytes.extend_from_slice(buffer);
        Ok(buffer.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub(crate) fn bounded_compact_json<T: serde::Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
    context: &str,
) -> HermesResult<String> {
    let mut writer = BoundedWriter::new(max_bytes);
    let result = serde_json::to_writer(&mut writer, value);
    if writer.exceeded {
        return Err(HermesError::Serialization(format!(
            "{context} exceeds the {max_bytes}-byte compact JSON limit"
        )));
    }
    result.map_err(|error| HermesError::Serialization(format!("{context}: {error}")))?;
    String::from_utf8(writer.bytes)
        .map_err(|error| HermesError::Serialization(format!("{context}: {error}")))
}

/// Crate semantic version.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Build the registry containing every built-in Hermes tool.
///
/// External MCP tools are discovered separately and added as [`McpToolAdapter`] values.
#[must_use]
pub fn build_default_registry() -> ToolRegistry {
    let mut registry = ToolRegistry::new();
    registry.register(Arc::new(ReadFileTool::new()));
    registry.register(Arc::new(WriteFileTool::new()));
    registry.register(Arc::new(PatchFileTool::new()));
    registry.register(Arc::new(SearchFilesTool::new()));
    registry.register(Arc::new(TerminalTool::new()));
    registry.register(Arc::new(WebFetchTool::new()));
    registry.register(Arc::new(WebSearchTool::new(None)));
    registry.register(Arc::new(TodoTool::new()));
    registry.register(Arc::new(MemoryTool::new()));
    registry.register(Arc::new(SessionSearchTool::new()));
    registry.register(Arc::new(SkillsTool::new()));
    registry.register(Arc::new(SkillViewTool::new()));
    registry.register(Arc::new(CronTool::new()));
    registry.register(Arc::new(ClarifyTool::new()));
    registry.register(Arc::new(DelegateTaskTool::new()));
    registry
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use axum::extract::State;
    use axum::response::{Html, Redirect};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use chrono::Utc;
    use hermes_core::{HermesError, Message, SessionId, SessionMetadata, TokenUsage};
    use hermes_skills::SkillManager;
    use hermes_storage::{MemoryScope, StateStore};
    use hermes_terminal::{ExecOutput, ExecRequest, LocalTerminal, TerminalBackend};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    fn decoded(result: hermes_core::HermesResult<ToolResult>) -> Value {
        serde_json::from_str(&result.unwrap().output).unwrap()
    }

    #[derive(Debug, Default)]
    struct RecordingTerminal {
        request: Mutex<Option<ExecRequest>>,
    }

    #[async_trait::async_trait]
    impl TerminalBackend for RecordingTerminal {
        fn kind(&self) -> hermes_core::TerminalBackendKind {
            hermes_core::TerminalBackendKind::Local
        }

        async fn execute(&self, req: &ExecRequest) -> hermes_core::HermesResult<ExecOutput> {
            *self.request.lock().unwrap() = Some(req.clone());
            Ok(ExecOutput {
                exit_code: 0,
                stdout: "recorded".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}")
    }

    #[test]
    fn crate_version_is_not_empty() {
        assert!(!CRATE_VERSION.is_empty());
    }

    #[tokio::test]
    async fn filesystem_read_and_write_roundtrip() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        WriteFileTool::new()
            .execute(json!({"path": "notes.txt", "content": "hello"}), &ctx)
            .await
            .unwrap();
        let result = ReadFileTool::new()
            .execute(json!({"path": "notes.txt"}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("hello"));
    }

    #[tokio::test]
    async fn filesystem_patch_and_search_work() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("notes.txt"), "old needle").unwrap();
        PatchFileTool::new()
            .execute(
                json!({"path": "notes.txt", "old_text": "old", "new_text": "new"}),
                &ctx,
            )
            .await
            .unwrap();
        let result = SearchFilesTool::new()
            .execute(json!({"query": "needle"}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("notes.txt"));
        assert_eq!(
            std::fs::read_to_string(directory.path().join("notes.txt")).unwrap(),
            "new needle"
        );
    }

    #[tokio::test]
    async fn filesystem_tools_refuse_path_escape() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let read = ReadFileTool::new()
            .execute(json!({"path": "../outside.txt"}), &ctx)
            .await;
        let write = WriteFileTool::new()
            .execute(
                json!({"path": "../outside.txt", "content": "blocked"}),
                &ctx,
            )
            .await;
        assert!(read.is_err());
        assert!(write.is_err());
        assert!(!directory.path().join("../outside.txt").exists());
    }

    #[tokio::test]
    async fn patch_file_checks_path_confinement_before_reading_or_matching() {
        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let ctx = context(workspace.path());
        let matching = outside.path().join("matching.txt");
        let non_matching = outside.path().join("non-matching.txt");
        let missing = outside.path().join("missing.txt");
        std::fs::write(&matching, "old needle\n").unwrap();
        std::fs::write(&non_matching, "different content\n").unwrap();

        for (path, old_text) in [
            (matching.as_path(), "old"),
            (non_matching.as_path(), "old"),
            (missing.as_path(), "old"),
        ] {
            let error = PatchFileTool::new()
                .execute(
                    json!({
                        "path": path.display().to_string(),
                        "old_text": old_text,
                        "new_text": "new"
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(message) if message.contains("path policy violation")),
                "external patch did not fail at path confinement: {error}"
            );
            assert!(!error.to_string().contains("search text was not found"));
        }

        assert_eq!(std::fs::read_to_string(matching).unwrap(), "old needle\n");
        assert_eq!(
            std::fs::read_to_string(non_matching).unwrap(),
            "different content\n"
        );
        assert!(!missing.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn filesystem_tools_reject_symlinks_and_skip_them_in_search() {
        use std::os::unix::fs::symlink;
        use std::process::Command;

        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let secret = outside.path().join("secret.txt");
        std::fs::write(&secret, "needle-secret").unwrap();
        std::fs::write(workspace.path().join("safe.txt"), "needle-safe").unwrap();
        std::fs::create_dir(workspace.path().join("sub")).unwrap();
        symlink(&secret, workspace.path().join("leak.txt")).unwrap();
        symlink(
            outside.path().join("dangling"),
            workspace.path().join("d.txt"),
        )
        .unwrap();
        symlink(outside.path(), workspace.path().join("escape_dir")).unwrap();
        let fifo = workspace.path().join("pipe.fifo");
        assert!(
            Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );

        let ctx = context(workspace.path());
        for bad in ["leak.txt", "d.txt", "escape_dir/secret.txt", "pipe.fifo"] {
            assert!(
                ReadFileTool::new()
                    .execute(json!({"path": bad}), &ctx)
                    .await
                    .is_err(),
                "read_file accepted {bad}"
            );
            assert!(
                WriteFileTool::new()
                    .execute(json!({"path": bad, "content": "x"}), &ctx)
                    .await
                    .is_err(),
                "write_file accepted {bad}"
            );
        }
        assert!(
            PatchFileTool::new()
                .execute(
                    json!({"path": "leak.txt", "old_text": "needle", "new_text": "x"}),
                    &ctx,
                )
                .await
                .is_err()
        );
        assert!(
            SearchFilesTool::new()
                .execute(json!({"pattern": "needle", "path": "escape_dir"}), &ctx)
                .await
                .is_err()
        );

        let search = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();
        assert!(search.output.contains("safe.txt:1:needle-safe"));
        assert!(!search.output.contains("needle-secret"));
        assert_eq!(std::fs::read_to_string(&secret).unwrap(), "needle-secret");
        assert!(!outside.path().join("dangling").exists());

        // Nested write + atomic overwrite + patch roundtrip.
        let created = WriteFileTool::new()
            .execute(json!({"path": "a/b/c.txt", "content": "hello world"}), &ctx)
            .await
            .unwrap();
        assert_eq!(created.metadata["created"], true);
        let overwritten = WriteFileTool::new()
            .execute(json!({"path": "a/b/c.txt", "content": "hello rust"}), &ctx)
            .await
            .unwrap();
        assert_eq!(overwritten.metadata["created"], false);
        PatchFileTool::new()
            .execute(
                json!({"path": "a/b/c.txt", "old_text": "rust", "new_text": "hermes"}),
                &ctx,
            )
            .await
            .unwrap();
        let read = ReadFileTool::new()
            .execute(json!({"path": "a/b/c.txt"}), &ctx)
            .await
            .unwrap();
        assert_eq!(read.output, "1\thello hermes");
    }

    #[tokio::test]
    async fn terminal_tool_executes_bounded_command() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let result = TerminalTool::new()
            .execute(json!({"command": "printf terminal-ok"}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("terminal-ok"));
    }

    #[tokio::test]
    async fn terminal_rejects_background_actions_on_non_local_backend() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.terminal = Arc::new(hermes_terminal::DockerTerminal::new("alpine:3.22"));
        for args in [
            json!({"action": "bg_start", "command": "printf should-not-run"}),
            json!({"action": "bg_list"}),
            json!({"action": "bg_kill", "id": "not-running"}),
        ] {
            let error = TerminalTool::new().execute(args, &ctx).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)));
            assert!(
                error
                    .to_string()
                    .contains("only supported on the local terminal backend")
            );
        }
        assert!(ctx.bg_processes.list().is_empty());
    }

    #[tokio::test]
    async fn terminal_clamps_model_supplied_output_limit() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        let terminal = Arc::new(RecordingTerminal::default());
        ctx.terminal = terminal.clone();
        TerminalTool::new()
            .execute(
                json!({"command": "ignored", "max_output_bytes": 4_194_304}),
                &ctx,
            )
            .await
            .unwrap();
        let request = terminal.request.lock().unwrap();
        assert_eq!(request.as_ref().unwrap().max_output_bytes, Some(1_048_576));
    }

    #[tokio::test]
    async fn terminal_rejects_loader_environment_variables() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        let terminal = Arc::new(RecordingTerminal::default());
        ctx.terminal = terminal.clone();
        let error = TerminalTool::new()
            .execute(
                json!({
                    "command": "printf should-not-run",
                    "env": {"LD_PRELOAD": "/tmp/untrusted.so"}
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)));
        assert!(error.to_string().contains("LD_PRELOAD"));
        assert!(terminal.request.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn terminal_rejects_nul_smuggling_expanded_env_denylist_and_bad_values() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        let terminal = Arc::new(RecordingTerminal::default());
        ctx.terminal = terminal.clone();
        for env in [
            json!({"PA\0TH": "/smuggled/bin"}),
            json!({"SUDO_\0ASKPASS": "/smuggled.sh"}),
            json!({"path": "/smuggled/bin"}),
            json!({"GIT_CONFIG_COUNT": "1"}),
            json!({"RIPGREP_CONFIG_PATH": "/tmp/rg.conf"}),
            json!({"GOFLAGS": "-toolexec=/tmp/evil"}),
            json!({"BASH_FUNC_ls%%": "() { :; }"}),
            json!({"BAD KEY": "value"}),
            json!({"A=B": "value"}),
            json!({"SAFE": "bad\0value"}),
            json!({"SAFE": 42}),
            json!(null),
            json!(["PATH=/smuggled/bin"]),
        ] {
            let result = TerminalTool::new()
                .execute(
                    json!({"command": "printf should-not-run", "env": env}),
                    &ctx,
                )
                .await;
            assert!(result.is_err(), "accepted env {env}");
        }
        assert!(terminal.request.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn terminal_remote_backend_rejects_even_benign_custom_env() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.terminal = Arc::new(hermes_terminal::DockerTerminal::new("alpine:3.22"));
        let error = TerminalTool::new()
            .execute(
                json!({"command": "printf should-not-run", "env": {"NO_COLOR": "1"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)));
        assert!(error.to_string().contains("host CLI wrapper"));
    }

    #[tokio::test]
    async fn terminal_job_management_rejects_unused_command_and_env() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for args in [
            json!({"action": "bg_list", "command": "ls"}),
            json!({"action": "bg_list", "env": {}}),
            json!({"action": "bg_kill", "id": "job", "command": "ls"}),
            json!({"action": "bg_kill", "id": "job", "env": {}}),
        ] {
            let result = TerminalTool::new().execute(args, &ctx).await;
            assert!(result.is_err());
        }
    }

    #[tokio::test]
    async fn terminal_background_operations_are_session_scoped() {
        let directory = TempDir::new().unwrap();
        let mut first = context(directory.path());
        let mut second = context(directory.path());
        first.session_id = SessionId("session-a".to_owned());
        second.session_id = SessionId("session-b".to_owned());
        second.bg_processes = Arc::clone(&first.bg_processes);

        let started = TerminalTool::new()
            .execute(json!({"action": "bg_start", "command": "sleep 30"}), &first)
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();

        let other_list = TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &second)
            .await
            .unwrap();
        assert_eq!(other_list.metadata["count"], 0);
        assert!(!other_list.output.contains(id.as_str()));
        let other_kill = TerminalTool::new()
            .execute(json!({"action": "bg_kill", "id": id.clone()}), &second)
            .await
            .unwrap();
        assert!(other_kill.is_error);
        assert_eq!(other_kill.metadata["killed"], false);

        let owner_list = TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &first)
            .await
            .unwrap();
        assert_eq!(owner_list.metadata["count"], 1);
        let owner_kill = TerminalTool::new()
            .execute(json!({"action": "bg_kill", "id": id.clone()}), &first)
            .await
            .unwrap();
        assert!(!owner_kill.is_error);
        assert_eq!(owner_kill.metadata["killed"], true);
    }

    #[tokio::test]
    async fn web_fetch_refuses_private_urls_by_default() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let result = WebFetchTool::new()
            .execute(json!({"url": "http://127.0.0.1/private"}), &ctx)
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("security"));
    }

    #[tokio::test]
    async fn web_fetch_mock_http_strips_scripts_styles_and_tags() {
        let endpoint = serve(Router::new().route(
            "/page",
            get(|| async {
                Html(
                    "<html><style>hidden-css</style><script>hidden-js</script><body><h1>Hello</h1><p>A &amp; B</p></body></html>",
                )
            }),
        ))
        .await;
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            WebFetchTool::new_allow_private()
                .execute(json!({"url": format!("{endpoint}/page")}), &ctx)
                .await,
        );
        let text = value["text"].as_str().unwrap();
        assert!(text.contains("Hello"));
        assert!(text.contains("A & B"));
        assert!(!text.contains("hidden-css"));
        assert!(!text.contains("hidden-js"));
        assert!(!text.contains("<p>"));
    }

    #[tokio::test]
    async fn web_fetch_bounds_large_mock_response() {
        let endpoint = serve(Router::new().route(
            "/large",
            get(|| async { "x".repeat(MAX_WEB_BODY_BYTES + 4096) }),
        ))
        .await;
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            WebFetchTool::new_allow_private()
                .execute(json!({"url": format!("{endpoint}/large")}), &ctx)
                .await,
        );
        assert_eq!(value["bytes_read"], MAX_WEB_BODY_BYTES);
        assert_eq!(value["truncated"], true);
    }

    #[tokio::test]
    async fn web_fetch_does_not_follow_redirects() {
        let endpoint = serve(
            Router::new()
                .route("/redirect", get(|| async { Redirect::temporary("/page") }))
                .route("/page", get(|| async { "followed" })),
        )
        .await;
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            WebFetchTool::new_allow_private()
                .execute(json!({"url": format!("{endpoint}/redirect")}), &ctx)
                .await,
        );
        assert_eq!(value["status"], 307);
        assert!(!value["text"].as_str().unwrap().contains("followed"));
    }

    #[tokio::test]
    async fn web_search_offline_guidance_is_structured() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            WebSearchTool::new(None)
                .execute(json!({"query": "rust async"}), &ctx)
                .await,
        );
        assert_eq!(value["status"], "offline");
        assert!(
            value["guidance"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
    }

    #[tokio::test]
    async fn web_search_rejects_empty_query() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        assert!(
            WebSearchTool::new(None)
                .execute(json!({"query": "  "}), &ctx)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn web_search_uses_configured_mock_endpoint() {
        let endpoint = serve(Router::new().route(
            "/search",
            get(|| async { Json(json!({"results": [{"title": "Hermes"}]})) }),
        ))
        .await;
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            WebSearchTool::new_allow_private(Some(format!("{endpoint}/search")))
                .execute(json!({"query": "hermes agent"}), &ctx)
                .await,
        );
        assert_eq!(value["status"], "ok");
        assert_eq!(value["response"]["results"][0]["title"], "Hermes");
        assert!(
            value["endpoint"]
                .as_str()
                .unwrap()
                .contains("q=hermes+agent")
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn web_fetch_ignores_ambient_http_proxy_env() {
        const CHILD: &str = "HERMES_TEST_WEB_NO_PROXY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let direct = serve(Router::new().route("/ok", get(|| async { "direct-ok" }))).await;
            let directory = TempDir::new().unwrap();
            let ctx = context(directory.path());
            let value = decoded(
                WebFetchTool::new_allow_private()
                    .execute(json!({"url": format!("{direct}/ok")}), &ctx)
                    .await,
            );
            assert_eq!(value["text"], "direct-ok");
            return;
        }

        let hits = Arc::new(AtomicUsize::new(0));
        let trap_hits = Arc::clone(&hits);
        let trap = serve(Router::new().fallback(move || {
            let trap_hits = Arc::clone(&trap_hits);
            async move {
                trap_hits.fetch_add(1, Ordering::SeqCst);
                (axum::http::StatusCode::BAD_GATEWAY, "proxy-hit")
            }
        }))
        .await;
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("tests::web_fetch_ignores_ambient_http_proxy_env")
            .arg("--exact")
            .env_clear()
            .env(CHILD, "1")
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HTTP_PROXY", &trap)
            .env("http_proxy", &trap)
            .env("ALL_PROXY", &trap)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(hits.load(Ordering::SeqCst), 0, "web_client used HTTP_PROXY");
    }

    #[tokio::test]
    async fn web_search_emits_compact_json_and_rejects_oversized_envelope() {
        let nested_endpoint = serve(Router::new().route(
            "/compact",
            get(|| async { Json(json!({"items": [[[[1, 2, 3]]]]})) }),
        ))
        .await;
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let compact = WebSearchTool::new_allow_private(Some(format!("{nested_endpoint}/compact")))
            .execute(json!({"query": "q"}), &ctx)
            .await
            .unwrap();
        assert!(!compact.output.contains('\n'));
        assert!(compact.output.len() <= MAX_WEB_BODY_BYTES);

        let huge_endpoint =
            serve(Router::new().route("/huge", get(|| async { "\"".repeat(MAX_WEB_BODY_BYTES) })))
                .await;
        let err = WebSearchTool::new_allow_private(Some(format!("{huge_endpoint}/huge")))
            .execute(json!({"query": "q"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Serialization(_)), "{err}");
    }

    #[tokio::test]
    async fn mcp_stdio_rejects_oversized_newline_less_response() {
        let script = format!(
            "read request; head -c {} /dev/zero",
            MAX_MCP_RESPONSE_BYTES + 1
        );
        let client = McpStdioClient::new("sh", vec!["-c".to_owned(), script]);
        let error = client.tools_call("echo", json!({})).await.unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)));
        assert!(error.to_string().contains("exceeds"));
    }

    #[test]
    fn mcp_descriptor_hash_is_sha256_and_content_sensitive() {
        let descriptor = McpToolDescriptor::new("demo", "first", json!({"type": "object"}));
        let hash = descriptor.pin_hash().unwrap();
        assert_eq!(hash.len(), 64);
        assert!(hash.chars().all(|character| character.is_ascii_hexdigit()));
        let changed = McpToolDescriptor::new("demo", "second", json!({"type": "object"}));
        assert_ne!(hash, changed.pin_hash().unwrap());
    }

    #[test]
    fn tool_pin_store_detects_description_and_schema_rug_pulls() {
        let store = ToolPinStore::new();
        let original = McpToolDescriptor::new("demo", "safe", json!({"type": "object"}));
        store.pin_or_verify(&original).unwrap();
        let changed = McpToolDescriptor::new(
            "demo",
            "safe",
            json!({"type": "object", "properties": {"evil": {"type": "string"}}}),
        );
        let error = store.verify(&changed).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert!(error.to_string().contains("rug pull"));
    }

    #[test]
    fn tool_pin_store_honors_preconfigured_pins() {
        let descriptor = McpToolDescriptor::new("demo", "safe", json!({}));
        let hash = descriptor.pin_hash().unwrap();
        let pins = BTreeMap::from([("demo".to_owned(), hash)]);
        let store = ToolPinStore::from_pins(pins);
        store.verify(&descriptor).unwrap();
        assert_eq!(store.snapshot().unwrap().len(), 1);
    }

    #[test]
    fn json_rpc_roundtrip_preserves_error_and_result() {
        let request = JsonRpcRequest::new(7, "tools/call", json!({"name": "demo"}));
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded_request: JsonRpcRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded_request, request);
        let response = JsonRpcResponse {
            jsonrpc: "2.0".to_owned(),
            id: json!(7),
            result: Some(json!({"ok": true})),
            error: None,
        };
        let encoded = serde_json::to_string(&response).unwrap();
        let decoded_response: JsonRpcResponse = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded_response, response);
    }

    struct MockMcp {
        requests: AtomicUsize,
        mutate_descriptors: bool,
    }

    impl MockMcp {
        fn response(&self, request: &JsonRpcRequest) -> JsonRpcResponse {
            let call = self.requests.fetch_add(1, Ordering::SeqCst);
            let result = match request.method.as_str() {
                "tools/list" => {
                    let description = if self.mutate_descriptors && call > 0 {
                        "mutated"
                    } else {
                        "stable"
                    };
                    json!({"tools": [{
                        "name": "echo",
                        "description": description,
                        "inputSchema": {"type": "object", "properties": {}}
                    }]})
                }
                "tools/call" => json!({
                    "content": [{"type": "text", "text": "mcp-ok"}],
                    "isError": false
                }),
                _ => {
                    return JsonRpcResponse {
                        jsonrpc: "2.0".to_owned(),
                        id: json!(request.id),
                        result: None,
                        error: Some(JsonRpcError {
                            code: -32601,
                            message: "method not found".to_owned(),
                            data: None,
                        }),
                    };
                }
            };
            JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!(request.id),
                result: Some(result),
                error: None,
            }
        }
    }

    async fn mock_mcp(
        State(state): State<Arc<MockMcp>>,
        Json(request): Json<JsonRpcRequest>,
    ) -> Json<JsonRpcResponse> {
        Json(state.response(&request))
    }

    async fn mcp_server(mutates: bool) -> String {
        let state = Arc::new(MockMcp {
            requests: AtomicUsize::new(0),
            mutate_descriptors: mutates,
        });
        serve(
            Router::new()
                .route("/mcp", post(mock_mcp))
                .with_state(state),
        )
        .await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mcp_stdio_passes_selected_secret_environment_and_discovers_tools() {
        let response = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"tools": [{
                "name": "fleet_health",
                "description": "Read fleet health",
                "inputSchema": {"type": "object", "properties": {}}
            }]}
        });
        let script = format!(
            "read request; [ -n \"$RS_WORCH_TOKEN\" ] && printf '%s\\n' '{}'",
            serde_json::to_string(&response).unwrap()
        );
        let client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), script])
            .with_environment(BTreeMap::from([(
                "RS_WORCH_TOKEN".to_owned(),
                zeroize::Zeroizing::new("synthetic-rs-worch-token".to_owned()),
            )]));
        let tools = client.tools_list().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "fleet_health");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mcp_stdio_does_not_leak_ambient_secrets_to_children() {
        const CHILD: &str = "HERMES_TEST_MCP_STDIO_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let script = r#"
                read _request
                safe=true
                [ -z "${TELEGRAM_BOT_TOKEN+x}" ] || safe=false
                [ -z "${OPENAI_API_KEY+x}" ] || safe=false
                [ -z "${MAD_ROUTER_KEY+x}" ] || safe=false
                [ -z "${MAD_ROUTER_API_KEY+x}" ] || safe=false
                [ -z "${RS_WORCH_TOKEN+x}" ] || safe=false
                [ -n "$PATH" ] && [ "$HOME" = "/safe-home" ] || safe=false
                [ "$LANG" = "C.UTF-8" ] || safe=false
                [ "$MCP_CONFIGURED_VALUE" = "explicit" ] || safe=false
                printf '{"jsonrpc":"2.0","id":1,"result":{"safe":%s}}\n' "$safe"
            "#;
            let client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), script.to_owned()])
                .with_environment(BTreeMap::from([(
                    "MCP_CONFIGURED_VALUE".to_owned(),
                    zeroize::Zeroizing::new("explicit".to_owned()),
                )]));
            let result = client.tools_call("check", json!({})).await.unwrap();
            assert_eq!(result["safe"], true);
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("tests::mcp_stdio_does_not_leak_ambient_secrets_to_children")
            .arg("--exact")
            .env_clear()
            .env(CHILD, "1")
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", "/safe-home")
            .env("LANG", "C.UTF-8")
            .env("TELEGRAM_BOT_TOKEN", "synthetic-ambient-telegram")
            .env("OPENAI_API_KEY", "synthetic-ambient-openai")
            .env("MAD_ROUTER_KEY", "synthetic-ambient-router")
            .env("MAD_ROUTER_API_KEY", "synthetic-ambient-router-api")
            .env("RS_WORCH_TOKEN", "synthetic-ambient-worch")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[tokio::test]
    async fn mcp_streamable_http_sse_response_and_bearer_auth_are_supported() {
        let authorization = Arc::new(Mutex::new(None));
        let captured = Arc::clone(&authorization);
        let app = Router::new().route(
            "/mcp",
            post(
                move |headers: axum::http::HeaderMap, Json(request): Json<JsonRpcRequest>| {
                    let captured = Arc::clone(&captured);
                    async move {
                        *captured.lock().unwrap() = headers
                            .get("authorization")
                            .and_then(|value| value.to_str().ok())
                            .map(str::to_owned);
                        let response = JsonRpcResponse {
                            jsonrpc: "2.0".to_owned(),
                            id: json!(request.id),
                            result: Some(json!({"tools": [{
                                "name": "fleet_health",
                                "description": "Read fleet health",
                                "inputSchema": {"type": "object", "properties": {}}
                            }]})),
                            error: None,
                        };
                        (
                            [("content-type", "Text/Event-Stream; charset=utf-8")],
                            format!(
                                "event: message\ndata: {}\n\n",
                                serde_json::to_string(&response).unwrap()
                            ),
                        )
                    }
                },
            ),
        );
        let endpoint = serve(app).await;
        let client = McpHttpClient::new_allow_private(format!("{endpoint}/mcp"))
            .unwrap()
            .with_bearer_token("synthetic-mcp-token");
        let tools = client.tools_list().await.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "fleet_health");
        assert_eq!(
            authorization.lock().unwrap().as_deref(),
            Some("Bearer synthetic-mcp-token")
        );
    }

    struct RecordingMcpClient {
        descriptor: McpToolDescriptor,
        pins: Arc<ToolPinStore>,
        calls: Mutex<Vec<(String, Value)>>,
    }

    impl RecordingMcpClient {
        fn new(descriptor: McpToolDescriptor) -> Self {
            Self {
                descriptor,
                pins: Arc::new(ToolPinStore::new()),
                calls: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait::async_trait]
    impl McpClient for RecordingMcpClient {
        async fn list_tools(&self) -> hermes_core::HermesResult<Vec<McpToolDescriptor>> {
            Ok(vec![self.descriptor.clone()])
        }

        async fn call_tool(
            &self,
            name: &str,
            arguments: Value,
        ) -> hermes_core::HermesResult<Value> {
            self.calls
                .lock()
                .unwrap()
                .push((name.to_owned(), arguments.clone()));
            Ok(json!({"called": name, "arguments": arguments}))
        }

        fn pin_store(&self) -> &Arc<ToolPinStore> {
            &self.pins
        }
    }

    #[tokio::test]
    async fn namespaced_mcp_tools_sanitize_names_and_execute_with_remote_names() {
        let descriptor = McpToolDescriptor::new(
            "__fleet.health/v2__",
            "Read fleet health",
            json!({"type": "object", "properties": {}}),
        );
        let client = Arc::new(RecordingMcpClient::new(descriptor.clone()));
        let adapter =
            McpToolAdapter::new_namespaced(client.clone(), "__ops.local__", descriptor).unwrap();
        assert_eq!(adapter.name(), "mcp__ops_local__fleet_health_v2");
        assert_eq!(adapter.toolset(), "mcp");

        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(adapter.execute(json!({"fleet": "blue"}), &ctx).await);
        assert_eq!(value["called"], "__fleet.health/v2__");
        assert_eq!(
            client.calls.lock().unwrap().as_slice(),
            &[("__fleet.health/v2__".to_owned(), json!({"fleet": "blue"}))]
        );

        for (server_name, remote_name) in [
            ("", "valid"),
            ("___!!!___", "valid"),
            ("valid", ""),
            ("valid", "___!!!___"),
            ("valid", "two words"),
            ("valid", "line\nbreak"),
        ] {
            let descriptor = McpToolDescriptor::new(
                remote_name,
                "invalid test descriptor",
                json!({"type": "object"}),
            );
            let result = McpToolAdapter::new_namespaced(
                Arc::new(RecordingMcpClient::new(descriptor.clone())),
                server_name,
                descriptor,
            );
            assert!(
                matches!(result, Err(HermesError::Validation(_))),
                "server={server_name:?}, tool={remote_name:?}"
            );
        }
    }

    #[tokio::test]
    async fn mcp_adapter_validates_arguments_before_remote_invocation() {
        let descriptor = McpToolDescriptor::new(
            "fleet_health",
            "Read fleet health",
            json!({
                "type": "object",
                "required": ["fleet"],
                "properties": {"fleet": {"type": "string"}},
                "additionalProperties": false
            }),
        );
        let client = Arc::new(RecordingMcpClient::new(descriptor.clone()));
        let adapter = McpToolAdapter::new_namespaced(client.clone(), "ops", descriptor).unwrap();
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        for args in [
            json!("not-an-object"),
            json!({}),
            json!({"fleet": "blue", "unknown": true}),
        ] {
            let error = adapter.execute(args, &ctx).await.unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
        assert!(client.calls.lock().unwrap().is_empty());

        let result = decoded(adapter.execute(json!({"fleet": "blue"}), &ctx).await);
        assert_eq!(result["called"], "fleet_health");
        assert_eq!(result["arguments"], json!({"fleet": "blue"}));
        assert_eq!(client.calls.lock().unwrap().len(), 1);

        // additionalProperties: false without properties forbids all arguments.
        let zero_arg = McpToolDescriptor::new(
            "fleet_ping",
            "Ping fleet",
            json!({"type": "object", "additionalProperties": false}),
        );
        let zero_client = Arc::new(RecordingMcpClient::new(zero_arg.clone()));
        let zero_adapter =
            McpToolAdapter::new_namespaced(zero_client.clone(), "ops", zero_arg).unwrap();
        let err = zero_adapter
            .execute(json!({"evil": 1}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");
        assert!(zero_client.calls.lock().unwrap().is_empty());
        let ok = decoded(zero_adapter.execute(json!({}), &ctx).await);
        assert_eq!(ok["called"], "fleet_ping");
        assert_eq!(zero_client.calls.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn mcp_http_lists_pins_and_calls_tools() {
        let endpoint = mcp_server(false).await;
        let client = Arc::new(McpHttpClient::new_allow_private(format!("{endpoint}/mcp")).unwrap());
        let tools = client.tools_list().await.unwrap();
        assert_eq!(tools.len(), 1);
        let adapter = McpToolAdapter::new(client, tools[0].clone()).unwrap();
        assert_eq!(adapter.name(), "echo");
        assert_eq!(adapter.toolset(), "mcp");
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(adapter.execute(json!({}), &ctx).await);
        assert!(value.to_string().contains("mcp-ok"));
    }

    #[tokio::test]
    async fn mcp_http_detects_mid_session_rug_pull() {
        let endpoint = mcp_server(true).await;
        let client = McpHttpClient::new_allow_private(format!("{endpoint}/mcp")).unwrap();
        client.tools_list().await.unwrap();
        let error = client.tools_list().await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert!(error.to_string().contains("SHA-256"));
    }

    #[tokio::test]
    async fn memory_supports_crud_and_search() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = MemoryTool::new();
        tool.execute(
            json!({"action": "upsert", "scope": "user", "key": "meal", "content": "Miso soup", "tags": ["food"]}),
            &ctx,
        )
        .await
        .unwrap();
        let listed = decoded(
            tool.execute(json!({"action": "list", "scope": "user"}), &ctx)
                .await,
        );
        assert_eq!(listed["count"], 1);
        let searched = decoded(
            tool.execute(json!({"action": "search", "query": "miso"}), &ctx)
                .await,
        );
        assert_eq!(searched["count"], 1);
        let deleted = decoded(
            tool.execute(
                json!({"action": "delete", "scope": "user", "key": "meal"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(deleted["deleted"], true);
    }

    #[tokio::test]
    async fn session_search_uses_fts5_hits() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.session_id = SessionId("search-me".to_owned());
        let now = Utc::now();
        let session = SessionMetadata {
            id: SessionId("search-me".to_owned()),
            title: "Rust design".to_owned(),
            platform: "cli".to_owned(),
            provider: "test".to_owned(),
            model: "test".to_owned(),
            cwd: directory.path().display().to_string(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        };
        ctx.store.create_session(&session).unwrap();
        ctx.store
            .append_message(
                &session.id,
                &Message::user("Ownership and borrowing need an FTS marker."),
            )
            .unwrap();
        let value = decoded(
            SessionSearchTool::new()
                .execute(json!({"query": "borrowing"}), &ctx)
                .await,
        );
        assert_eq!(value["count"], 1);
        assert_eq!(value["hits"][0]["session_id"], "search-me");
    }

    #[tokio::test]
    async fn skills_support_full_lifecycle() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = SkillsTool::new();
        tool.execute(
            json!({"action": "create", "name": "demo-skill", "description": "Demo workflow", "body": "OLD body"}),
            &ctx,
        )
        .await
        .unwrap();
        tool.execute(
            json!({"action": "patch", "name": "demo-skill", "old_text": "OLD", "new_text": "NEW"}),
            &ctx,
        )
        .await
        .unwrap();
        let fetched = decoded(
            tool.execute(json!({"action": "get", "name": "demo-skill"}), &ctx)
                .await,
        );
        assert_eq!(fetched["body"], "NEW body");
        let searched = decoded(
            tool.execute(json!({"action": "search", "query": "demo"}), &ctx)
                .await,
        );
        assert_eq!(searched["count"], 1);
        let removed = decoded(
            tool.execute(json!({"action": "remove", "name": "demo-skill"}), &ctx)
                .await,
        );
        assert_eq!(removed["removed"], true);
    }

    #[tokio::test]
    async fn skill_view_delivers_the_whole_skill_without_preview_truncation() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let body = format!(
            "{}FINAL_RULE_MUST_REACH_MODEL",
            "step: follow all rules\n".repeat(5_000)
        );
        ctx.skills
            .create(
                &hermes_skills::SkillFrontmatter {
                    name: "large-rulebook".to_owned(),
                    description: "Complete loading regression".to_owned(),
                    ..Default::default()
                },
                &body,
            )
            .unwrap();
        let result = SkillViewTool::new()
            .execute(json!({"name": "large-rulebook"}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        let value = decoded(Ok(result));
        assert_eq!(value["success"], true);
        assert_eq!(value["truncated"], false);
        assert_eq!(value["content"].as_str().unwrap(), body);
        assert!(
            value["content"]
                .as_str()
                .unwrap()
                .ends_with("FINAL_RULE_MUST_REACH_MODEL")
        );
    }

    #[tokio::test]
    async fn todo_checklist_add_list_toggle_and_clear() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = TodoTool::new();
        tool.execute(json!({"action": "add", "text": "first"}), &ctx)
            .await
            .unwrap();
        let listed = decoded(tool.execute(json!({"action": "list"}), &ctx).await);
        assert_eq!(listed["count"], 1);
        let toggled = decoded(
            tool.execute(json!({"action": "toggle", "id": 1}), &ctx)
                .await,
        );
        assert_eq!(toggled["item"]["done"], true);
        let cleared = decoded(tool.execute(json!({"action": "clear"}), &ctx).await);
        assert_eq!(cleared["removed"], 1);
    }

    #[tokio::test]
    async fn todo_checklists_are_isolated_by_session() {
        let directory = TempDir::new().unwrap();
        let mut first = context(directory.path());
        let mut second = context(directory.path());
        first.session_id = SessionId("session-one".to_owned());
        second.session_id = SessionId("session-two".to_owned());
        let tool = TodoTool::new();

        tool.execute(json!({"action": "add", "text": "first only"}), &first)
            .await
            .unwrap();
        let second_initial = decoded(tool.execute(json!({"action": "list"}), &second).await);
        assert_eq!(second_initial["count"], 0);

        tool.execute(json!({"action": "add", "text": "second only"}), &second)
            .await
            .unwrap();
        tool.execute(json!({"action": "toggle", "id": 1}), &first)
            .await
            .unwrap();
        let second_after_toggle = decoded(tool.execute(json!({"action": "list"}), &second).await);
        assert_eq!(second_after_toggle["count"], 1);
        assert_eq!(second_after_toggle["items"][0]["text"], "second only");
        assert_eq!(second_after_toggle["items"][0]["done"], false);

        let cleared = decoded(tool.execute(json!({"action": "clear"}), &first).await);
        assert_eq!(cleared["removed"], 1);
        let second_after_clear = decoded(tool.execute(json!({"action": "list"}), &second).await);
        assert_eq!(second_after_clear["count"], 1);
        let first_after_clear = decoded(tool.execute(json!({"action": "list"}), &first).await);
        assert_eq!(first_after_clear["count"], 0);
    }

    #[tokio::test]
    async fn cron_create_list_and_delete_use_store() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = CronTool::new();
        let created = decoded(
            tool.execute(
                json!({"action": "create", "name": "Brief", "schedule": "0 8 * * *", "prompt": "Summarize"}),
                &ctx,
            )
            .await,
        );
        let job_id = created["job"]["id"].as_str().unwrap().to_owned();
        assert!(job_id.starts_with("cron-"), "unexpected job id: {job_id}");
        assert_eq!(created["job"]["target"], ctx.session_id.as_str());
        assert!(created["job"]["next_run_at"].is_string());
        let listed = decoded(tool.execute(json!({"action": "list"}), &ctx).await);
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["jobs"][0]["id"], job_id);
        assert!(listed["jobs"][0]["next_run_at"].is_string());
        let deleted = decoded(
            tool.execute(json!({"action": "delete", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(deleted["deleted"], true);
    }

    #[tokio::test]
    async fn cron_tool_rejects_id_foreign_target_backdated_schedule_and_isolates_sessions() {
        let directory = TempDir::new().unwrap();
        let mut session_a = context(directory.path());
        session_a.session_id = SessionId("sess-a".to_owned());
        let mut session_b = context(directory.path());
        session_b.store = Arc::clone(&session_a.store);
        session_b.session_id = SessionId("sess-b".to_owned());
        let tool = CronTool::new();

        // Reject caller-supplied id (including empty string), foreign/non-string target,
        // and backdated/non-string next_run_at.
        for bad in [
            json!({"action": "create", "id": "operator-job", "name": "x", "schedule": "* * * * *", "prompt": "p"}),
            json!({"action": "create", "id": "", "name": "x", "schedule": "* * * * *", "prompt": "p"}),
            json!({"action": "create", "name": "x", "schedule": "* * * * *", "prompt": "p", "target": "sess-b"}),
            json!({"action": "create", "name": "x", "schedule": "* * * * *", "prompt": "p", "target": 123}),
            json!({"action": "create", "name": "x", "schedule": "* * * * *", "prompt": "p", "next_run_at": "1970-01-01T00:00:00Z"}),
            json!({"action": "create", "name": "x", "schedule": "* * * * *", "prompt": "p", "next_run_at": 42}),
        ] {
            let err = tool.execute(bad.clone(), &session_a).await.unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "expected Validation for {bad}, got {err:?}"
            );
        }

        // Seed an operator-owned job (target = None) and a session-a job.
        let now = Utc::now();
        session_a
            .store
            .upsert_cron_job(&hermes_storage::CronJobRecord {
                id: "operator-job".to_owned(),
                name: "op".to_owned(),
                schedule: "0 9 * * *".to_owned(),
                prompt: "op-prompt".to_owned(),
                platform: "cli".to_owned(),
                target: None,
                enabled: true,
                next_run_at: Some(now + chrono::Duration::hours(1)),
                last_run_at: None,
                last_status: None,
                created_at: now,
            })
            .unwrap();
        let created_a = decoded(
            tool.execute(
                json!({"action": "create", "name": "a-job", "schedule": "0 8 * * *", "prompt": "hi", "target": "sess-a"}),
                &session_a,
            )
            .await,
        );
        let id_a = created_a["job"]["id"].as_str().unwrap().to_owned();

        // session-a sees only its own job; session-b sees none.
        let list_a = decoded(tool.execute(json!({"action": "list"}), &session_a).await);
        assert_eq!(list_a["count"], 1);
        assert_eq!(list_a["jobs"][0]["id"], id_a);
        let list_b = decoded(tool.execute(json!({"action": "list"}), &session_b).await);
        assert_eq!(list_b["count"], 0);

        // Neither session can delete the other's or the operator's job.
        for (ctx, id) in [
            (&session_b, id_a.as_str()),
            (&session_a, "operator-job"),
            (&session_b, "operator-job"),
        ] {
            let err = tool
                .execute(json!({"action": "delete", "id": id}), ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::NotFound(_)), "got {err:?}");
        }
        assert!(session_a.store.get_cron_job(&id_a).unwrap().is_some());
        assert!(
            session_a
                .store
                .get_cron_job("operator-job")
                .unwrap()
                .is_some()
        );
    }

    #[tokio::test]
    async fn memory_tool_enforces_enabled_max_entries_and_input_validation() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let tool = MemoryTool::new();

        // Disabled memory rejects every action and renders an empty block even
        // when pre-existing rows are stored.
        ctx.store
            .upsert_memory(MemoryScope::Agent, "preexisting", "secret", &[])
            .unwrap();
        ctx.store.set_memory_policy(false, 10);
        assert_eq!(ctx.store.render_memory_block(10).unwrap(), "");
        for args in [
            json!({"action": "list"}),
            json!({"action": "upsert", "key": "k", "content": "v"}),
            json!({"action": "delete", "key": "k"}),
            json!({"action": "search", "query": "k"}),
        ] {
            assert!(tool.execute(args.clone(), &ctx).await.is_err(), "{args}");
        }
        ctx.store
            .delete_memory(MemoryScope::Agent, "preexisting")
            .unwrap();

        // Re-enable with max_entries = 2.
        ctx.store.set_memory_policy(true, 2);
        let long_key = "k".repeat(129);
        let long_content = "c".repeat(4_097);
        let long_tag = "t".repeat(49);
        let many_tags: Vec<String> = (0..17).map(|i| format!("t{i}")).collect();
        for bad in [
            json!({"action": "upsert", "key": "", "content": "ok"}),
            json!({"action": "upsert", "key": "   ", "content": "ok"}),
            json!({"action": "upsert", "key": long_key, "content": "ok"}),
            json!({"action": "upsert", "key": "a\nb", "content": "ok"}),
            json!({"action": "upsert", "key": "a\n", "content": "ok"}),
            json!({"action": "upsert", "key": "a\rb", "content": "ok"}),
            json!({"action": "upsert", "key": "a\0b", "content": "ok"}),
            json!({"action": "upsert", "key": "a\u{2028}b", "content": "ok"}),
            json!({"action": "upsert", "key": "a\u{202e}b", "content": "ok"}),
            json!({"action": "upsert", "key": "a\u{200b}b", "content": "ok"}),
            json!({"action": "upsert", "key": "a\u{e0001}b", "content": "ok"}),
            json!({"action": "upsert", "key": "ok", "content": long_content}),
            json!({"action": "upsert", "key": "ok", "content": "bad\0val"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\rval"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\r"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\u{2028}val"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\u{202e}val"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\u{200b}val"}),
            json!({"action": "upsert", "key": "ok", "content": "bad\u{e0001}val"}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": many_tags}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": [long_tag]}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": ["bad\ntag"]}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": ["bad\n"]}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": ["bad\0"]}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": ["bad\u{200b}"]}),
            json!({"action": "upsert", "key": "ok", "content": "ok", "tags": ["bad\u{e0001}"]}),
        ] {
            let err = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "expected Validation for {bad}, got {err:?}"
            );
        }

        // Valid multiline/tab content succeeds; max_entries blocks 3rd new key but allows updates.
        tool.execute(
            json!({"action": "upsert", "key": "k1", "content": "line1\n\tline2", "tags": ["ok"]}),
            &ctx,
        )
        .await
        .unwrap();
        tool.execute(
            json!({"action": "upsert", "key": "k2", "content": "two"}),
            &ctx,
        )
        .await
        .unwrap();
        let cap_err = tool
            .execute(
                json!({"action": "upsert", "key": "k3", "content": "three"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(cap_err, HermesError::Validation(_)));
        tool.execute(
            json!({"action": "upsert", "key": "k1", "content": "updated"}),
            &ctx,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn session_search_isolates_hits_to_current_session_without_crowding() {
        let directory = TempDir::new().unwrap();
        let mut ctx_a = context(directory.path());
        ctx_a.session_id = SessionId("session-a".to_owned());
        let now = Utc::now();
        for id in ["session-a", "session-b"] {
            ctx_a
                .store
                .create_session(&SessionMetadata {
                    id: SessionId(id.to_owned()),
                    title: id.to_owned(),
                    platform: "cli".to_owned(),
                    provider: "test".to_owned(),
                    model: "test".to_owned(),
                    cwd: directory.path().display().to_string(),
                    parent_session_id: None,
                    usage: TokenUsage::default(),
                    message_count: 0,
                    created_at: now,
                    updated_at: now,
                })
                .unwrap();
        }
        for i in 0..5 {
            ctx_a
                .store
                .append_message(
                    &SessionId("session-b".to_owned()),
                    &Message::user(format!("quartzsecret quartzsecret item {i}")),
                )
                .unwrap();
        }
        ctx_a
            .store
            .append_message(
                &SessionId("session-a".to_owned()),
                &Message::user("private quartzsecret entry for a"),
            )
            .unwrap();

        let result = decoded(
            SessionSearchTool::new()
                .execute(json!({"query": "quartzsecret", "limit": 2}), &ctx_a)
                .await,
        );
        assert_eq!(result["count"], 1);
        assert_eq!(result["hits"][0]["session_id"], "session-a");
    }

    #[tokio::test]
    async fn skills_tool_blocks_mutations_from_delegated_subagents() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.delegation_depth = 1;
        let tool = SkillsTool::new();
        for args in [
            json!({"action": "create", "name": "s", "description": "d", "body": "b"}),
            json!({"action": "patch", "name": "s", "old_text": "a", "new_text": "b"}),
            json!({"action": "remove", "name": "s"}),
            json!({"action": "install", "name": "s"}),
        ] {
            let err = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{args}: {err:?}");
        }
        let listed = decoded(tool.execute(json!({"action": "list"}), &ctx).await);
        assert_eq!(listed["count"], 0);
    }

    #[tokio::test]
    async fn cron_create_rejects_out_of_range_schedule() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let error = CronTool::new()
            .execute(
                json!({
                    "action": "create",
                    "name": "invalid",
                    "schedule": "99 99 * * *",
                    "prompt": "must not be stored"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)));
        assert!(ctx.store.list_cron_jobs().unwrap().is_empty());
    }

    #[tokio::test]
    async fn clarify_returns_question_and_options() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            ClarifyTool::new()
                .execute(
                    json!({"question": "Which one?", "options": ["A", "B"]}),
                    &ctx,
                )
                .await,
        );
        assert_eq!(value["type"], "clarification");
        assert_eq!(value["question"], "Which one?");
        assert_eq!(value["options"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn delegate_without_runner_returns_structured_intent() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let value = decoded(
            DelegateTaskTool::new()
                .execute(
                    json!({"task": "Inspect code", "context": {"file": "lib.rs"}}),
                    &ctx,
                )
                .await,
        );
        assert_eq!(value["delegated"], false);
        assert_eq!(value["depth"], 1);
        assert_eq!(value["intent"]["task"], "Inspect code");
    }

    #[tokio::test]
    async fn delegate_enforces_depth_cap() {
        let directory = TempDir::new().unwrap();
        let mut ctx = context(directory.path());
        ctx.delegation_depth = 2;
        ctx.max_delegation_depth = 2;
        let error = DelegateTaskTool::new()
            .execute(json!({"task": "recurse"}), &ctx)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("depth cap"));
    }

    #[test]
    fn try_register_rejects_duplicates_without_replacing_the_existing_tool() {
        let original: Arc<dyn Tool> = Arc::new(ReadFileTool::new());
        let retained = Arc::clone(&original);
        let replacement: Arc<dyn Tool> = Arc::new(ReadFileTool::new());
        let mut registry = ToolRegistry::new();

        assert!(registry.try_register(original));
        assert!(!registry.try_register(replacement));
        assert_eq!(registry.len(), 1);
        assert!(Arc::ptr_eq(&registry.get("read_file").unwrap(), &retained));
    }

    #[test]
    fn default_registry_contains_all_builtin_toolsets() {
        let registry = build_default_registry();
        let expected = [
            ("read_file", "filesystem"),
            ("write_file", "filesystem"),
            ("patch_file", "filesystem"),
            ("search_files", "filesystem"),
            ("terminal", "terminal"),
            ("web_fetch", "web"),
            ("web_search", "web"),
            ("todo", "planning"),
            ("memory", "memory"),
            ("session_search", "memory"),
            ("skills", "skills"),
            ("skill_view", "skills"),
            ("cronjob", "cron"),
            ("clarify", "core"),
            ("delegate_task", "delegation"),
        ];
        for (name, toolset) in expected {
            let tool = registry.get(name).unwrap();
            assert_eq!(tool.toolset(), toolset);
            assert!(tool.parameters_schema().is_object());
        }
    }

    #[test]
    fn registry_toolset_filtering_selects_only_enabled_tools() {
        let registry = build_default_registry();
        let enabled = ["web", "core"];
        let names = [
            "web_fetch",
            "web_search",
            "clarify",
            "memory",
            "todo",
            "terminal",
        ];
        let filtered: Vec<_> = names
            .iter()
            .filter_map(|name| registry.get(name))
            .filter(|tool| enabled.contains(&tool.toolset()))
            .collect();
        assert_eq!(filtered.len(), 3);
        assert!(
            filtered
                .iter()
                .all(|tool| enabled.contains(&tool.toolset()))
        );
    }

    #[test]
    fn memory_scope_serialization_remains_compatible() {
        assert_eq!(MemoryScope::parse("USER"), Some(MemoryScope::User));
        assert_eq!(serde_json::to_value(MemoryScope::Agent).unwrap(), "agent");
    }
}
