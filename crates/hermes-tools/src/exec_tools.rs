//! Guarded foreground and background terminal execution tool.
//!
//! `terminal` exposes one model-facing action selector over the workspace's
//! [`hermes_terminal::TerminalBackend`] and
//! [`hermes_terminal::BackgroundProcessRegistry`]. Working directories are
//! confined through the session path policy before any command is launched.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{HermesError, HermesResult, TerminalBackendKind};
use hermes_security::{is_dangerous_env_key, validate_env_entry};
use hermes_terminal::{ExecOutput, ExecRequest, MAX_TIMEOUT_SECS, PinnedCwd};
use serde_json::{Value, json};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

const HARD_MAX_OUTPUT_BYTES: usize = 1_048_576;

/// Execute commands in the foreground or manage background processes.
#[derive(Debug, Clone, Copy, Default)]
pub struct TerminalTool;

impl TerminalTool {
    /// Create a `terminal` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for TerminalTool {
    fn name(&self) -> &str {
        "terminal"
    }

    fn description(&self) -> &str {
        "Run a shell command in the workspace, or start, list, and kill managed background processes."
    }

    fn toolset(&self) -> &str {
        "terminal"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run", "bg_start", "bg_list", "bg_kill"],
                    "default": "run",
                    "description": "Foreground run or background process operation."
                },
                "command": {
                    "type": "string",
                    "description": "Shell command for 'run' and 'bg_start'."
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional workspace-confined working directory."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional per-command timeout in seconds."
                },
                "env": {
                    "type": "object",
                    "additionalProperties": { "type": "string" },
                    "description": "Additional environment variables for the child process."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional per-command combined stdout+stderr capture bound, clamped to the configured limit and at most 1 MiB."
                },
                "id": {
                    "type": "string",
                    "description": "Background process identifier for 'bg_kill'."
                }
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = optional_string(&args, "action", "run")?;
        if matches!(action.as_str(), "bg_start" | "bg_list" | "bg_kill")
            && ctx.terminal.kind() != TerminalBackendKind::Local
        {
            return Err(HermesError::Security(
                "background processes are only supported on the local terminal backend; remote isolation backends cannot manage local host processes".to_owned(),
            ));
        }
        match action.as_str() {
            "run" => run_foreground(&args, ctx).await,
            "bg_start" => start_background(&args, ctx),
            "bg_list" => {
                reject_unused_execution_arguments(&args, "bg_list")?;
                list_background(ctx)
            }
            "bg_kill" => {
                reject_unused_execution_arguments(&args, "bg_kill")?;
                kill_background(&args, ctx)
            }
            other => Err(ToolError::InvalidArguments(format!(
                "unknown terminal action '{other}'; expected run, bg_start, bg_list, or bg_kill"
            ))
            .into()),
        }
    }
}

/// Reject command/environment arguments that have no meaning for job management.
fn reject_unused_execution_arguments(args: &Value, action: &str) -> HermesResult<()> {
    for key in ["command", "env"] {
        if args.get(key).is_some_and(|value| !value.is_null()) {
            return Err(ToolError::InvalidArguments(format!(
                "'{key}' is not valid for terminal action '{action}'"
            ))
            .into());
        }
    }
    Ok(())
}

/// Effective per-request timeout and combined output bounds for one invocation.
#[derive(Debug, Clone, Copy)]
struct RequestLimits {
    max_timeout_secs: u64,
    max_output_bytes: usize,
}

/// Execute one command through the configured foreground terminal backend.
async fn run_foreground(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let limits = RequestLimits {
        max_timeout_secs: ctx.terminal.max_timeout_secs().clamp(1, MAX_TIMEOUT_SECS),
        max_output_bytes: ctx
            .terminal
            .max_output_bytes()
            .map_or(HARD_MAX_OUTPUT_BYTES, |limit| {
                limit.min(HARD_MAX_OUTPUT_BYTES)
            }),
    };
    let request = build_request(args, ctx, limits)?;
    if ctx.terminal.kind() != TerminalBackendKind::Local && !request.env.is_empty() {
        return Err(HermesError::Security(
            "custom environment variables are only supported on the local terminal backend; refusing to pass them to a host CLI wrapper".to_owned(),
        ));
    }
    let output = ctx.terminal.execute(&request).await?;
    let rendered = render_exec_output(&output);
    Ok(ToolResult {
        output: rendered,
        is_error: output.exit_code != 0 || output.timed_out,
        metadata: json!({
            "action": "run",
            "exit_code": output.exit_code,
            "duration_ms": output.duration_ms,
            "truncated": output.truncated,
            "timed_out": output.timed_out
        }),
    })
}

/// Spawn a managed background process and return its identifier.
fn start_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let terminal_output_cap = ctx
        .terminal
        .max_output_bytes()
        .map_or(HARD_MAX_OUTPUT_BYTES, |limit| {
            limit.min(HARD_MAX_OUTPUT_BYTES)
        });
    let limits = RequestLimits {
        max_timeout_secs: ctx
            .bg_processes
            .default_timeout_secs()
            .clamp(1, MAX_TIMEOUT_SECS),
        max_output_bytes: ctx
            .bg_processes
            .default_max_output_bytes()
            .min(terminal_output_cap),
    };
    let request = build_request(args, ctx, limits)?;
    let id = ctx
        .bg_processes
        .spawn_for_session(request, ctx.session_id.as_str())?;
    Ok(ToolResult {
        output: format!("started background process {id}"),
        is_error: false,
        metadata: json!({
            "action": "bg_start",
            "id": id
        }),
    })
}

/// List the caller's managed background process snapshots as pretty-printed JSON.
fn list_background(ctx: &ToolContext) -> HermesResult<ToolResult> {
    let processes = ctx.bg_processes.list_for_session(ctx.session_id.as_str());
    let count = processes.len();
    let output = serde_json::to_string_pretty(&processes)?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: json!({
            "action": "bg_list",
            "count": count
        }),
    })
}

/// Request termination of a managed background process.
fn kill_background(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let id = required_string_or_alias(args, "id", "process_id")?;
    let killed = ctx
        .bg_processes
        .kill_for_session(&id, ctx.session_id.as_str())?;
    let output = if killed {
        format!("killed background process {id}")
    } else {
        format!("background process '{id}' was not running or was not found")
    };
    Ok(ToolResult {
        output,
        is_error: !killed,
        metadata: json!({
            "action": "bg_kill",
            "id": id,
            "killed": killed
        }),
    })
}

/// Build a normalized terminal request from model arguments.
fn build_request(
    args: &Value,
    ctx: &ToolContext,
    limits: RequestLimits,
) -> HermesResult<ExecRequest> {
    let command = required_string(args, "command")?;
    if command.trim().is_empty() {
        return Err(ToolError::InvalidArguments("'command' must not be empty".to_owned()).into());
    }
    let (cwd, cwd_fd) = resolve_cwd(args, ctx)?;
    let raw_timeout_secs = optional_u64(args, "timeout_secs")?;
    if raw_timeout_secs == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'timeout_secs' must be greater than zero".to_owned(),
        )
        .into());
    }
    let timeout_cap = limits.max_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
    let timeout_secs =
        Some(raw_timeout_secs.map_or(timeout_cap, |value| value.clamp(1, timeout_cap)));
    let raw_max_output_bytes = optional_usize(args, "max_output_bytes")?;
    if raw_max_output_bytes == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'max_output_bytes' must be greater than zero".to_owned(),
        )
        .into());
    }
    let max_output_bytes = Some(
        raw_max_output_bytes.map_or(limits.max_output_bytes, |value| {
            value.min(limits.max_output_bytes)
        }),
    );
    Ok(ExecRequest {
        command,
        cwd,
        timeout_secs,
        env: parse_env(args)?,
        max_output_bytes,
        cwd_fd,
        secrets: Some(Arc::clone(&ctx.secrets)),
    })
}

/// Resolve and validate the command working directory.
///
/// Remote isolation backends never receive a host working directory (explicit
/// `cwd` arguments are rejected, and omitted `cwd` is dropped to `None`). On
/// Unix local backends, the directory is opened descriptor-relative via
/// [`hermes_security::PathPolicy::open_dir`] with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`
/// so a concurrent symlink swap before `spawn()` cannot escape the workspace.
fn resolve_cwd(
    args: &Value,
    ctx: &ToolContext,
) -> HermesResult<(Option<PathBuf>, Option<PinnedCwd>)> {
    let requested = optional_string(args, "cwd", "")?;
    let trimmed = requested.trim();
    if ctx.terminal.kind() != TerminalBackendKind::Local {
        if !trimmed.is_empty() {
            return Err(HermesError::Security(
                "custom working directories are only supported on the local terminal backend; refusing to apply a host path to a remote isolation backend".to_owned(),
            ));
        }
        return Ok((None, None));
    }
    #[cfg(unix)]
    {
        let target = if trimmed.is_empty() {
            Path::new(".")
        } else {
            Path::new(&requested)
        };
        let (dir_fd, resolved) = ctx.path_policy.open_dir(target).map_err(|error| {
            if matches!(
                &error,
                HermesError::Io(io_err) if io_err.kind() == std::io::ErrorKind::NotADirectory
            ) {
                ToolError::InvalidArguments(format!(
                    "terminal working directory is not a directory: {}",
                    target.display()
                ))
                .into()
            } else {
                error
            }
        })?;
        Ok((Some(resolved), Some(PinnedCwd::from_fd(dir_fd))))
    }
    #[cfg(not(unix))]
    {
        let cwd = if trimmed.is_empty() {
            ctx.path_policy.root().to_path_buf()
        } else {
            ctx.path_policy.check_read(Path::new(&requested))?
        };
        if !cwd.is_dir() {
            return Err(ToolError::InvalidArguments(format!(
                "terminal working directory is not a directory: {}",
                cwd.display()
            ))
            .into());
        }
        Ok((Some(cwd), None))
    }
}

/// Parse an optional string-to-string environment map.
fn parse_env(args: &Value) -> HermesResult<BTreeMap<String, String>> {
    let Some(value) = args.get("env") else {
        return Ok(BTreeMap::new());
    };
    let object = value.as_object().ok_or_else(|| {
        ToolError::InvalidArguments("'env' must be an object of string values".to_owned())
    })?;
    let mut env = BTreeMap::new();
    for (key, value) in object {
        let value = value.as_str().ok_or_else(|| {
            ToolError::InvalidArguments(format!("environment variable '{key}' must be a string"))
        })?;
        validate_env_entry(key, value).map_err(HermesError::Security)?;
        if is_dangerous_env_key(key) {
            return Err(HermesError::Security(format!(
                "environment variable '{key}' is forbidden because it can alter process loading or command execution"
            )));
        }
        env.insert(key.clone(), value.to_owned());
    }
    Ok(env)
}

/// Render stdout, stderr, and terminal-state markers without losing either
/// captured stream.
fn render_exec_output(output: &ExecOutput) -> String {
    let mut rendered = output.stdout.clone();
    if !output.stderr.is_empty() {
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str("[stderr]\n");
        rendered.push_str(&output.stderr);
    }
    if output.timed_out {
        append_marker(&mut rendered, "[command timed out]");
    } else if output.exit_code != 0 && rendered.trim().is_empty() {
        append_marker(&mut rendered, &format!("[exit code {}]", output.exit_code));
    }
    if output.truncated {
        append_marker(&mut rendered, "[output truncated]");
    }
    rendered
}

/// Append a marker line, preserving line separation.
fn append_marker(output: &mut String, marker: &str) {
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    output.push_str(marker);
}

/// Extract a required string field.
fn required_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))
}

/// Extract a required string field or its alias.
fn required_string_or_alias(args: &Value, key: &str, alias: &str) -> Result<String, ToolError> {
    if args.get(key).is_some() {
        required_string(args, key)
    } else {
        required_string(args, alias)
    }
}

/// Extract an optional string field, falling back to `default`.
fn optional_string(args: &Value, key: &str, default: &str) -> Result<String, ToolError> {
    match args.get(key) {
        None => Ok(default.to_owned()),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string"))),
    }
}

/// Extract an optional unsigned 64-bit integer field.
fn optional_u64(args: &Value, key: &str) -> Result<Option<u64>, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(None);
    }
    args.get(key)
        .and_then(Value::as_u64)
        .map(Some)
        .ok_or_else(|| {
            ToolError::InvalidArguments(format!("'{key}' must be a non-negative integer"))
        })
}

/// Extract an optional non-negative integer field that must fit `usize`.
fn optional_usize(args: &Value, key: &str) -> Result<Option<usize>, ToolError> {
    let Some(raw) = optional_u64(args, key)? else {
        return Ok(None);
    };
    usize::try_from(raw)
        .map(Some)
        .map_err(|_| ToolError::InvalidArguments(format!("'{key}' is too large for this platform")))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use hermes_core::{
        ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope,
        SessionId, TerminalBackendKind,
    };
    use hermes_security::{ApprovalEngine, PathPolicy};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{
        BackgroundProcessRegistry, ExecOutput, ExecRequest, LocalTerminal, TerminalBackend,
    };
    use serde_json::json;
    use tempfile::TempDir;

    use super::{HARD_MAX_OUTPUT_BYTES, TerminalTool};
    use crate::trait_def::{Tool, ToolContext};

    struct StubTerminal {
        kind: TerminalBackendKind,
        max_timeout: u64,
        max_output: Option<usize>,
        recorded: Mutex<Option<ExecRequest>>,
    }

    impl StubTerminal {
        fn new(kind: TerminalBackendKind, max_timeout: u64, max_output: Option<usize>) -> Self {
            Self {
                kind,
                max_timeout,
                max_output,
                recorded: Mutex::new(None),
            }
        }
    }

    #[async_trait::async_trait]
    impl TerminalBackend for StubTerminal {
        fn kind(&self) -> TerminalBackendKind {
            self.kind
        }

        fn max_timeout_secs(&self) -> u64 {
            self.max_timeout
        }

        fn max_output_bytes(&self) -> Option<usize> {
            self.max_output
        }

        async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
            *self.recorded.lock().unwrap() = Some(req.clone());
            Ok(ExecOutput {
                exit_code: 0,
                stdout: "ok".to_owned(),
                stderr: String::new(),
                truncated: false,
                timed_out: false,
                duration_ms: 0,
            })
        }
    }

    fn make_context(root: &Path, terminal: Arc<dyn TerminalBackend>) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        ToolContext {
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId::generate(),
            secrets: Arc::new(SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    #[tokio::test]
    async fn clamps_timeout_and_output_to_configured_backend_limits() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "timeout_secs": u64::MAX,
                    "max_output_bytes": 4_194_304
                }),
                &ctx,
            )
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(15));
        assert_eq!(req.max_output_bytes, Some(256));
        assert!(req.secrets.is_some());
        #[cfg(unix)]
        assert!(req.cwd_fd.is_some());

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "timeout_secs": 5,
                    "max_output_bytes": 64
                }),
                &ctx,
            )
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(5));
        assert_eq!(req.max_output_bytes, Some(64));

        // Zero values remain invalid even when clamped.
        assert!(
            TerminalTool::new()
                .execute(json!({"command": "echo hi", "timeout_secs": 0}), &ctx)
                .await
                .is_err()
        );
        assert!(
            TerminalTool::new()
                .execute(json!({"command": "echo hi", "max_output_bytes": 0}), &ctx)
                .await
                .is_err()
        );
        // Custom backend reporting an excessive ceiling is still capped at MAX_TIMEOUT_SECS.
        let unbounded = Arc::new(StubTerminal::new(
            TerminalBackendKind::Local,
            u64::MAX,
            None,
        ));
        let unbounded_ctx = make_context(dir.path(), unbounded.clone());
        TerminalTool::new()
            .execute(
                json!({"command": "echo hi", "timeout_secs": u64::MAX}),
                &unbounded_ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            unbounded
                .recorded
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .timeout_secs,
            Some(hermes_terminal::MAX_TIMEOUT_SECS)
        );
    }

    #[tokio::test]
    async fn omitted_bounds_default_to_configured_limits_and_respect_hard_caps() {
        let dir = TempDir::new().unwrap();
        let stub = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 15, Some(256)));
        let ctx = make_context(dir.path(), stub.clone());

        // Omitting both bounds resolves to the configured limits instead of
        // deferring to a possibly larger backend default.
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(15));
        assert_eq!(req.max_output_bytes, Some(256));

        // With limits.max_output_bytes == HARD_MAX_OUTPUT_BYTES, both omission
        // and an oversized request stay at the hard cap: never None, never above.
        let hard_capped = Arc::new(StubTerminal::new(TerminalBackendKind::Local, 20, None));
        let hard_capped_ctx = make_context(dir.path(), hard_capped.clone());
        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &hard_capped_ctx)
            .await
            .unwrap();
        let req = hard_capped.recorded.lock().unwrap().clone().unwrap();
        assert_eq!(req.timeout_secs, Some(20));
        assert_eq!(req.max_output_bytes, Some(HARD_MAX_OUTPUT_BYTES));

        TerminalTool::new()
            .execute(
                json!({
                    "command": "echo hi",
                    "max_output_bytes": HARD_MAX_OUTPUT_BYTES * 8
                }),
                &hard_capped_ctx,
            )
            .await
            .unwrap();
        let req = hard_capped.recorded.lock().unwrap().clone().unwrap();
        assert!(
            matches!(req.max_output_bytes, Some(bytes) if bytes <= HARD_MAX_OUTPUT_BYTES),
            "max_output_bytes must never be None or exceed the hard cap"
        );
        assert_eq!(req.max_output_bytes, Some(HARD_MAX_OUTPUT_BYTES));

        // Zero values remain invalid even when omitted fields default to caps.
        assert!(
            TerminalTool::new()
                .execute(
                    json!({"command": "echo hi", "timeout_secs": 0}),
                    &hard_capped_ctx
                )
                .await
                .is_err()
        );
        assert!(
            TerminalTool::new()
                .execute(
                    json!({"command": "echo hi", "max_output_bytes": 0}),
                    &hard_capped_ctx
                )
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn remote_backend_drops_default_cwd_and_rejects_explicit_cwd() {
        let dir = TempDir::new().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let stub = Arc::new(StubTerminal::new(
            TerminalBackendKind::Docker,
            30,
            Some(1024),
        ));
        let ctx = make_context(dir.path(), stub.clone());

        TerminalTool::new()
            .execute(json!({"command": "echo hi"}), &ctx)
            .await
            .unwrap();
        let req = stub.recorded.lock().unwrap().clone().unwrap();
        assert!(req.cwd.is_none());
        assert!(req.cwd_fd.is_none());
        *stub.recorded.lock().unwrap() = None;

        for bad_cwd in ["sub", "/tmp", "."] {
            let err = TerminalTool::new()
                .execute(json!({"command": "echo hi", "cwd": bad_cwd}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "cwd={bad_cwd}");
            assert!(stub.recorded.lock().unwrap().is_none());
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_escaping_or_file_cwd_and_runs_in_subdir() {
        use std::os::unix::fs::symlink;

        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let sub = workspace.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(workspace.path().join("file.txt"), "not a dir").unwrap();
        symlink(outside.path(), workspace.path().join("link_out")).unwrap();
        symlink(&sub, workspace.path().join("link_in")).unwrap();

        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::new(workspace.path().to_path_buf()));
        let ctx = make_context(workspace.path(), terminal);

        let ok = TerminalTool::new()
            .execute(json!({"command": "pwd", "cwd": "sub"}), &ctx)
            .await
            .unwrap();
        assert!(!ok.is_error);
        assert_eq!(
            std::fs::canonicalize(ok.output.trim()).unwrap(),
            std::fs::canonicalize(&sub).unwrap()
        );

        for bad_cwd in [
            "link_out",
            "link_in",
            "../",
            &outside.path().display().to_string(),
            "file.txt",
            "missing",
        ] {
            assert!(
                TerminalTool::new()
                    .execute(json!({"command": "pwd", "cwd": bad_cwd}), &ctx)
                    .await
                    .is_err(),
                "accepted bad cwd {bad_cwd}"
            );
        }
    }

    #[tokio::test]
    async fn bg_start_passes_secrets_for_redaction_and_enforces_deadline() {
        let dir = TempDir::new().unwrap();
        let terminal: Arc<dyn TerminalBackend> =
            Arc::new(LocalTerminal::with_limits(dir.path().to_path_buf(), 5, 128));
        let mut ctx = make_context(dir.path(), terminal);
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("TOOL_TEST_SECRET", "top-secret-value-54321")
            .unwrap();
        ctx.secrets = Arc::new(secrets);
        ctx.bg_processes =
            Arc::new(BackgroundProcessRegistry::with_limits(dir.path(), 128).with_timeout(1));
        let mut receiver = ctx.bg_processes.subscribe();

        let started = TerminalTool::new()
            .execute(
                json!({
                    "action": "bg_start",
                    "command": "printf 'leaked:top-secret-value-54321'",
                    "timeout_secs": u64::MAX
                }),
                &ctx,
            )
            .await
            .unwrap();
        let id = started.metadata["id"].as_str().unwrap().to_owned();

        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion event timed out")
            .expect("broadcast closed");
        assert_eq!(event.id, id);
        assert!(!event.command.contains("top-secret-value-54321"));
        assert!(!event.output_tail.contains("top-secret-value-54321"));
        assert!(event.output_tail.contains("[REDACTED]"));

        let listed = TerminalTool::new()
            .execute(json!({"action": "bg_list"}), &ctx)
            .await
            .unwrap();
        assert!(!listed.output.contains("top-secret-value-54321"));
        assert!(listed.output.contains("[REDACTED]"));

        // Omitted timeout still finishes via the configured finite bg deadline.
        let sleeper = TerminalTool::new()
            .execute(json!({"action": "bg_start", "command": "sleep 20"}), &ctx)
            .await
            .unwrap();
        let sleeper_id = sleeper.metadata["id"].as_str().unwrap().to_owned();
        let sleep_event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("background default deadline did not fire")
            .expect("broadcast closed");
        assert_eq!(sleep_event.id, sleeper_id);
        assert_eq!(sleep_event.state, hermes_terminal::ProcessState::TimedOut);
    }
}
