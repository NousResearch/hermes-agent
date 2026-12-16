//! Guarded foreground and background terminal execution tool.
//!
//! `terminal` exposes one model-facing action selector over the workspace's
//! [`hermes_terminal::TerminalBackend`] and
//! [`hermes_terminal::BackgroundProcessRegistry`]. Working directories are
//! confined through the session path policy before any command is launched.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult, TerminalBackendKind};
use hermes_security::{is_dangerous_env_key, validate_env_entry};
use hermes_terminal::{ExecOutput, ExecRequest};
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
                    "description": "Optional per-command capture bound, clamped to at most 1 MiB."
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

/// Execute one command through the configured foreground terminal backend.
async fn run_foreground(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
    let request = build_request(args, ctx)?;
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
    let request = build_request(args, ctx)?;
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
fn build_request(args: &Value, ctx: &ToolContext) -> HermesResult<ExecRequest> {
    let command = required_string(args, "command")?;
    if command.trim().is_empty() {
        return Err(ToolError::InvalidArguments("'command' must not be empty".to_owned()).into());
    }
    let cwd = resolve_cwd(args, ctx)?;
    let timeout_secs = optional_u64(args, "timeout_secs")?;
    if timeout_secs == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'timeout_secs' must be greater than zero".to_owned(),
        )
        .into());
    }
    let max_output_bytes =
        optional_usize(args, "max_output_bytes")?.map(|value| value.min(HARD_MAX_OUTPUT_BYTES));
    if max_output_bytes == Some(0) {
        return Err(ToolError::InvalidArguments(
            "'max_output_bytes' must be greater than zero".to_owned(),
        )
        .into());
    }
    Ok(ExecRequest {
        command,
        cwd: Some(cwd),
        timeout_secs,
        env: parse_env(args)?,
        max_output_bytes,
    })
}

/// Resolve and validate the command working directory.
fn resolve_cwd(args: &Value, ctx: &ToolContext) -> HermesResult<PathBuf> {
    let requested = optional_string(args, "cwd", "")?;
    let cwd = if requested.trim().is_empty() {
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
    Ok(cwd)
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
