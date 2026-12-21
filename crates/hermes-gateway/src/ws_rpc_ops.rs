//! Hardened Batch 2 WebSocket JSON-RPC operations.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use hermes_agent::{CheckpointInfo, undo_hint};
use hermes_core::{
    HermesConfig, HermesError, HermesHome, McpServerConfig, SecretScope, SessionId,
    SessionMetadata, is_known_env_secret_key,
};
use hermes_security::{
    Redactor, SsrfPolicy, check_raw_path, is_dangerous_env_key, is_sensitive_home_credential_path,
};
use serde_json::{Map, Value, json};

use crate::server::{RuntimeState, ensure_ws_session_access};
use crate::ws_rpc::{
    INVALID_PARAMS, NOT_FOUND, RpcResult, bounded_string, internal_error, invalid, redacted_text,
    required_session, stored_session,
};

const MAX_COMPLETION_ITEMS: usize = 64;
const MAX_COMPLETION_SCAN: usize = 4_096;
const MAX_TRANSCRIPT_TAIL_BYTES: usize = 16 * 1024;
const MAX_STEERING_BYTES: usize = 8 * 1024;
const MAX_SECRET_BYTES: usize = 4 * 1024;
const MAX_MCP_ARGUMENT_BYTES: usize = 1_024;
const MAX_MCP_ARGUMENTS: usize = 64;
const MAX_MCP_ENV_BYTES: usize = 128;
const MAX_MCP_URL_BYTES: usize = 4_096;
const MAX_DIFF_STAT_BYTES: usize = 16 * 1024;
const MAX_DIFF_PATCH_BYTES: usize = 48 * 1024;
const FORBIDDEN: i64 = -32001;
const STDIO_FORBIDDEN: &str =
    "stdio MCP servers require CLI configuration; WS RPC permits HTTPS servers only";
const BEARER_ENV_FORBIDDEN: &str = "bearer_token_env cannot be chosen over WS RPC";

static PROFILE_MUTATION_LOCK: Mutex<()> = Mutex::new(());

fn checked_session(
    state: &RuntimeState,
    conn_id: u64,
    object: &Map<String, Value>,
) -> Result<SessionId, (i64, String)> {
    let session_id = required_session(object)?;
    ensure_ws_session_access(state, conn_id, session_id.as_str())?;
    stored_session(state, &session_id)?;
    Ok(session_id)
}

fn optional_raw_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    maximum: usize,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(text) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    if text.len() > maximum || text.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be at most {maximum} bytes without control characters"
        )));
    }
    Ok(Some(text))
}

fn has_parent_component(path: &Path) -> bool {
    path.components()
        .any(|component| matches!(component, Component::ParentDir))
}

fn canonical_workspace(root: &Path) -> Result<PathBuf, (i64, String)> {
    let canonical = fs::canonicalize(root).map_err(|_| invalid("workspace is unavailable"))?;
    if !canonical.is_dir() {
        return Err(invalid("workspace is not a directory"));
    }
    Ok(canonical)
}

fn workspace_confined_error() -> (i64, String) {
    (FORBIDDEN, "directory escapes the workspace".to_owned())
}

fn confined_existing_path(root: &Path, joined: &Path) -> Result<PathBuf, (i64, String)> {
    let canonical = fs::canonicalize(joined).map_err(|_| workspace_confined_error())?;
    if !canonical.starts_with(root) || !canonical.is_dir() {
        return Err(workspace_confined_error());
    }
    Ok(canonical)
}

fn confined_directory(root: &Path, candidate: &Path) -> Result<PathBuf, (i64, String)> {
    if candidate.is_absolute() || has_parent_component(candidate) {
        return Err(workspace_confined_error());
    }
    confined_existing_path(root, &root.join(candidate))
}

fn split_completion_word(word: &str) -> (PathBuf, String, String) {
    let stripped = word.strip_prefix('@').unwrap_or(word);
    let path = Path::new(stripped);
    let needle = path
        .file_name()
        .map_or(String::new(), |name| name.to_string_lossy().into_owned());
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    let prefix = parent.map_or(String::new(), |parent| {
        let mut value = parent.to_string_lossy().into_owned();
        value.push('/');
        value
    });
    (
        parent.map_or_else(PathBuf::new, Path::to_path_buf),
        needle,
        prefix,
    )
}

fn hidden_completion_name(name: &str) -> bool {
    const EXACT_NAMES: &[&str] = &[
        ".git",
        ".auth.json",
        ".credentials",
        ".git-credentials",
        ".htpasswd",
        ".netrc",
        ".npmrc",
        ".op.env",
        ".pgpass",
        ".pypirc",
        ".bash_profile",
        ".bashrc",
        ".profile",
        ".zprofile",
        ".zshrc",
        "_netrc",
        "auth.json",
        "credentials",
        "credentials.json",
        "kubeconfig",
        "secrets",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
    ];
    const PREFIXES: &[&str] = &[".env", "id_dsa", "id_ecdsa", "id_ed25519", "id_rsa"];
    const SUFFIXES: &[&str] = &[
        ".jks",
        ".kdbx",
        ".key",
        ".kubeconfig",
        ".p12",
        ".pem",
        ".pfx",
        "_history",
    ];

    let folded = name.to_lowercase();
    EXACT_NAMES.contains(&folded.as_str())
        || PREFIXES.iter().any(|prefix| folded.starts_with(prefix))
        || SUFFIXES.iter().any(|suffix| folded.ends_with(suffix))
}

fn hidden_completion_path(root: &Path, path: &Path, home: Option<&HermesHome>) -> bool {
    let relative = path.strip_prefix(root).unwrap_or(path);
    if check_raw_path(relative).is_err() {
        return true;
    }
    let sensitive_name = relative.components().any(|component| {
        let Component::Normal(name) = component else {
            return true;
        };
        name.to_str().is_none_or(hidden_completion_name)
    });
    sensitive_name || is_sensitive_home_credential_path(relative, home.map(HermesHome::root))
}

fn completion_items(
    root: &Path,
    directory: &Path,
    needle: &str,
    prefix: &str,
    home: Option<&HermesHome>,
) -> Result<(Vec<Value>, bool), (i64, String)> {
    let entries = fs::read_dir(directory).map_err(|_| invalid("directory cannot be read"))?;
    let mut matched = Vec::new();
    let mut scan_truncated = false;
    for (index, entry) in entries.enumerate() {
        if index >= MAX_COMPLETION_SCAN {
            scan_truncated = true;
            break;
        }
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(needle) || hidden_completion_path(root, &path, home) {
            continue;
        }
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !(metadata.is_dir() || metadata.is_file()) {
            continue;
        }
        let is_directory = metadata.is_dir();
        let suffix = if is_directory { "/" } else { "" };
        matched.push(json!({
            "text": format!("{prefix}{name}{suffix}"),
            "display": format!("{name}{suffix}"),
            "meta": if is_directory { "directory" } else { "file" },
        }));
    }
    matched.sort_by(|left, right| {
        left.get("text")
            .and_then(Value::as_str)
            .cmp(&right.get("text").and_then(Value::as_str))
    });
    let truncated = scan_truncated || matched.len() > MAX_COMPLETION_ITEMS;
    matched.truncate(MAX_COMPLETION_ITEMS);
    Ok((matched, truncated))
}

fn complete_path(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let root = state
        .agent
        .workspace_root()
        .ok_or_else(|| invalid("workspace completion is not configured"))?;
    let root = canonical_workspace(root)?;
    let cwd = optional_raw_string(object, "cwd", 1_024)?.unwrap_or("");
    let directory = confined_directory(&root, Path::new(cwd))?;
    let word = optional_raw_string(object, "word", 1_024)?.unwrap_or("");
    let (relative_parent, needle, prefix) = split_completion_word(word);
    if relative_parent.is_absolute() || has_parent_component(&relative_parent) {
        return Err(workspace_confined_error());
    }
    let listing = directory.join(&relative_parent);
    let listing = confined_existing_path(&root, &listing)?;
    let (items, truncated) =
        completion_items(&root, &listing, &needle, &prefix, state.agent.hermes_home())?;
    Ok(json!({"items": items, "truncated": truncated}))
}

fn owned_child(
    state: &RuntimeState,
    conn_id: u64,
    parent: &SessionId,
    child_id: &str,
) -> Result<Option<SessionMetadata>, (i64, String)> {
    if !crate::server::valid_session_id(child_id) {
        return Ok(None);
    }
    let child = SessionId(child_id.to_owned());
    if ensure_ws_session_access(state, conn_id, child_id).is_err() {
        return Ok(None);
    }
    let metadata = state
        .store
        .get_session(&child)
        .map_err(|error| internal_error(&error))?;
    Ok(metadata.filter(|metadata| metadata.parent_session_id.as_ref() == Some(parent)))
}

fn utf8_tail(mut text: String, maximum: usize) -> (String, bool) {
    if text.len() <= maximum {
        return (text, false);
    }
    let boundary = text.floor_char_boundary(text.len() - maximum);
    let tail = text[boundary..].to_owned();
    text.clear();
    (tail, true)
}

/// Redact the complete input first, then apply the byte budget so a secret
/// straddling the truncation boundary cannot leak as a partial value.
fn redacted_bounded(state: &RuntimeState, text: &str, maximum: usize) -> (String, bool) {
    let redacted = redacted_text(state, text);
    let boundary = redacted.floor_char_boundary(redacted.len().min(maximum));
    let truncated = boundary < redacted.len();
    (redacted[..boundary].to_owned(), truncated)
}

fn subagent_tail(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let parent = checked_session(state, conn_id, object)?;
    let child_id = bounded_string(object, "subagent_id", 128)?
        .ok_or_else(|| invalid("subagent_id is required"))?;
    let Some(child) = owned_child(state, conn_id, &parent, child_id)? else {
        return Ok(json!({
            "subagent_id": child_id,
            "available": false,
            "text": "",
            "truncated": false,
        }));
    };
    let offset = child.message_count.saturating_sub(64);
    let page = state
        .store
        .load_messages_page_bounded(&child.id, None, offset, 64, 64 * 1024)
        .map_err(|error| internal_error(&error))?;
    let text = page
        .messages
        .iter()
        .map(|message| message.content.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let text = redacted_text(state, &text);
    let (text, mut truncated) = utf8_tail(text, MAX_TRANSCRIPT_TAIL_BYTES);
    truncated |= offset > 0 || page.has_more;
    Ok(json!({
        "subagent_id": child_id,
        "available": true,
        "text": text,
        "truncated": truncated,
    }))
}

fn checkpoint_json(info: &CheckpointInfo) -> Value {
    json!({
        "hash": info.commit,
        "id": info.id,
        "turn": info.turn,
        "timestamp": info.created_at_epoch_secs.to_string(),
        "message": info.summary,
    })
}

async fn session_checkpoints(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
) -> Result<Option<Vec<CheckpointInfo>>, (i64, String)> {
    state
        .agent
        .list_checkpoints(session_id)
        .await
        .map_err(|error| internal_error(&error))
}

async fn rollback_list(state: &Arc<RuntimeState>, session_id: SessionId) -> RpcResult {
    let Some(checkpoints) = session_checkpoints(state, &session_id).await? else {
        return Ok(json!({"enabled": false, "checkpoints": [], "undo_hint": null}));
    };
    let hint = checkpoints.first().map(undo_hint);
    let rows = checkpoints.iter().map(checkpoint_json).collect::<Vec<_>>();
    Ok(json!({"enabled": true, "checkpoints": rows, "undo_hint": hint}))
}

fn selector_index(object: &Map<String, Value>) -> Result<Option<usize>, (i64, String)> {
    let Some(value) = object.get("index") else {
        return Ok(None);
    };
    let Some(index) = value.as_u64().filter(|index| *index > 0) else {
        return Err(invalid("checkpoint index must be a positive integer"));
    };
    Ok(Some(
        usize::try_from(index).map_err(|_| invalid("checkpoint index is too large"))?,
    ))
}

async fn resolve_checkpoint(
    state: &Arc<RuntimeState>,
    session_id: &SessionId,
    object: &Map<String, Value>,
) -> Result<CheckpointInfo, (i64, String)> {
    let hash = bounded_string(object, "hash", 128)?;
    let alternate = bounded_string(object, "checkpoint_id", 128)?;
    if hash.is_some() && alternate.is_some() && hash != alternate {
        return Err(invalid("hash and checkpoint_id must match"));
    }
    let selector = hash.or(alternate);
    let index = selector_index(object)?;
    if selector.is_none() && index.is_none() {
        return Err(invalid("hash, checkpoint_id, or index is required"));
    }
    if selector.is_some_and(|selector| !selector.bytes().all(|byte| byte.is_ascii_digit()))
        && index.is_some()
    {
        return Err(invalid("a hash cannot be combined with a checkpoint index"));
    }
    let checkpoints = session_checkpoints(state, session_id)
        .await?
        .ok_or_else(|| invalid("checkpointing is disabled"))?;
    let numeric_index = selector
        .filter(|selector| selector.bytes().all(|byte| byte.is_ascii_digit()))
        .map(|selector| {
            selector
                .parse::<usize>()
                .map_err(|_| invalid("checkpoint index is too large"))
        })
        .transpose()?;
    let index = numeric_index.or(index);
    if let Some(index) = index {
        if index == 0 {
            return Err(invalid("checkpoint index must be positive"));
        }
        return checkpoints
            .get(index - 1)
            .cloned()
            .ok_or((NOT_FOUND, "Checkpoint not found".to_owned()));
    }
    let Some(selector) = selector else {
        return Err(invalid("checkpoint selector is required"));
    };
    checkpoints
        .into_iter()
        .find(|info| info.id == selector || info.commit == selector)
        .ok_or((NOT_FOUND, "Checkpoint not found".to_owned()))
}

async fn rollback_diff(
    state: &Arc<RuntimeState>,
    session_id: SessionId,
    object: &Map<String, Value>,
) -> RpcResult {
    let checkpoint = resolve_checkpoint(state, &session_id, object).await?;
    let diff = state
        .agent
        .checkpoint_diff(&session_id, &checkpoint.id)
        .await
        .map_err(|error| internal_error(&error))?;
    let (stat, stat_truncated) = redacted_bounded(state, &diff.stat, MAX_DIFF_STAT_BYTES);
    let (patch, patch_truncated) = redacted_bounded(state, &diff.diff, MAX_DIFF_PATCH_BYTES);
    Ok(json!({
        "stat": stat,
        "diff": patch,
        "truncated": diff.truncated || stat_truncated || patch_truncated,
    }))
}

async fn rollback_session_diff(state: &Arc<RuntimeState>, session_id: SessionId) -> RpcResult {
    let enabled = session_checkpoints(state, &session_id).await?.is_some();
    if !enabled {
        return Ok(json!({
            "enabled": false,
            "has_diff": false,
            "stat": "",
            "diff": "",
            "diff_lines": 0,
            "truncated": false,
        }));
    }
    let diff = state
        .agent
        .checkpoint_session_diff(&session_id)
        .await
        .map_err(|error| internal_error(&error))?;
    let Some(diff) = diff else {
        return Ok(json!({
            "enabled": true,
            "has_diff": false,
            "stat": "",
            "diff": "",
            "diff_lines": 0,
            "truncated": false,
        }));
    };
    let (stat, stat_truncated) = redacted_bounded(state, &diff.stat, MAX_DIFF_STAT_BYTES);
    let (patch, patch_truncated) = redacted_bounded(state, &diff.diff, MAX_DIFF_PATCH_BYTES);
    let has_diff = !(stat.trim().is_empty() && patch.trim().is_empty());
    Ok(json!({
        "enabled": true,
        "has_diff": has_diff,
        "stat": stat,
        "diff": patch,
        "diff_lines": patch.lines().count(),
        "truncated": diff.truncated || stat_truncated || patch_truncated,
    }))
}

pub(super) async fn dispatch_async_read(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    match method {
        "rollback.list" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_list(state, session_id).await
            }
            .await,
        ),
        "rollback.diff" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_diff(state, session_id, object).await
            }
            .await,
        ),
        "rollback.session_diff" => Some(
            async {
                let session_id = checked_session(state, conn_id, object)?;
                rollback_session_diff(state, session_id).await
            }
            .await,
        ),
        _ => None,
    }
}

fn process_kill(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    let process_id = bounded_string(object, "process_id", 256)?
        .ok_or_else(|| invalid("process_id is required"))?;
    let killed = state
        .agent
        .kill_session_process(&session_id, process_id)
        .map_err(|error| internal_error(&error))?;
    Ok(json!({
        "status": if killed { "killed" } else { "not_found" },
        "session_id": session_id,
        "process_id": process_id,
    }))
}

fn optional_flag(
    object: &Map<String, Value>,
    first: &str,
    second: &str,
) -> Result<bool, (i64, String)> {
    let first_value = object.get(first);
    let second_value = object.get(second);
    if first_value.is_some() && second_value.is_some() && first_value != second_value {
        return Err(invalid(format!("{first} and {second} must match")));
    }
    first_value.or(second_value).map_or(Ok(false), |value| {
        value
            .as_bool()
            .ok_or_else(|| invalid(format!("{first} must be a boolean")))
    })
}

fn process_stop(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    let cancel = optional_flag(object, "delegations", "cancel_delegations")?;
    let killed = state
        .agent
        .stop_session_processes(&session_id)
        .map_err(|error| internal_error(&error))?;
    let delegations = if cancel {
        state
            .agent
            .stop_session(&session_id, "process stop requested")
            .map_err(|error| internal_error(&error))?
    } else {
        0
    };
    Ok(json!({"killed": killed, "delegations": delegations}))
}

async fn rollback_restore(
    state: &Arc<RuntimeState>,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let session_id = checked_session(state, conn_id, object)?;
    let checkpoint = resolve_checkpoint(state, &session_id, object).await?;
    let restored = state
        .agent
        .rollback_checkpoint_by_id(&session_id, &checkpoint.id)
        .await
        .map_err(|error| internal_error(&error))?;
    let directory = state.agent.workspace_root().map_or_else(
        || restored.workspace.to_string_lossy().into_owned(),
        |path| path.to_string_lossy().into_owned(),
    );
    Ok(json!({
        "success": true,
        "restored_to": restored.id,
        "turn": restored.turn,
        "directory": directory,
    }))
}

fn child_id(object: &Map<String, Value>) -> Result<&str, (i64, String)> {
    bounded_string(object, "subagent_id", 128)?.ok_or_else(|| invalid("subagent_id is required"))
}

fn subagent_interrupt(
    state: &RuntimeState,
    conn_id: u64,
    object: &Map<String, Value>,
) -> RpcResult {
    let parent = checked_session(state, conn_id, object)?;
    let child_id = child_id(object)?;
    if owned_child(state, conn_id, &parent, child_id)?.is_none() {
        return Err((NOT_FOUND, "Subagent not found".to_owned()));
    }
    let child = SessionId(child_id.to_owned());
    let delegation = state
        .agent
        .cancel_delegated_child(&parent, child_id)
        .map_err(|error| internal_error(&error))?;
    let active = state.controls.cancel(&child);
    Ok(json!({"found": delegation || active, "subagent_id": child_id}))
}

fn subagent_steer(state: &RuntimeState, conn_id: u64, object: &Map<String, Value>) -> RpcResult {
    let parent = checked_session(state, conn_id, object)?;
    let child_id = child_id(object)?;
    let text = optional_raw_string(object, "text", MAX_STEERING_BYTES)?
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| invalid("text must be non-empty and at most 8192 bytes"))?;
    if owned_child(state, conn_id, &parent, child_id)?.is_none() {
        return Err((NOT_FOUND, "Subagent not found".to_owned()));
    }
    let child = SessionId(child_id.to_owned());
    state
        .agent
        .steer(&child, text)
        .map_err(|error| internal_error(&error))?;
    Ok(json!({"status": "queued", "subagent_id": child_id, "text": text}))
}

pub(super) fn dispatch_read(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    match method {
        "complete.path" => Some(complete_path(state, object)),
        "mcp.catalog" => Some(Ok(mcp_catalog())),
        "subagent.tail" => Some(subagent_tail(state, conn_id, object)),
        _ => None,
    }
}

pub(super) async fn dispatch_write(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<RpcResult> {
    match method {
        "process.kill" => Some(process_kill(state, conn_id, object)),
        "process.stop" => Some(process_stop(state, conn_id, object)),
        "rollback.restore" => Some(rollback_restore(state, conn_id, object).await),
        "subagent.interrupt" => Some(subagent_interrupt(state, conn_id, object)),
        "subagent.steer" => Some(subagent_steer(state, conn_id, object)),
        "mcp.servers.add" => Some(mcp_server_add(state, object)),
        "mcp.servers.remove" => Some(mcp_server_remove(state, object)),
        "mcp.servers.set_api_key" => Some(mcp_server_set_api_key(state, object)),
        "mcp.servers.test" => Some(mcp_server_test(state, object)),
        _ => None,
    }
}

struct McpPreset {
    name: &'static str,
    description: &'static str,
    transport: &'static str,
    command: Option<&'static str>,
    args: &'static [&'static str],
    env_vars: &'static [&'static str],
    auth: &'static str,
}

const MCP_PRESETS: &[McpPreset] = &[
    McpPreset {
        name: "brave-search",
        description: "Web search through a curated search connector",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-brave-search"],
        env_vars: &["BRAVE_API_KEY"],
        auth: "bearer",
    },
    McpPreset {
        name: "context7",
        description: "Up-to-date library documentation lookup",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@upstash/context7-mcp"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "fetch",
        description: "Bounded HTTP content retrieval",
        transport: "stdio",
        command: Some("uvx"),
        args: &["mcp-server-fetch"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "filesystem",
        description: "Filesystem access with server-side directory confinement",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-filesystem"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "github",
        description: "Repository and issue integration",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-github"],
        env_vars: &["GITHUB_TOKEN"],
        auth: "bearer",
    },
    McpPreset {
        name: "memory",
        description: "Local knowledge graph storage",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-memory"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "playwright",
        description: "Browser automation and page inspection",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@playwright/mcp"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "postgres",
        description: "PostgreSQL schema and query integration",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-postgres"],
        env_vars: &["DATABASE_URL"],
        auth: "none",
    },
    McpPreset {
        name: "sequential-thinking",
        description: "Structured multi-step reasoning support",
        transport: "stdio",
        command: Some("npx"),
        args: &["-y", "@modelcontextprotocol/server-sequential-thinking"],
        env_vars: &[],
        auth: "none",
    },
    McpPreset {
        name: "sqlite",
        description: "Local SQLite database integration",
        transport: "stdio",
        command: Some("uvx"),
        args: &["mcp-server-sqlite"],
        env_vars: &["SQLITE_DB_PATH"],
        auth: "none",
    },
];

fn mcp_catalog() -> Value {
    let presets = MCP_PRESETS
        .iter()
        .map(|preset| {
            json!({
                "name": preset.name,
                "description": preset.description,
                "transport": preset.transport,
                "command": preset.command,
                "args": preset.args,
                "env_vars": preset.env_vars,
                "auth": preset.auth,
                "ws_add_supported": preset.transport != "stdio",
                "requires_cli": preset.transport == "stdio",
            })
        })
        .collect::<Vec<_>>();
    json!({"presets": presets, "count": MCP_PRESETS.len()})
}

fn valid_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn server_name(object: &Map<String, Value>) -> Result<&str, (i64, String)> {
    let name = bounded_string(object, "name", 64)?.ok_or_else(|| invalid("name is required"))?;
    if !valid_server_name(name) {
        return Err(invalid("name must match [a-zA-Z0-9._-]{1,64}"));
    }
    Ok(name)
}

fn generated_env_var(name: &str) -> String {
    let normalized = name
        .bytes()
        .map(|byte| {
            if byte.is_ascii_alphanumeric() {
                char::from(byte).to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect::<String>();
    let digest = Redactor::sha256_hex(name.as_bytes());
    let suffix = digest.get(..4).unwrap_or(&digest).to_ascii_uppercase();
    format!("MCP_{normalized}_{suffix}_TOKEN")
}

fn validate_server_owned_env_var(name: &str, env_var: &str) -> Result<(), (i64, String)> {
    let generated = generated_env_var(name);
    if env_var != generated.as_str()
        || !env_var.starts_with("MCP_")
        || is_known_env_secret_key(env_var)
        || is_dangerous_env_key(env_var)
    {
        return Err(invalid(
            "env_var must be the server-owned generated MCP_*_TOKEN value",
        ));
    }
    Ok(())
}

fn validate_api_env_var(name: &str) -> Result<(), (i64, String)> {
    let valid_shape = (2..=MAX_MCP_ENV_BYTES).contains(&name.len())
        && name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_uppercase())
        && name
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid_shape || is_dangerous_env_key(name) || is_known_env_secret_key(name) {
        return Err(invalid(
            "env_var must match [A-Z][A-Z0-9_]* and not affect process execution",
        ));
    }
    Ok(())
}

fn validate_reference_env_var(name: &str) -> Result<(), (i64, String)> {
    let valid_shape = (2..=128).contains(&name.len())
        && name
            .bytes()
            .next()
            .is_some_and(|byte| byte.is_ascii_uppercase())
        && name
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid_shape || is_dangerous_env_key(name) {
        return Err(invalid("credential environment reference is invalid"));
    }
    Ok(())
}

fn active_home(state: &RuntimeState) -> Result<HermesHome, (i64, String)> {
    if let Some(home) = state.agent.hermes_home() {
        return Ok(home.clone());
    }
    if let Some(root) = state.hermes_home.as_ref() {
        return HermesHome::new(root, hermes_core::DEFAULT_PROFILE)
            .map_err(|error| internal_error(&error));
    }
    Err((NOT_FOUND, "No profile home is configured".to_owned()))
}

fn profile_lock() -> MutexGuard<'static, ()> {
    match PROFILE_MUTATION_LOCK.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn map_config_error(error: HermesError) -> (i64, String) {
    match error {
        HermesError::Config(_) | HermesError::Validation(_) => {
            invalid("profile configuration is invalid")
        }
        other => internal_error(&other),
    }
}

fn load_profile_config(home: &HermesHome) -> Result<HermesConfig, (i64, String)> {
    HermesConfig::load(&home.config_file()).map_err(map_config_error)
}

#[cfg(test)]
fn write_profile_secret(
    home: &HermesHome,
    env_var: &str,
    value: &str,
) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        scope.set(env_var, value)?;
        Ok((true, ()))
    })
    .map_err(|error| internal_error(&error))
}

/// Write a profile secret and return its previous value so a failed config save
/// can restore the `.env` file to its original state.
fn write_profile_secret_tracked(
    home: &HermesHome,
    env_var: &str,
    value: &str,
) -> Result<Option<String>, (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let previous = scope
            .get_respecting_empty(env_var)
            .map(|value| value.as_str().to_owned());
        scope.set(env_var, value)?;
        Ok((true, previous))
    })
    .map_err(|error| internal_error(&error))
}

fn restore_profile_secret(
    home: &HermesHome,
    env_var: &str,
    previous: Option<String>,
) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let changed = match previous {
            Some(value) => {
                scope.set(env_var, value)?;
                true
            }
            None => scope.remove(env_var),
        };
        Ok((changed, ()))
    })
    .map_err(|error| internal_error(&error))
}

fn delete_profile_secret(home: &HermesHome, env_var: &str) -> Result<(), (i64, String)> {
    SecretScope::mutate_locked(&home.env_file(), false, |scope| {
        let removed = scope.remove(env_var);
        Ok((removed, ()))
    })
    .map_err(|error| internal_error(&error))
}

fn preset_server(name: &str) -> Option<McpServerConfig> {
    MCP_PRESETS
        .iter()
        .find(|preset| preset.name == name)
        .map(|preset| McpServerConfig {
            transport: preset.transport.to_owned(),
            command: preset.command.map(str::to_owned),
            args: preset.args.iter().map(|arg| (*arg).to_owned()).collect(),
            bearer_token_env: preset.env_vars.first().map(|name| (*name).to_owned()),
            auth: Some(preset.auth.to_owned()),
            description: Some(preset.description.to_owned()),
            ..McpServerConfig::default()
        })
}

fn bounded_config_string(
    value: Option<&Value>,
    key: &str,
) -> Result<Option<String>, (i64, String)> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(invalid(format!("config.{key} must be a string")));
    };
    if text.len() > 4_096 || text.chars().any(char::is_control) {
        return Err(invalid(format!(
            "config.{key} is too long or contains controls"
        )));
    }
    Ok(Some(text.to_owned()))
}

fn parse_args(config: &Map<String, Value>) -> Result<Vec<String>, (i64, String)> {
    let Some(value) = config.get("args") else {
        return Ok(Vec::new());
    };
    let Some(args) = value.as_array() else {
        return Err(invalid("config.args must be an array"));
    };
    if args.len() > MAX_MCP_ARGUMENTS {
        return Err(invalid("config.args is too large"));
    }
    args.iter()
        .map(|arg| {
            let Some(arg) = arg.as_str() else {
                return Err(invalid("config.args entries must be strings"));
            };
            if arg.len() > MAX_MCP_ARGUMENT_BYTES || arg.chars().any(char::is_control) {
                return Err(invalid("config.args entry is invalid"));
            }
            Ok(arg.to_owned())
        })
        .collect()
}

fn secret_like_key(key: &str) -> bool {
    let lowered = key.to_ascii_lowercase();
    [
        "authorization",
        "token",
        "secret",
        "password",
        "credential",
        "cookie",
        "api_key",
        "apikey",
        "api-key",
        "database_url",
        "connection_string",
        "private_key",
        "access_key",
        "client_secret",
    ]
    .iter()
    .any(|needle| lowered.contains(needle))
}

fn placeholder_key(value: &str) -> Option<&str> {
    value
        .strip_prefix("${")
        .and_then(|value| value.strip_suffix('}'))
}

fn header_placeholder_key(value: &str) -> Option<&str> {
    placeholder_key(value).or_else(|| value.strip_prefix("Bearer ").and_then(placeholder_key))
}

fn placeholder_references_in(value: &str) -> Result<Vec<&str>, (i64, String)> {
    let mut references = Vec::new();
    let mut remaining = value;
    while let Some(start) = remaining.find("${") {
        let after = &remaining[start + 2..];
        let Some(end) = after.find('}') else {
            return Err(invalid("environment placeholder is not terminated"));
        };
        references.push(&after[..end]);
        remaining = &after[end + 1..];
    }
    Ok(references)
}

fn validate_value_references(
    field: &str,
    key: &str,
    value: &str,
    allowed_reference: Option<&str>,
    environment: bool,
) -> Result<(), (i64, String)> {
    let references = placeholder_references_in(value)?;
    if references.is_empty() {
        return Ok(());
    }
    let Some(allowed_reference) = allowed_reference else {
        return Err(invalid(format!(
            "config.{field}.{key} may only reference the server-owned MCP token"
        )));
    };
    let placeholder = format!("${{{allowed_reference}}}");
    let bearer_placeholder = format!("Bearer {placeholder}");
    let exact =
        value == placeholder.as_str() || (!environment && value == bearer_placeholder.as_str());
    if !exact {
        return Err(invalid(format!(
            "config.{field}.{key} may only reference the server-owned MCP token"
        )));
    }
    Ok(())
}

fn parse_string_map(
    config: &Map<String, Value>,
    field: &str,
    environment: bool,
    allowed_reference: Option<&str>,
) -> Result<BTreeMap<String, String>, (i64, String)> {
    let Some(value) = config.get(field) else {
        return Ok(BTreeMap::new());
    };
    let Some(entries) = value.as_object() else {
        return Err(invalid(format!("config.{field} must be an object")));
    };
    if entries.len() > MAX_MCP_ARGUMENTS {
        return Err(invalid(format!("config.{field} has too many entries")));
    }
    let mut parsed = BTreeMap::new();
    for (key, value) in entries {
        if key.len() > 128 || key.chars().any(char::is_control) {
            return Err(invalid(format!("config.{field} contains an invalid key")));
        }
        if environment && validate_api_env_var(key).is_err() {
            return Err(invalid("config.env contains an unsafe variable name"));
        }
        let Some(value) = value.as_str() else {
            return Err(invalid(format!("config.{field} values must be strings")));
        };
        if value.len() > MAX_MCP_ARGUMENT_BYTES || value.chars().any(char::is_control) {
            return Err(invalid(format!("config.{field} value is invalid")));
        }
        validate_value_references(field, key, value, allowed_reference, environment)?;
        if secret_like_key(key) {
            let reference = if environment {
                placeholder_key(value)
            } else {
                header_placeholder_key(value)
            };
            let Some(reference) = reference else {
                return Err(invalid(format!(
                    "config.{field}.{key} must reference the server-owned MCP token placeholder"
                )));
            };
            if Some(reference) != allowed_reference {
                return Err(invalid(format!(
                    "config.{field}.{key} may only reference the server-owned MCP token"
                )));
            }
        }
        parsed.insert(key.clone(), value.to_owned());
    }
    Ok(parsed)
}

fn merge_server_config(
    base: &mut McpServerConfig,
    config: &Map<String, Value>,
    allowed_reference: Option<&str>,
) -> Result<(), (i64, String)> {
    if let Some(transport) = bounded_config_string(config.get("transport"), "transport")? {
        base.transport = transport.trim().to_ascii_lowercase();
    }
    if let Some(command) = bounded_config_string(config.get("command"), "command")? {
        base.command = Some(command);
    }
    if let Some(url) = bounded_config_string(config.get("url"), "url")? {
        base.url = Some(url);
    }
    if config.contains_key("args") {
        base.args = parse_args(config)?;
    }
    if config.contains_key("env") {
        base.env = parse_string_map(config, "env", true, allowed_reference)?;
    }
    if config.contains_key("headers") {
        base.headers = parse_string_map(config, "headers", false, allowed_reference)?;
    }
    if let Some(auth) = bounded_config_string(config.get("auth"), "auth")? {
        base.auth = Some(auth);
    }
    if let Some(description) = bounded_config_string(config.get("description"), "description")? {
        base.description = Some(description);
    }
    if let Some(enabled) = config.get("enabled") {
        base.enabled = enabled
            .as_bool()
            .ok_or_else(|| invalid("config.enabled must be a boolean"))?;
    }
    if let Some(allow_private) = config.get("allow_private") {
        base.allow_private = allow_private
            .as_bool()
            .ok_or_else(|| invalid("config.allow_private must be a boolean"))?;
    }
    Ok(())
}

fn validate_server_transport(server: &McpServerConfig) -> Result<(), String> {
    let transport = server.transport.trim().to_ascii_lowercase();
    if transport == "stdio" {
        let Some(command) = server.command.as_deref() else {
            return Err("stdio command is not configured".to_owned());
        };
        if command.trim().is_empty()
            || command.len() > 4_096
            || command.chars().any(char::is_control)
        {
            return Err("stdio command is invalid".to_owned());
        }
        if server.args.len() > MAX_MCP_ARGUMENTS
            || server
                .args
                .iter()
                .any(|arg| arg.len() > MAX_MCP_ARGUMENT_BYTES || arg.chars().any(char::is_control))
        {
            return Err("stdio arguments are invalid".to_owned());
        }
        return Ok(());
    }
    if !matches!(transport.as_str(), "http" | "https" | "sse") {
        return Err("server transport is unsupported".to_owned());
    }
    let Some(url) = server.url.as_deref() else {
        return Err("server URL is not configured".to_owned());
    };
    SsrfPolicy::validate_url(url, server.allow_private)
        .map(|_| ())
        .map_err(|_| "server URL violates the outbound destination policy".to_owned())
}

fn validate_new_server(server: &McpServerConfig) -> Result<(), (i64, String)> {
    validate_server_transport(server).map_err(|error| (INVALID_PARAMS, error))?;
    if let Some(reference) = server.bearer_token_env.as_deref() {
        validate_reference_env_var(reference)?;
    }
    for (key, value) in &server.headers {
        if secret_like_key(key) {
            let Some(reference) = header_placeholder_key(value) else {
                return Err(invalid("secret headers must use environment placeholders"));
            };
            validate_reference_env_var(reference)?;
        }
    }
    Ok(())
}

fn validate_ws_rpc_url(raw: &str) -> Result<(), (i64, String)> {
    if raw.is_empty()
        || raw.len() > MAX_MCP_URL_BYTES
        || raw.trim() != raw
        || raw
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(invalid("MCP endpoint URL is invalid"));
    }
    if !raw.starts_with("https://") {
        return Err(invalid("MCP endpoint URL must use https"));
    }
    let parsed = SsrfPolicy::validate_url(raw, false)
        .map_err(|_| invalid("MCP endpoint URL violates the outbound destination policy"))?;
    if parsed.scheme() != "https"
        || !parsed.username().is_empty()
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
        || raw.contains('?')
        || raw.contains('#')
    {
        return Err(invalid(
            "MCP endpoint URL must use https without credentials, query, or fragment",
        ));
    }
    Ok(())
}

fn validate_ws_rpc_server_transport(server: &McpServerConfig) -> Result<(), (i64, String)> {
    let transport = server.transport.trim().to_ascii_lowercase();
    if transport == "stdio" || server.command.is_some() || !server.args.is_empty() {
        return Err((FORBIDDEN, STDIO_FORBIDDEN.to_owned()));
    }
    if !matches!(transport.as_str(), "http" | "https" | "sse") {
        return Err(invalid("transport must be http, https, or sse"));
    }
    let Some(url) = server.url.as_deref() else {
        return Err(invalid("MCP endpoint URL is required"));
    };
    validate_ws_rpc_url(url)
}

fn validate_add_config(
    config: &Map<String, Value>,
    preset: Option<&str>,
) -> Result<(), (i64, String)> {
    if let Some(allow_private) = config.get("allow_private") {
        let allow_private = allow_private
            .as_bool()
            .ok_or_else(|| invalid("config.allow_private must be a boolean"))?;
        if allow_private {
            return Err((
                FORBIDDEN,
                "private network MCP endpoints cannot be configured over WS RPC".to_owned(),
            ));
        }
    }
    if preset.is_some_and(|name| {
        MCP_PRESETS
            .iter()
            .any(|preset| preset.name == name && preset.transport == "stdio")
    }) || config.contains_key("command")
        || config.contains_key("args")
    {
        return Err((FORBIDDEN, STDIO_FORBIDDEN.to_owned()));
    }
    if config.contains_key("bearer_token_env") {
        return Err((FORBIDDEN, BEARER_ENV_FORBIDDEN.to_owned()));
    }
    Ok(())
}

fn clean_summary_text(state: &RuntimeState, text: &str, hidden: &[&str]) -> String {
    let cleaned = hidden.iter().fold(text.to_owned(), |text, secret| {
        if secret.is_empty() {
            text
        } else {
            text.replace(secret, "[REDACTED]")
        }
    });
    redacted_text(state, &cleaned)
}

fn url_summary(state: &RuntimeState, raw: &str, hidden: &[&str]) -> String {
    match SsrfPolicy::validate_url(raw, true) {
        Ok(mut url) => {
            url.set_query(None);
            url.set_fragment(None);
            clean_summary_text(state, url.as_str(), hidden)
        }
        Err(_) => "<invalid>".to_owned(),
    }
}

fn server_summary(
    state: &RuntimeState,
    name: &str,
    server: &McpServerConfig,
    hidden: &[&str],
) -> Value {
    let command = server
        .command
        .as_deref()
        .map(|command| clean_summary_text(state, command, hidden));
    let args = server
        .args
        .iter()
        .map(|arg| Value::String(clean_summary_text(state, arg, hidden)))
        .collect::<Vec<_>>();
    let env = server
        .env
        .keys()
        .chain(server.bearer_token_env.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    json!({
        "name": name,
        "transport": server.transport,
        "url": server.url.as_deref().map(|url| url_summary(state, url, hidden)),
        "command": command,
        "args": args,
        "env": env,
        "headers": server.headers.keys().collect::<Vec<_>>(),
        "auth": server.auth,
        "oauth_tokens_present": false,
        "enabled": server.enabled,
        "source": "config",
        "description": server.description.as_deref().map(|text| clean_summary_text(state, text, hidden)),
    })
}

/// Minimal set_api_key response summary. It deliberately omits `command`,
/// `args`, `url`, `description`, and every value so pre-existing CLI-managed
/// configuration strings cannot leak over WS RPC.
fn minimal_server_summary(name: &str, server: &McpServerConfig) -> Value {
    let env = server
        .env
        .keys()
        .chain(server.bearer_token_env.iter())
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    json!({
        "name": name,
        "transport": server.transport,
        "enabled": server.enabled,
        "auth": server.auth,
        "env": env,
        "headers": server.headers.keys().collect::<Vec<_>>(),
        "redacted": true,
    })
}

fn optional_secret<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = object.get(key) else {
        return Ok(None);
    };
    let Some(value) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    if value.is_empty() || value.len() > MAX_SECRET_BYTES || value.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be non-empty, at most 4096 bytes, and contain no controls"
        )));
    }
    Ok(Some(value))
}

fn mcp_server_add(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let preset = bounded_string(object, "preset", 64)?;
    let config = object
        .get("config")
        .map(|value| {
            value
                .as_object()
                .ok_or_else(|| invalid("config must be an object"))
        })
        .transpose()?;
    if preset.is_none() && config.is_none() {
        return Err(invalid("preset and/or config is required"));
    }
    if let Some(config) = config {
        validate_add_config(config, preset)?;
    }
    let mut server = preset.map_or_else(
        || Ok(McpServerConfig::default()),
        |preset| preset_server(preset).ok_or_else(|| invalid("unknown MCP preset")),
    )?;
    let bearer = optional_secret(object, "bearer_token")?;
    let generated = generated_env_var(name);
    let allowed_reference = bearer.as_ref().map(|_| generated.as_str());
    if let Some(config) = config {
        merge_server_config(&mut server, config, allowed_reference)?;
    }
    server.allow_private = false;
    if bearer.is_some() {
        server.headers.insert(
            "Authorization".to_owned(),
            format!("Bearer ${{{generated}}}"),
        );
        server.bearer_token_env = Some(generated);
    }
    validate_ws_rpc_server_transport(&server)?;
    validate_new_server(&server)?;

    let home = active_home(state)?;
    let _guard = profile_lock();
    let mut config_document = load_profile_config(&home)?;
    if config_document.mcp_servers.contains_key(name) {
        return Err(invalid("MCP server already exists"));
    }
    if let Some(reference) = server.bearer_token_env.as_deref()
        && config_document
            .mcp_servers
            .values()
            .any(|existing| server_placeholder_references(existing).contains(reference))
    {
        return Err(invalid(
            "generated MCP credential key collides with an existing server",
        ));
    }
    let written_secret =
        if let (Some(secret), Some(reference)) = (bearer, server.bearer_token_env.as_deref()) {
            Some((
                reference.to_owned(),
                write_profile_secret_tracked(&home, reference, secret)?,
            ))
        } else {
            None
        };
    config_document
        .mcp_servers
        .insert(name.to_owned(), server.clone());
    if let Err(error) = config_document.save_atomic(&home.config_file()) {
        if let Some((reference, previous)) = written_secret {
            let _ = restore_profile_secret(&home, &reference, previous);
        }
        return Err(map_config_error(error));
    }
    let hidden = bearer.into_iter().collect::<Vec<_>>();
    Ok(json!({
        "ok": true,
        "name": name,
        "server": server_summary(state, name, &server, &hidden),
    }))
}

fn mcp_server_remove(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let home = active_home(state)?;
    let _guard = profile_lock();
    let mut config = load_profile_config(&home)?;
    let removed_server = config.mcp_servers.remove(name);
    let removed = removed_server.is_some();
    if let Some(removed_server) = removed_server {
        config
            .save_atomic(&home.config_file())
            .map_err(map_config_error)?;
        let generated = generated_env_var(name);
        if let Some(reference) = removed_server
            .bearer_token_env
            .as_deref()
            .filter(|reference| *reference == generated.as_str())
        {
            let still_referenced = config
                .mcp_servers
                .values()
                .any(|server| server_placeholder_references(server).contains(reference));
            if !still_referenced {
                delete_profile_secret(&home, reference)?;
            }
        }
    }
    Ok(json!({"ok": true, "removed": removed}))
}

fn mcp_server_set_api_key(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let value = optional_secret(object, "value")?.ok_or_else(|| invalid("value is required"))?;
    let env_var = match bounded_string(object, "env_var", MAX_MCP_ENV_BYTES)? {
        Some(requested) => {
            validate_server_owned_env_var(name, requested)?;
            requested.to_owned()
        }
        None => generated_env_var(name),
    };
    validate_server_owned_env_var(name, &env_var)?;
    let home = active_home(state)?;
    let _guard = profile_lock();
    let mut config = load_profile_config(&home)?;
    let server = config
        .mcp_servers
        .get_mut(name)
        .ok_or((NOT_FOUND, "MCP server not found".to_owned()))?;
    server.bearer_token_env = Some(env_var.clone());
    if server.transport.trim().eq_ignore_ascii_case("stdio") {
        server
            .env
            .insert(env_var.clone(), format!("${{{env_var}}}"));
    } else {
        server
            .headers
            .insert("Authorization".to_owned(), format!("Bearer ${{{env_var}}}"));
    }
    validate_new_server(server)?;
    let summary = minimal_server_summary(name, server);
    let previous = write_profile_secret_tracked(&home, &env_var, value)?;
    if let Err(error) = config.save_atomic(&home.config_file()) {
        let _ = restore_profile_secret(&home, &env_var, previous);
        return Err(map_config_error(error));
    }
    Ok(json!({"ok": true, "name": name, "env_var": env_var, "server": summary}))
}

pub(super) fn config_for_read(state: &RuntimeState) -> Result<HermesConfig, (i64, String)> {
    let home = match active_home(state) {
        Ok(home) => home,
        Err((NOT_FOUND, _)) => {
            return Ok(state.agent.hermes_config().cloned().unwrap_or_default());
        }
        Err(error) => return Err(error),
    };
    match fs::symlink_metadata(home.config_file()) {
        Ok(_) => load_profile_config(&home),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(state.agent.hermes_config().cloned().unwrap_or_default())
        }
        Err(error) => Err(internal_error(&HermesError::Io(error))),
    }
}

fn configured_server(
    state: &RuntimeState,
    home: &HermesHome,
    name: &str,
) -> Result<Option<McpServerConfig>, (i64, String)> {
    if let Some(server) = load_profile_config(home)?.mcp_servers.get(name) {
        return Ok(Some(server.clone()));
    }
    Ok(state
        .agent
        .hermes_config()
        .and_then(|config| config.mcp_servers.get(name))
        .cloned())
}

fn server_placeholder_references(server: &McpServerConfig) -> BTreeSet<String> {
    let mut references = BTreeSet::new();
    if let Some(reference) = server.bearer_token_env.as_ref() {
        references.insert(reference.clone());
    }
    for value in server.env.values().chain(server.headers.values()) {
        if let Ok(found) = placeholder_references_in(value) {
            references.extend(found.into_iter().map(str::to_owned));
        }
    }
    if server
        .env
        .iter()
        .any(|(key, value)| secret_like_key(key) && placeholder_key(value).is_none())
        || server
            .headers
            .iter()
            .any(|(key, value)| secret_like_key(key) && header_placeholder_key(value).is_none())
    {
        references.insert("invalid placeholder".to_owned());
    }
    references
}

fn readiness_error(
    state: &RuntimeState,
    home: &HermesHome,
    server: &McpServerConfig,
) -> Option<String> {
    if let Err(error) = validate_server_transport(server) {
        return Some(error);
    }
    if let Err(error) = validate_new_server(server) {
        return Some(error.1);
    }
    let Ok(scope) = SecretScope::load(&home.env_file(), false) else {
        return Some("profile credential store is unavailable".to_owned());
    };
    if server_placeholder_references(server)
        .iter()
        .any(|reference| scope.get(reference).is_none())
    {
        return Some("required environment value is not configured".to_owned());
    }
    let _ = state;
    None
}

fn mcp_server_test(state: &RuntimeState, object: &Map<String, Value>) -> RpcResult {
    let name = server_name(object)?;
    let home = active_home(state)?;
    let Some(server) = configured_server(state, &home, name)? else {
        return Ok(json!({
            "ok": false,
            "tools": [],
            "error": "MCP server not found",
            "oauth_needed": false,
            "oauth_tokens_present": false,
        }));
    };
    let error = readiness_error(state, &home, &server);
    let oauth = server
        .auth
        .as_deref()
        .is_some_and(|auth| auth.eq_ignore_ascii_case("oauth"));
    let oauth_tokens_present = false;
    Ok(json!({
        "ok": error.is_none(),
        "tools": [],
        "error": error,
        "oauth_needed": oauth && server.bearer_token_env.is_none(),
        "oauth_tokens_present": oauth_tokens_present,
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn completion_confines_paths_filters_credentials_and_bounds_output() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("workspace");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&root).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::write(root.join("visible.txt"), "ok").unwrap();
        fs::write(root.join(".env"), "TOKEN=hidden").unwrap();
        fs::write(root.join(".env.local"), "TOKEN=hidden").unwrap();
        fs::write(root.join("auth.json"), "{}").unwrap();
        fs::write(root.join("id_rsa"), "hidden").unwrap();
        for index in 0..70 {
            fs::write(root.join(format!("item-{index:02}.txt")), "ok").unwrap();
        }
        let root = canonical_workspace(&root).unwrap();
        for hidden in [
            ".GIT",
            ".ENV.local",
            ".AUTH.JSON",
            ".CREDENTIALS",
            ".HTPASSWD",
            ".NETRC",
            ".NPMRC",
            ".PGPASS",
            ".PYPIRC",
            ".git-credentials",
            ".op.env",
            ".bash_history",
            ".bashrc",
            "_netrc",
            "AUTH.JSON",
            "CREDENTIALS",
            "CREDENTIALS.JSON",
            "ID_DSA.backup",
            "ID_ECDSA.backup",
            "ID_ED25519.backup",
            "ID_RSA.backup",
            "KUBECONFIG",
            "SECRETS",
            "SECRETS.JSON",
            "SECRETS.YAML",
            "SECRETS.YML",
            "archive.JKS",
            "archive.KDBX",
            "bundle.P12",
            "bundle.PFX",
            "certificate.PEM",
            "cluster.KUBECONFIG",
            "private.KEY",
        ] {
            assert!(hidden_completion_name(hidden), "listed {hidden}");
        }
        for visible in ["visible.txt", "credentials.txt", "environment", "keys.txt"] {
            assert!(!hidden_completion_name(visible), "hid {visible}");
        }
        let uniform = workspace_confined_error();
        let missing_outside = temp.path().join("missing-outside");
        let inside_file = root.join("visible.txt");
        for candidate in [
            Path::new("../outside"),
            Path::new("/definitely/outside"),
            missing_outside.as_path(),
            root.as_path(),
            inside_file.as_path(),
        ] {
            let error = confined_directory(&root, candidate).unwrap_err();
            assert_eq!(error, uniform, "candidate {candidate:?}");
            assert_eq!(error.0, FORBIDDEN);
            assert_eq!(error.1, "directory escapes the workspace");
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, root.join("escape")).unwrap();
            assert_eq!(
                confined_directory(&root, &root.join("escape")).unwrap_err(),
                uniform
            );
        }

        let (items, truncated) = completion_items(&root, &root, "", "", None).unwrap();
        assert_eq!(items.len(), MAX_COMPLETION_ITEMS);
        assert!(truncated);
        let serialized = Value::Array(items).to_string();
        for hidden in [".env", "auth.json", "id_rsa", "escape"] {
            assert!(
                !serialized.contains(hidden),
                "listed {hidden}: {serialized}"
            );
        }
        let (_, needle, prefix) = split_completion_word("@src/al");
        assert_eq!(needle, "al");
        assert_eq!(prefix, "src/");
    }

    #[test]
    fn profile_secret_updates_preserve_entries_and_use_owner_only_files() {
        let temp = tempfile::tempdir().unwrap();
        let home = HermesHome::new(temp.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        write_profile_secret(&home, "MCP_SAMPLE_TOKEN", "first-value").unwrap();
        write_profile_secret(&home, "OTHER_SAFE_VALUE", "second-value").unwrap();
        let saved = fs::read_to_string(home.env_file()).unwrap();
        assert!(saved.contains("MCP_SAMPLE_TOKEN"));
        assert!(saved.contains("OTHER_SAFE_VALUE"));
        assert!(saved.contains("first-value"));
        assert!(saved.contains("second-value"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(home.env_file()).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    }

    #[test]
    fn api_key_and_transport_validation_fails_closed() {
        for rejected in [
            "OPENAI_API_KEY",
            "TELEGRAM_BOT_TOKEN",
            "PATH",
            "LD_PRELOAD",
            "DYLD_INSERT_LIBRARIES",
            "HERMES_TOKEN",
            "CARGO_HOME",
            "RUSTFLAGS",
            "A",
            "lower_KEY",
            "BAD-KEY",
        ] {
            assert!(
                validate_api_env_var(rejected).is_err(),
                "accepted {rejected}"
            );
        }
        assert!(validate_api_env_var("SAFE_API_KEY").is_ok());
        let mut newline = Map::new();
        newline.insert("value".to_owned(), json!("first\nINJECTED=1"));
        assert!(optional_secret(&newline, "value").is_err());

        let allowed = "MCP_SAFE_TOKEN";
        let mut headers = Map::new();
        headers.insert(
            "Authorization".to_owned(),
            json!("Bearer plaintext-never-accept"),
        );
        let mut config = Map::new();
        config.insert("headers".to_owned(), Value::Object(headers));
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"Authorization": "Bearer ${OPENAI_API_KEY}"}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"X-Api-Key": "raw-secret-value"}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_err());
        config.insert(
            "headers".to_owned(),
            json!({"Authorization": format!("Bearer ${{{allowed}}}")}),
        );
        assert!(parse_string_map(&config, "headers", false, Some(allowed)).is_ok());

        let mut env = Map::new();
        env.insert("SAFE_VALUE".to_owned(), json!("${OPENAI_API_KEY}"));
        config.insert("env".to_owned(), Value::Object(env));
        assert!(parse_string_map(&config, "env", true, Some(allowed)).is_err());
        config.insert(
            "env".to_owned(),
            json!({"SAFE_VALUE": format!("${{{allowed}}}")}),
        );
        assert!(parse_string_map(&config, "env", true, Some(allowed)).is_ok());
        let loopback = McpServerConfig {
            transport: "http".to_owned(),
            url: Some("http://127.0.0.1:8080/mcp".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_server_transport(&loopback).is_err());
        let injected = McpServerConfig {
            command: Some("server\nmalicious".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_server_transport(&injected).is_err());

        let dashed = generated_env_var("foo-bar");
        let dotted = generated_env_var("foo.bar");
        let underscored = generated_env_var("foo_bar");
        assert_ne!(dashed, dotted);
        assert_ne!(dashed, underscored);
        assert_ne!(dotted, underscored);
        for (server, reference) in [
            ("foo-bar", dashed.as_str()),
            ("foo.bar", dotted.as_str()),
            ("foo_bar", underscored.as_str()),
        ] {
            assert!(validate_server_owned_env_var(server, reference).is_ok());
            assert!(!is_known_env_secret_key(reference));
        }
        for rejected in ["OPENAI_API_KEY", "TELEGRAM_BOT_TOKEN", "SAFE_API_KEY"] {
            assert!(validate_server_owned_env_var("foo-bar", rejected).is_err());
        }

        let mut private = Map::new();
        private.insert("allow_private".to_owned(), json!(true));
        assert_eq!(
            validate_add_config(&private, None).unwrap_err().0,
            FORBIDDEN
        );
        let mut stdio = Map::new();
        stdio.insert("command".to_owned(), json!("sh"));
        assert_eq!(validate_add_config(&stdio, None).unwrap_err().0, FORBIDDEN);
        assert_eq!(
            validate_add_config(&Map::new(), Some("memory"))
                .unwrap_err()
                .0,
            FORBIDDEN
        );
        let mut chosen = Map::new();
        chosen.insert("bearer_token_env".to_owned(), json!("OPENAI_API_KEY"));
        assert_eq!(validate_add_config(&chosen, None).unwrap_err().0, FORBIDDEN);
        assert!(validate_ws_rpc_url("http://mcp.example.invalid/mcp").is_err());
        assert!(validate_ws_rpc_url("https://mcp.example.invalid/mcp?x=1").is_err());
        assert!(validate_ws_rpc_url("https://user:pass@mcp.example.invalid/mcp").is_err());
        assert!(validate_ws_rpc_url("https://mcp.example.invalid/mcp").is_ok());
        let secure = McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/mcp".to_owned()),
            ..McpServerConfig::default()
        };
        assert!(validate_ws_rpc_server_transport(&secure).is_ok());
    }

    #[test]
    fn curated_catalog_is_bounded_deterministic_and_contains_no_secret_values() {
        let first = mcp_catalog();
        assert_eq!(first, mcp_catalog());
        assert_eq!(first["count"], 10);
        assert_eq!(first["presets"].as_array().unwrap().len(), 10);
        for name in [
            "brave-search",
            "context7",
            "fetch",
            "filesystem",
            "github",
            "memory",
            "playwright",
            "postgres",
            "sequential-thinking",
            "sqlite",
        ] {
            assert!(
                first["presets"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|preset| preset["name"] == name)
            );
        }
        let serialized = first.to_string();
        assert!(!serialized.contains("Bearer "));
        assert!(!serialized.contains("${"));
        for preset in first["presets"].as_array().unwrap() {
            if preset["transport"] == "stdio" {
                assert!(preset["requires_cli"].as_bool().unwrap_or(false));
                assert!(!preset["ws_add_supported"].as_bool().unwrap_or(true));
            }
        }
    }
}
