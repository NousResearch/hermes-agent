//! Workspace-confined filesystem tools.
//!
//! The tools in this module never trust caller paths directly: every read and
//! write is resolved through [`hermes_security::PathPolicy`] before touching the
//! filesystem. File contents are bounded, writes are atomic, patches must match
//! exactly once, and recursive searches stop at a fixed hit limit.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::ffi::OsStr;
use std::io::Read;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use hermes_security::PathPolicy;
use regex::Regex;
use serde_json::{Value, json};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Maximum number of bytes read from a single file.
const READ_FILE_MAX_BYTES: usize = 64 * 1024;

/// Default number of lines returned by `read_file`.
const READ_FILE_DEFAULT_LIMIT: usize = 2_000;

/// Maximum number of search hits returned by `search_files`.
const SEARCH_MAX_HITS: usize = 100;

/// Maximum size of one file inspected by `search_files`.
const SEARCH_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Maximum number of bytes returned for one matching `search_files` line.
const SEARCH_MAX_LINE_BYTES: usize = 2_048;

/// Maximum rendered output bytes returned by `search_files`.
const SEARCH_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum number of files visited by `search_files`.
const SEARCH_MAX_FILES: usize = 10_000;

/// Maximum total file bytes inspected by `search_files`.
const SEARCH_MAX_SCANNED_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum size of one file replaced by `patch_file`.
const PATCH_FILE_MAX_BYTES: u64 = 4 * 1024 * 1024;

/// Read a UTF-8 text file with stable line numbers.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReadFileTool;

impl ReadFileTool {
    /// Create a `read_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &str {
        "read_file"
    }

    fn description(&self) -> &str {
        "Read a text file inside the workspace, returning numbered lines with optional line offset and limit."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 1,
                    "description": "First 1-based line to return; 0 is treated as 1."
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "default": READ_FILE_DEFAULT_LIMIT,
                    "description": "Maximum number of lines to return."
                }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let offset = optional_usize(&args, "offset", 1)?.max(1);
        let limit = optional_usize(&args, "limit", READ_FILE_DEFAULT_LIMIT)?;
        if limit == 0 {
            return Err(ToolError::InvalidArguments(
                "'limit' must be greater than zero".to_owned(),
            )
            .into());
        }

        let (file, resolved) = ctx
            .path_policy
            .open_read_resolved(Path::new(&requested_path))?;
        let mut bytes = Vec::with_capacity(READ_FILE_MAX_BYTES + 1);
        let mut reader = file.take((READ_FILE_MAX_BYTES as u64) + 1);
        reader.read_to_end(&mut bytes)?;
        let file_truncated = bytes.len() > READ_FILE_MAX_BYTES;
        if file_truncated {
            bytes.truncate(READ_FILE_MAX_BYTES);
        }
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().collect();
        let start = offset.saturating_sub(1).min(lines.len());
        let requested_end = start.saturating_add(limit);
        let end = requested_end.min(lines.len());
        let limit_truncated = requested_end < lines.len();

        let mut output = String::new();
        let mut output_truncated = false;
        let mut lines_returned = 0_usize;
        for (relative_index, line) in lines[start..end].iter().enumerate() {
            let rendered = format!("{}\t{line}", start + relative_index + 1);
            let separator = usize::from(!output.is_empty());
            let needed = output
                .len()
                .saturating_add(separator)
                .saturating_add(rendered.len());
            if needed > READ_FILE_MAX_BYTES {
                output_truncated = true;
                if output.is_empty() {
                    output.push_str(truncate_to_char_boundary(&rendered, READ_FILE_MAX_BYTES));
                    lines_returned = 1;
                }
                break;
            }
            if separator == 1 {
                output.push('\n');
            }
            output.push_str(&rendered);
            lines_returned += 1;
        }

        let metadata = json!({
            "path": resolved.display().to_string(),
            "offset": offset,
            "limit": limit,
            "lines_returned": lines_returned,
            "truncated": file_truncated || limit_truncated || output_truncated,
            "file_truncated": file_truncated,
            "limit_truncated": limit_truncated,
            "output_truncated": output_truncated
        });
        Ok(ToolResult {
            output,
            is_error: false,
            metadata,
        })
    }
}

/// Write a complete file atomically inside the workspace.
#[derive(Debug, Clone, Copy, Default)]
pub struct WriteFileTool;

impl WriteFileTool {
    /// Create a `write_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for WriteFileTool {
    fn name(&self) -> &str {
        "write_file"
    }

    fn description(&self) -> &str {
        "Create or replace a workspace file atomically, creating missing parent directories."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "content": {
                    "type": "string",
                    "description": "Complete UTF-8 file content to write."
                }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let content = required_string(&args, "content")?;
        let outcome = ctx.path_policy.write_atomic_with_status(
            Path::new(&requested_path),
            content.as_bytes(),
            true,
        )?;

        let bytes_written = content.len();
        Ok(ToolResult {
            output: format!("wrote {bytes_written} bytes to {}", outcome.path.display()),
            is_error: false,
            metadata: json!({
                "path": outcome.path.display().to_string(),
                "bytes_written": bytes_written,
                "created": outcome.created
            }),
        })
    }
}

/// Replace one exact, unique text fragment in a workspace file.
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchFileTool;

impl PatchFileTool {
    /// Create a `patch_file` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for PatchFileTool {
    fn name(&self) -> &str {
        "patch_file"
    }

    fn description(&self) -> &str {
        "Replace one exact text occurrence in a workspace file; fails when the search text is missing or ambiguous."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Workspace-relative or confined absolute file path."
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text that must occur exactly once."
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text for the unique occurrence."
                }
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let requested_path = required_string(&args, "path")?;
        let (old_text, new_text) = patch_pair(&args)?;
        if old_text.is_empty() {
            return Err(
                ToolError::InvalidArguments("'old_text' must not be empty".to_owned()).into(),
            );
        }

        let (resolved, bytes_written) = ctx.path_policy.update_file_atomic_bounded(
            Path::new(&requested_path),
            PATCH_FILE_MAX_BYTES,
            |resolved, raw_bytes| {
                let original = std::str::from_utf8(raw_bytes).map_err(|_| {
                    HermesError::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "stream did not contain valid UTF-8",
                    ))
                })?;
                let occurrences = original.matches(&old_text).count();
                match occurrences {
                    0 => Err(ToolError::Execution(format!(
                        "search text was not found in {}",
                        resolved.display()
                    ))
                    .into()),
                    1 => Ok(original.replacen(&old_text, &new_text, 1).into_bytes()),
                    count => Err(ToolError::Execution(format!(
                        "search text occurs {count} times in {}; patch requires exactly one match",
                        resolved.display()
                    ))
                    .into()),
                }
            },
        )?;

        Ok(ToolResult {
            output: format!("patched {} (1 replacement)", resolved.display()),
            is_error: false,
            metadata: json!({
                "path": resolved.display().to_string(),
                "replacements": 1,
                "bytes_written": bytes_written
            }),
        })
    }
}

/// Search workspace files with a regular expression.
#[derive(Debug, Clone, Copy, Default)]
pub struct SearchFilesTool;

impl SearchFilesTool {
    /// Create a `search_files` tool.
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait::async_trait]
impl Tool for SearchFilesTool {
    fn name(&self) -> &str {
        "search_files"
    }

    fn description(&self) -> &str {
        "Recursively search for a regular expression inside workspace files, skipping .git, target, and node_modules."
    }

    fn toolset(&self) -> &str {
        "filesystem"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Rust regular expression matched against each line."
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "Workspace-relative file or directory to search."
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let pattern = patch_or_query_string(&args, "pattern", "query")?;
        let requested_path = optional_string(&args, "path", ".")?;
        let regex = Regex::new(&pattern).map_err(|error| {
            ToolError::InvalidArguments(format!("invalid search regex '{pattern}': {error}"))
        })?;
        let path_policy = ctx.path_policy.clone();
        let (root, hits, truncated) = tokio::task::spawn_blocking(move || -> HermesResult<_> {
            search_files_blocking(&path_policy, &requested_path, &regex)
        })
        .await
        .map_err(|error| {
            HermesError::Tool(format!("search_files worker task failed: {error}"))
        })??;

        Ok(ToolResult {
            output: hits.join("\n"),
            is_error: false,
            metadata: json!({
                "pattern": pattern,
                "path": root.display().to_string(),
                "hits": hits.len(),
                "truncated": truncated
            }),
        })
    }
}

/// Search files synchronously while enforcing visit, read, and output bounds.
fn search_files_blocking(
    path_policy: &PathPolicy,
    requested_path: &str,
    regex: &Regex,
) -> HermesResult<(PathBuf, Vec<String>, bool)> {
    let mut hits: Vec<String> = Vec::new();
    let mut truncated = false;
    let mut files_scanned: usize = 0;
    let mut bytes_scanned: u64 = 0;
    let mut output_bytes: usize = 0;
    let root = path_policy.walk_files_read(
        Path::new(requested_path),
        is_skipped_directory_name,
        |display_path, file| {
            files_scanned += 1;
            if files_scanned > SEARCH_MAX_FILES {
                truncated = true;
                return Ok(ControlFlow::Break(()));
            }
            let metadata = match file.metadata() {
                Ok(metadata) => metadata,
                Err(error) => {
                    tracing::warn!(
                        path = %display_path.display(),
                        %error,
                        "skipping search file with unreadable metadata"
                    );
                    return Ok(ControlFlow::Continue(()));
                }
            };
            if metadata.len() > SEARCH_MAX_FILE_BYTES {
                tracing::warn!(
                    path = %display_path.display(),
                    bytes = metadata.len(),
                    "skipping oversized search file"
                );
                return Ok(ControlFlow::Continue(()));
            }
            if bytes_scanned.saturating_add(metadata.len()) > SEARCH_MAX_SCANNED_BYTES {
                truncated = true;
                return Ok(ControlFlow::Break(()));
            }
            let mut bytes = Vec::new();
            let remaining = SEARCH_MAX_SCANNED_BYTES.saturating_sub(bytes_scanned);
            let read_limit = SEARCH_MAX_FILE_BYTES.min(remaining).saturating_add(1);
            if let Err(error) = file.take(read_limit).read_to_end(&mut bytes) {
                tracing::warn!(
                    path = %display_path.display(),
                    %error,
                    "skipping unreadable search file"
                );
                return Ok(ControlFlow::Continue(()));
            }
            if (bytes.len() as u64) > SEARCH_MAX_FILE_BYTES {
                tracing::warn!(
                    path = %display_path.display(),
                    bytes = bytes.len(),
                    "skipping search file that grew past size limit"
                );
                return Ok(ControlFlow::Continue(()));
            }
            bytes_scanned = bytes_scanned.saturating_add(bytes.len() as u64);
            if bytes_scanned > SEARCH_MAX_SCANNED_BYTES {
                truncated = true;
                return Ok(ControlFlow::Break(()));
            }
            let text = String::from_utf8_lossy(&bytes);
            for (line_index, line) in text.lines().enumerate() {
                if regex.is_match(line) {
                    let snippet = if line.len() > SEARCH_MAX_LINE_BYTES {
                        truncated = true;
                        Cow::Owned(format!(
                            "{}...",
                            &line[..line.floor_char_boundary(SEARCH_MAX_LINE_BYTES)]
                        ))
                    } else {
                        Cow::Borrowed(line)
                    };
                    let entry = format!("{}:{}:{snippet}", display_path.display(), line_index + 1);
                    let added = entry.len() + usize::from(!hits.is_empty());
                    if output_bytes.saturating_add(added) > SEARCH_MAX_OUTPUT_BYTES {
                        truncated = true;
                        return Ok(ControlFlow::Break(()));
                    }
                    output_bytes += added;
                    hits.push(entry);
                    if hits.len() >= SEARCH_MAX_HITS {
                        truncated = true;
                        return Ok(ControlFlow::Break(()));
                    }
                }
            }
            Ok(ControlFlow::Continue(()))
        },
    )?;
    Ok((root, hits, truncated))
}

/// Extract the required string field `key`.
fn required_string(args: &Value, key: &str) -> Result<String, ToolError> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a string")))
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

/// Extract an optional non-negative integer field.
fn optional_usize(args: &Value, key: &str, default: usize) -> Result<usize, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    let raw = args.get(key).and_then(Value::as_u64).ok_or_else(|| {
        ToolError::InvalidArguments(format!("'{key}' must be a non-negative integer"))
    })?;
    usize::try_from(raw)
        .map_err(|_| ToolError::InvalidArguments(format!("'{key}' is too large for this platform")))
}

/// Extract patch search/replacement text, accepting the legacy field aliases
/// `old_string`/`new_string` and `search`/`replace`.
fn patch_pair(args: &Value) -> Result<(String, String), ToolError> {
    for (old_key, new_key) in [
        ("old_text", "new_text"),
        ("old_string", "new_string"),
        ("search", "replace"),
    ] {
        if args.get(old_key).is_some() || args.get(new_key).is_some() {
            return Ok((
                required_string(args, old_key)?,
                required_string(args, new_key)?,
            ));
        }
    }
    Err(ToolError::InvalidArguments(
        "patch requires 'old_text' and 'new_text'".to_owned(),
    ))
}

/// Read a required string under `key` or its alias `alias`.
fn patch_or_query_string(args: &Value, key: &str, alias: &str) -> Result<String, ToolError> {
    if args.get(key).is_some() {
        required_string(args, key)
    } else {
        required_string(args, alias)
    }
}

/// Return `true` for directory names excluded from recursive searches.
fn is_skipped_directory_name(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|text| matches!(text, ".git" | "target" | "node_modules"))
}

/// Clip `value` to at most `max_len` bytes without splitting a UTF-8 code point.
fn truncate_to_char_boundary(value: &str, max_len: usize) -> &str {
    if value.len() <= max_len {
        return value;
    }
    let mut end = max_len;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_core::SessionId;
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{LocalTerminal, TerminalBackend};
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

    #[tokio::test]
    async fn search_files_truncates_long_lines_on_utf8_boundaries() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut line = String::from("needle ");
        while line.len() < SEARCH_MAX_LINE_BYTES - 1 {
            line.push('a');
        }
        line.push('é');
        while line.len() < 10_000 {
            line.push('b');
        }
        assert_eq!(line.len(), 10_000);
        std::fs::write(directory.path().join("long.txt"), line).unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        let prefix = "long.txt:1:";
        assert_eq!(result.metadata["hits"], 1);
        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output.starts_with(prefix));
        assert!(result.output.ends_with("..."));
        assert!(result.output.len() >= SEARCH_MAX_LINE_BYTES);
        assert!(result.output.len() <= SEARCH_MAX_LINE_BYTES + prefix.len() + 3);
    }

    #[tokio::test]
    async fn search_files_bounds_total_output_bytes() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let line = format!("needle {}", "x".repeat(1_993));
        assert_eq!(line.len(), 2_000);
        for index in 0..60 {
            std::fs::write(
                directory.path().join(format!("match-{index:02}.txt")),
                &line,
            )
            .unwrap();
        }

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();

        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output.len() <= SEARCH_MAX_OUTPUT_BYTES);
    }
}
