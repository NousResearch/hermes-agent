//! Workspace-confined filesystem tools.
//!
//! The tools in this module never trust caller paths directly: every read and
//! write is resolved through [`hermes_security::PathPolicy`] before touching the
//! filesystem. File contents are bounded, writes are atomic, patches must match
//! exactly once, and recursive searches stop at a fixed hit limit.

#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

use hermes_core::{HermesError, HermesResult};
use regex::Regex;
use serde_json::{Value, json};
use walkdir::WalkDir;

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Maximum number of bytes read from a single file.
const READ_FILE_MAX_BYTES: usize = 64 * 1024;

/// Default number of lines returned by `read_file`.
const READ_FILE_DEFAULT_LIMIT: usize = 2_000;

/// Maximum number of search hits returned by `search_files`.
const SEARCH_MAX_HITS: usize = 100;

/// Maximum size of one file inspected by `search_files`.
const SEARCH_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;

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

        let resolved = ctx.path_policy.check_read(Path::new(&requested_path))?;
        if !resolved.is_file() {
            return Err(ToolError::InvalidArguments(format!(
                "read target is not a regular file: {}",
                resolved.display()
            ))
            .into());
        }

        let file = File::open(&resolved)?;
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
        let resolved = ctx.path_policy.check_write(Path::new(&requested_path))?;
        let existed = resolved.exists();

        atomic_write(&resolved, content.as_bytes())?;

        let bytes_written = content.len();
        Ok(ToolResult {
            output: format!("wrote {bytes_written} bytes to {}", resolved.display()),
            is_error: false,
            metadata: json!({
                "path": resolved.display().to_string(),
                "bytes_written": bytes_written,
                "created": !existed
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

        let resolved = ctx.path_policy.check_write(Path::new(&requested_path))?;
        let original = std::fs::read_to_string(&resolved)?;
        let occurrences = original.matches(&old_text).count();
        match occurrences {
            0 => {
                return Err(ToolError::Execution(format!(
                    "search text was not found in {}",
                    resolved.display()
                ))
                .into());
            }
            1 => {}
            count => {
                return Err(ToolError::Execution(format!(
                    "search text occurs {count} times in {}; patch requires exactly one match",
                    resolved.display()
                ))
                .into());
            }
        }

        let patched = original.replacen(&old_text, &new_text, 1);
        atomic_write(&resolved, patched.as_bytes())?;

        Ok(ToolResult {
            output: format!("patched {} (1 replacement)", resolved.display()),
            is_error: false,
            metadata: json!({
                "path": resolved.display().to_string(),
                "replacements": 1,
                "bytes_written": patched.len()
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
        let root = ctx.path_policy.check_read(Path::new(&requested_path))?;
        let walker = WalkDir::new(&root)
            .follow_links(false)
            .into_iter()
            .filter_entry(|entry| entry.depth() == 0 || !is_skipped_directory(entry.path()));

        let mut hits: Vec<String> = Vec::new();
        let mut truncated = false;
        'walk: for entry in walker {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    tracing::warn!(%error, "skipping unreadable search entry");
                    continue;
                }
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let canonical = match ctx.path_policy.check_read(entry.path()) {
                Ok(path) => path,
                Err(error) => {
                    tracing::warn!(
                        path = %entry.path().display(),
                        %error,
                        "skipping search file outside confinement policy"
                    );
                    continue;
                }
            };
            let metadata = match std::fs::metadata(&canonical) {
                Ok(metadata) => metadata,
                Err(error) => {
                    tracing::warn!(
                        path = %canonical.display(),
                        %error,
                        "skipping search file with unreadable metadata"
                    );
                    continue;
                }
            };
            if metadata.len() > SEARCH_MAX_FILE_BYTES {
                tracing::warn!(
                    path = %canonical.display(),
                    bytes = metadata.len(),
                    "skipping oversized search file"
                );
                continue;
            }
            let bytes = match std::fs::read(&canonical) {
                Ok(bytes) => bytes,
                Err(error) => {
                    tracing::warn!(
                        path = %canonical.display(),
                        %error,
                        "skipping unreadable search file"
                    );
                    continue;
                }
            };
            let text = String::from_utf8_lossy(&bytes);
            let display_path = canonical
                .strip_prefix(ctx.path_policy.root())
                .unwrap_or(canonical.as_path());
            for (line_index, line) in text.lines().enumerate() {
                if regex.is_match(line) {
                    hits.push(format!(
                        "{}:{}:{line}",
                        display_path.display(),
                        line_index + 1
                    ));
                    if hits.len() >= SEARCH_MAX_HITS {
                        truncated = true;
                        break 'walk;
                    }
                }
            }
        }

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

/// Atomically replace `path` by writing a sibling temporary file and renaming
/// it into place.
fn atomic_write(path: &Path, contents: &[u8]) -> HermesResult<()> {
    let parent = path.parent().ok_or_else(|| {
        ToolError::Execution(format!("write target has no parent: {}", path.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    let temporary = parent.join(format!(".hermes-write-{}.tmp", uuid::Uuid::new_v4()));

    let result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();

    if result.is_err() {
        drop(std::fs::remove_file(&temporary));
    }
    result.map_err(HermesError::from)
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
fn is_skipped_directory(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| matches!(name, ".git" | "target" | "node_modules"))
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
