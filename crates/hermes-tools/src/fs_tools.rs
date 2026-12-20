//! Workspace-confined filesystem tools.
//!
//! The tools in this module never trust caller paths directly: every read and
//! write is resolved through [`hermes_security::PathPolicy`] before touching the
//! filesystem. File contents are bounded, writes are atomic, patches default to
//! one exact match, and recursive searches stop at fixed visit, read, and hit
//! limits.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesHome, HermesResult};
use hermes_security::{OutboundPathDenial, OutboundSafetyPolicy, PathPolicy, check_raw_path};
use regex::{Regex, RegexBuilder};
use serde_json::{Value, json};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Maximum number of bytes read from a single file for one completed output page.
const READ_FILE_MAX_BYTES: usize = 64 * 1024;

/// Maximum bytes scanned to count lines and collect one `read_file` page.
const MAX_READ_SCAN_BYTES: usize = 16 * 1024 * 1024;

/// Maximum bytes retained from one physical line.
const MAX_READ_LINE_BYTES: usize = 64 * 1024;

/// Default number of lines returned by `read_file`.
const READ_FILE_DEFAULT_LIMIT: usize = 2_000;

/// Maximum file size eligible for the bounded trailing-whitespace fuzzy patch pass.
const FUZZY_MAX_FILE_BYTES: usize = 2 * 1024 * 1024;

/// Maximum search text size eligible for the fuzzy patch pass.
const FUZZY_MAX_NEEDLE_BYTES: usize = 64 * 1024;

/// Maximum bytes accepted for a `search_files` glob pattern.
const GLOB_MAX_PATTERN_BYTES: usize = 256;

/// Maximum number of context lines returned around a `search_files` hit.
const SEARCH_MAX_CONTEXT_LINES: usize = 5;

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

/// Maximum direct sibling profiles discovered beneath one Hermes root.
const MAX_DISCOVERED_HERMES_PROFILES: usize = 256;

/// Workspace file-safety policy shared by read, write, patch, and search tools.
///
/// The workspace is always treated as an operator home so credential
/// directories such as `.ssh` cannot hide inside it. Hermes roots include the
/// authoritative active profile home, its base Hermes home, the workspace-local
/// `.hermes` tree, the configured `HERMES_HOME`, the default `$HOME/.hermes`,
/// and every direct sibling profile discovered under those roots.
pub(crate) fn file_safety_policy_for(
    workspace_root: &Path,
    hermes_home: &HermesHome,
) -> Result<OutboundSafetyPolicy, OutboundPathDenial> {
    let home = environment_path("HOME");
    let configured_hermes_home = environment_path("HERMES_HOME");
    let default_hermes_home = home.as_ref().map(|path| path.join(".hermes"));

    let mut homes = vec![workspace_root.to_path_buf()];
    if let Some(home) = home.as_ref() {
        homes.push(home.clone());
    }

    let mut hermes_roots = Vec::new();
    push_unique_hermes_root(&mut hermes_roots, workspace_root.join(".hermes"));
    let workspace_is_hermes_home = workspace_root
        .file_name()
        .is_some_and(|name| name == OsStr::new(".hermes"))
        || workspace_root_is_hermes_profile(workspace_root)
        || configured_hermes_home
            .as_ref()
            .is_some_and(|root| root.as_path() == workspace_root)
        || default_hermes_home
            .as_ref()
            .is_some_and(|root| root.as_path() == workspace_root);
    if workspace_is_hermes_home {
        push_unique_hermes_root(&mut hermes_roots, workspace_root.to_path_buf());
    }
    push_unique_hermes_root(&mut hermes_roots, hermes_home.root().to_path_buf());
    if let Some(base_root) = parent_hermes_base_root(hermes_home.root()) {
        push_unique_hermes_root(&mut hermes_roots, base_root);
    }
    if let Some(root) = configured_hermes_home.as_ref() {
        push_unique_hermes_root(&mut hermes_roots, root.clone());
        if let Some(base_root) = parent_hermes_base_root(root) {
            push_unique_hermes_root(&mut hermes_roots, base_root);
        }
    }
    if let Some(root) = default_hermes_home.as_ref() {
        push_unique_hermes_root(&mut hermes_roots, root.clone());
    }

    let discovery_roots = hermes_roots.clone();
    for root in discovery_roots {
        for profile in discover_direct_profiles(&root)? {
            push_unique_hermes_root(&mut hermes_roots, profile);
        }
    }

    Ok(OutboundSafetyPolicy::new(homes, hermes_roots))
}

fn environment_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn push_unique_hermes_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.iter().any(|root| root == &candidate) {
        roots.push(candidate);
    }
}

fn workspace_root_is_hermes_profile(workspace_root: &Path) -> bool {
    let components = workspace_root
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => Some(name),
            _ => None,
        })
        .collect::<Vec<_>>();
    components.windows(3).any(|window| {
        window[0] == OsStr::new(".hermes")
            && window[1] == OsStr::new("profiles")
            && !window[2].is_empty()
    })
}

/// Return the base Hermes home for a named profile root such as
/// `<base>/profiles/<name>`.
fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
    let profiles_dir = path.parent()?;
    if profiles_dir.file_name() == Some(OsStr::new("profiles")) {
        profiles_dir.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Discover the profiles directory and its direct children beneath one Hermes
/// root, failing closed on any filesystem error or excessive entry count.
fn discover_direct_profiles(root: &Path) -> Result<Vec<PathBuf>, OutboundPathDenial> {
    let profiles_dir = root.join("profiles");
    let entries = match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::symlink_metadata(&profiles_dir) {
                Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(Vec::new());
                }
                Ok(_) | Err(_) => return Err(OutboundPathDenial::IoError),
            }
        }
        Err(_) => return Err(OutboundPathDenial::IoError),
    };

    let mut profiles = vec![profiles_dir];
    let mut count = 0usize;
    for entry_result in entries {
        let entry = entry_result.map_err(|_| OutboundPathDenial::IoError)?;
        count += 1;
        if count > MAX_DISCOVERED_HERMES_PROFILES {
            return Err(OutboundPathDenial::IoError);
        }
        profiles.push(entry.path());
    }
    Ok(profiles)
}

fn anchor_requested_path(
    workspace_root: &Path,
    requested: &Path,
) -> Result<PathBuf, OutboundPathDenial> {
    check_raw_path(requested)?;
    if requested.is_absolute() {
        return Ok(requested.to_path_buf());
    }
    Ok(workspace_root.join(requested))
}

fn file_safety_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!("file-safety guard refused path: {denial}"))
}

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

        let anchored_path = anchor_requested_path(&ctx.workspace_root, Path::new(&requested_path))
            .map_err(file_safety_error)?;
        let (file, resolved) = {
            let safety_policy = file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home)
                .map_err(file_safety_error)?;
            safety_policy
                .check_read_path(&anchored_path)
                .map_err(file_safety_error)?;
            let (file, resolved) = ctx
                .path_policy
                .open_read_resolved(Path::new(&requested_path))?;
            safety_policy
                .check_read_path(&resolved)
                .map_err(file_safety_error)?;
            (file, resolved)
        };
        let page = read_file_page(file, offset, limit)?;

        let metadata = json!({
            "path": resolved.display().to_string(),
            "offset": offset,
            "limit": limit,
            "lines_returned": page.lines_returned,
            "total_lines": page.total_lines,
            "next_offset": page.next_offset,
            "truncated": page.scan_truncated || page.limit_truncated || page.output_truncated,
            "file_truncated": page.scan_truncated,
            "limit_truncated": page.limit_truncated,
            "output_truncated": page.output_truncated,
            "scan_truncated": page.scan_truncated
        });
        Ok(ToolResult {
            output: page.output,
            is_error: false,
            metadata,
        })
    }
}

/// One completed page of line-addressed output plus scan statistics.
struct ReadFilePage {
    output: String,
    lines_returned: usize,
    total_lines: usize,
    next_offset: Option<usize>,
    output_truncated: bool,
    limit_truncated: bool,
    scan_truncated: bool,
}

/// Status of one bounded physical-line read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineStatus {
    Eof,
    Complete,
    Overlong,
    ScanLimit,
}

/// Bytes consumed and status returned by [`read_line_bounded`].
struct LineRead {
    status: LineStatus,
    consumed: usize,
}

/// Stream a confined file line-by-line under scan, line, and output bounds.
fn read_file_page(file: File, offset: usize, limit: usize) -> HermesResult<ReadFilePage> {
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut output = String::new();
    let mut lines_returned = 0_usize;
    let mut output_truncated = false;
    let mut scan_truncated = false;
    let mut total_lines = 0_usize;
    let mut collected_end = offset.saturating_sub(1);
    let requested_end = offset.saturating_add(limit).saturating_sub(1);
    let mut bytes_scanned = 0_usize;

    loop {
        if bytes_scanned >= MAX_READ_SCAN_BYTES {
            if reader.fill_buf()?.is_empty() {
                break;
            }
            scan_truncated = true;
            break;
        }
        let remaining = MAX_READ_SCAN_BYTES.saturating_sub(bytes_scanned);
        let read = read_line_bounded(&mut reader, &mut line, MAX_READ_LINE_BYTES, remaining)?;
        bytes_scanned = bytes_scanned.saturating_add(read.consumed);
        match read.status {
            LineStatus::Eof => break,
            LineStatus::ScanLimit => {
                scan_truncated = true;
                break;
            }
            LineStatus::Complete | LineStatus::Overlong => {
                total_lines = total_lines.saturating_add(1);
                let line_number = total_lines;
                if line_number >= offset && line_number <= requested_end && !output_truncated {
                    let text = line_text(&line);
                    let rendered = format!("{line_number}\t{text}");
                    let separator = usize::from(!output.is_empty());
                    let needed = output
                        .len()
                        .saturating_add(separator)
                        .saturating_add(rendered.len());
                    if needed > READ_FILE_MAX_BYTES {
                        output_truncated = true;
                        if output.is_empty() {
                            output.push_str(truncate_to_char_boundary(
                                &rendered,
                                READ_FILE_MAX_BYTES,
                            ));
                            lines_returned = 1;
                            collected_end = line_number;
                        }
                    } else {
                        if separator == 1 {
                            output.push('\n');
                        }
                        output.push_str(&rendered);
                        lines_returned = lines_returned.saturating_add(1);
                        collected_end = line_number;
                    }
                }
            }
        }
    }

    let limit_truncated = total_lines > collected_end;
    let next_offset = limit_truncated.then_some(collected_end.saturating_add(1));
    Ok(ReadFilePage {
        output,
        lines_returned,
        total_lines,
        next_offset,
        output_truncated,
        limit_truncated,
        scan_truncated,
    })
}

/// Read one line with a hard per-line byte cap and a hard scan-byte cap.
///
/// Bytes past `max_line_bytes` are discarded without being buffered, so a
/// multi-gigabyte binary line cannot allocate or scan without bound.
fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_line_bytes: usize,
    max_scan_bytes: usize,
) -> std::io::Result<LineRead> {
    out.clear();
    let mut consumed = 0_usize;
    let mut overlong = false;
    loop {
        if consumed >= max_scan_bytes {
            if reader.fill_buf()?.is_empty() {
                let status = if overlong {
                    LineStatus::Overlong
                } else if out.is_empty() {
                    LineStatus::Eof
                } else {
                    LineStatus::Complete
                };
                return Ok(LineRead { status, consumed });
            }
            return Ok(LineRead {
                status: LineStatus::ScanLimit,
                consumed,
            });
        }
        let chunk = reader.fill_buf()?;
        if chunk.is_empty() {
            let status = if overlong {
                LineStatus::Overlong
            } else if out.is_empty() {
                LineStatus::Eof
            } else {
                LineStatus::Complete
            };
            return Ok(LineRead { status, consumed });
        }
        let newline = chunk.iter().position(|byte| *byte == b'\n');
        let chunk_take = newline.map_or(chunk.len(), |index| index.saturating_add(1));
        let allowed = max_scan_bytes.saturating_sub(consumed);
        let take = chunk_take.min(allowed);
        if !overlong {
            let room = max_line_bytes.saturating_sub(out.len());
            let copy = take.min(room);
            if copy > 0 {
                out.extend_from_slice(&chunk[..copy]);
            }
            if copy < chunk_take {
                overlong = true;
            }
        }
        reader.consume(take);
        consumed = consumed.saturating_add(take);
        if take < chunk_take {
            return Ok(LineRead {
                status: LineStatus::ScanLimit,
                consumed,
            });
        }
        if newline.is_some() {
            return Ok(LineRead {
                status: if overlong {
                    LineStatus::Overlong
                } else {
                    LineStatus::Complete
                },
                consumed,
            });
        }
    }
}

/// Decode one physical line without its `\n` or `\r\n` terminator.
fn line_text(line: &[u8]) -> Cow<'_, str> {
    let mut end = line.len();
    if end > 0 && line[end - 1] == b'\n' {
        end -= 1;
        if end > 0 && line[end - 1] == b'\r' {
            end -= 1;
        }
    }
    String::from_utf8_lossy(&line[..end])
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
        let anchored_path = anchor_requested_path(&ctx.workspace_root, Path::new(&requested_path))
            .map_err(file_safety_error)?;
        let safety_policy = file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home)
            .map_err(file_safety_error)?;
        safety_policy
            .check_write_path(&anchored_path)
            .map_err(file_safety_error)?;
        let resolved_target = ctx.path_policy.check_write(Path::new(&requested_path))?;
        safety_policy
            .check_write_path(&resolved_target)
            .map_err(file_safety_error)?;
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
        "Replace exact text in a workspace file; optionally replace every exact occurrence, or apply one unique trailing-whitespace-normalized match."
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
                    "description": "Exact text that must occur exactly once, or at least once with 'replace_all'."
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text."
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "Replace every exact occurrence instead of requiring exactly one."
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
        let replace_all = optional_bool(&args, "replace_all", false)?;
        let anchored_path = anchor_requested_path(&ctx.workspace_root, Path::new(&requested_path))
            .map_err(file_safety_error)?;

        let safety_policy = file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home)
            .map_err(file_safety_error)?;
        safety_policy
            .check_read_path(&anchored_path)
            .map_err(file_safety_error)?;
        safety_policy
            .check_write_path(&anchored_path)
            .map_err(file_safety_error)?;
        let resolved_target = ctx.path_policy.check_read(Path::new(&requested_path))?;
        safety_policy
            .check_read_path(&resolved_target)
            .map_err(file_safety_error)?;
        safety_policy
            .check_write_path(&resolved_target)
            .map_err(file_safety_error)?;

        let mut summary = None;
        let (resolved, bytes_written) = ctx.path_policy.update_file_atomic_bounded(
            Path::new(&requested_path),
            PATCH_FILE_MAX_BYTES,
            |resolved, raw_bytes| {
                safety_policy
                    .check_read_path(resolved)
                    .map_err(file_safety_error)?;
                safety_policy
                    .check_write_path(resolved)
                    .map_err(file_safety_error)?;
                let (updated, replacements, fuzzy) =
                    patch_contents(resolved, raw_bytes, &old_text, &new_text, replace_all)?;
                summary = Some((replacements, fuzzy));
                Ok(updated)
            },
        )?;
        let (replacements, fuzzy) = summary.unwrap_or((0, false));

        Ok(ToolResult {
            output: format!(
                "patched {} ({replacements} replacement{})",
                resolved.display(),
                if replacements == 1 { "" } else { "s" }
            ),
            is_error: false,
            metadata: json!({
                "path": resolved.display().to_string(),
                "replacements": replacements,
                "replace_all": replace_all,
                "fuzzy": fuzzy,
                "bytes_written": bytes_written
            }),
        })
    }
}

fn ensure_patched_size_within_limit(
    resolved: &Path,
    original_len: usize,
    removed_per_match: usize,
    added_per_match: usize,
    occurrences: usize,
) -> HermesResult<usize> {
    let next_len = removed_per_match
        .checked_mul(occurrences)
        .and_then(|removed| original_len.checked_sub(removed))
        .and_then(|remaining| {
            added_per_match
                .checked_mul(occurrences)
                .and_then(|added| remaining.checked_add(added))
        })
        .filter(|&len| u64::try_from(len).unwrap_or(u64::MAX) <= PATCH_FILE_MAX_BYTES);
    next_len.ok_or_else(|| {
        HermesError::Validation(format!(
            "write target '{}' exceeds the {PATCH_FILE_MAX_BYTES}-byte update limit",
            resolved.display()
        ))
    })
}

/// Apply exact replacement semantics first, then one bounded fuzzy pass.
fn patch_contents(
    resolved: &Path,
    raw_bytes: &[u8],
    old_text: &str,
    new_text: &str,
    replace_all: bool,
) -> HermesResult<(Vec<u8>, usize, bool)> {
    let original = std::str::from_utf8(raw_bytes).map_err(|_| {
        HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "stream did not contain valid UTF-8",
        ))
    })?;
    let occurrences = original.matches(old_text).count();
    if replace_all {
        if occurrences == 0 {
            return Err(not_found_error(resolved));
        }
        ensure_patched_size_within_limit(
            resolved,
            original.len(),
            old_text.len(),
            new_text.len(),
            occurrences,
        )?;
        return Ok((
            original.replace(old_text, new_text).into_bytes(),
            occurrences,
            false,
        ));
    }
    match occurrences {
        0 => fuzzy_patch(resolved, original, old_text, new_text),
        1 => {
            ensure_patched_size_within_limit(
                resolved,
                original.len(),
                old_text.len(),
                new_text.len(),
                1,
            )?;
            Ok((
                original.replacen(old_text, new_text, 1).into_bytes(),
                1,
                false,
            ))
        }
        count => Err(ToolError::Execution(format!(
            "search text occurs {count} times in {}; patch requires exactly one match",
            resolved.display()
        ))
        .into()),
    }
}

fn not_found_error(resolved: &Path) -> HermesError {
    ToolError::Execution(format!(
        "search text was not found in {}",
        resolved.display()
    ))
    .into()
}

/// Attempt one unique, line-aligned trailing-whitespace-normalized match.
fn fuzzy_patch(
    resolved: &Path,
    original: &str,
    old_text: &str,
    new_text: &str,
) -> HermesResult<(Vec<u8>, usize, bool)> {
    if original.len() > FUZZY_MAX_FILE_BYTES || old_text.len() > FUZZY_MAX_NEEDLE_BYTES {
        return Err(not_found_error(resolved));
    }
    let needle = NormalizedText::new(old_text).text;
    if needle.is_empty() {
        return Err(not_found_error(resolved));
    }
    let normalized = NormalizedText::new(original);
    let mut first = None;
    let mut matches = 0_usize;
    let mut cursor = 0_usize;
    while cursor <= normalized.text.len() {
        let Some(relative) = normalized.text[cursor..].find(&needle) else {
            break;
        };
        let start = cursor.saturating_add(relative);
        let end = start.saturating_add(needle.len());
        if is_line_aligned(&normalized.text, start, end) {
            matches = matches.saturating_add(1);
            if matches > 1 {
                break;
            }
            first = Some((start, end));
        }
        let Some(next_newline) = normalized.text[start..].find('\n') else {
            break;
        };
        cursor = start.saturating_add(next_newline).saturating_add(1);
    }
    if matches > 1 {
        return Err(ToolError::Execution(format!(
            "search text is ambiguous after trailing-whitespace normalization in {}; fuzzy patch requires exactly one match",
            resolved.display()
        ))
        .into());
    }
    let Some((start, end)) = first else {
        return Err(not_found_error(resolved));
    };
    let start_original = normalized.offsets[start];
    let end_original = original_match_end(&normalized, original, start_original, end);
    let capacity = ensure_patched_size_within_limit(
        resolved,
        original.len(),
        end_original.saturating_sub(start_original),
        new_text.len(),
        1,
    )?;
    let mut updated = String::with_capacity(capacity);
    updated.push_str(&original[..start_original]);
    updated.push_str(new_text);
    updated.push_str(&original[end_original..]);
    Ok((updated.into_bytes(), 1, true))
}

/// Normalized text plus the original byte offset of every normalized byte.
struct NormalizedText {
    text: String,
    offsets: Vec<usize>,
}

impl NormalizedText {
    fn new(original: &str) -> Self {
        let bytes = original.as_bytes();
        let mut normalized = Vec::with_capacity(bytes.len());
        let mut offsets = Vec::with_capacity(bytes.len());
        let mut line_start = 0_usize;
        while line_start < bytes.len() {
            let Some(relative) = bytes[line_start..].iter().position(|byte| *byte == b'\n') else {
                append_normalized_line(bytes, line_start, None, &mut normalized, &mut offsets);
                break;
            };
            let newline = line_start.saturating_add(relative);
            append_normalized_line(
                bytes,
                line_start,
                Some(newline),
                &mut normalized,
                &mut offsets,
            );
            line_start = newline.saturating_add(1);
        }
        let text = String::from_utf8(normalized)
            .unwrap_or_else(|error| String::from_utf8_lossy(&error.into_bytes()).into_owned());
        Self { text, offsets }
    }
}

fn append_normalized_line(
    bytes: &[u8],
    start: usize,
    newline: Option<usize>,
    text: &mut Vec<u8>,
    offsets: &mut Vec<usize>,
) {
    let mut content_end = newline.unwrap_or(bytes.len());
    if newline.is_some() && content_end > start && bytes[content_end - 1] == b'\r' {
        content_end = content_end.saturating_sub(1);
    }
    let mut trimmed_end = content_end;
    while trimmed_end > start && matches!(bytes[trimmed_end - 1], b' ' | b'\t') {
        trimmed_end = trimmed_end.saturating_sub(1);
    }
    for (relative, byte) in bytes[start..trimmed_end].iter().enumerate() {
        text.push(*byte);
        offsets.push(start.saturating_add(relative));
    }
    if let Some(newline_index) = newline {
        text.push(b'\n');
        offsets.push(newline_index);
    }
}

/// Require a fuzzy span to cover whole lines rather than line suffixes.
fn is_line_aligned(text: &str, start: usize, end: usize) -> bool {
    let start_aligned = start == 0 || text.as_bytes().get(start.saturating_sub(1)) == Some(&b'\n');
    let end_aligned = end == text.len()
        || text.as_bytes().get(end) == Some(&b'\n')
        || (end > start && text.as_bytes().get(end.saturating_sub(1)) == Some(&b'\n'));
    start_aligned && end_aligned
}

/// Map a normalized match end back to an original byte end, consuming trailing
/// spaces/tabs on the last matched line while preserving its LF or CRLF ending.
fn original_match_end(
    normalized: &NormalizedText,
    original: &str,
    start_original: usize,
    end: usize,
) -> usize {
    if end == 0 {
        return 0;
    }
    if end >= normalized.text.len() {
        return original.len();
    }
    if normalized.text.as_bytes().get(end) == Some(&b'\n') {
        let newline = normalized.offsets[end];
        if newline > start_original
            && original.as_bytes().get(newline.saturating_sub(1)) == Some(&b'\r')
        {
            return newline.saturating_sub(1);
        }
        return newline;
    }
    normalized.offsets[end.saturating_sub(1)]
        .saturating_add(1)
        .min(original.len())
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
        "Recursively search file contents or relative file paths, skipping .git, target, and node_modules."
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
                    "description": "Regular expression for content mode, or a glob for files mode."
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "Workspace-relative file or directory to search."
                },
                "target": {
                    "type": "string",
                    "enum": ["content", "files"],
                    "default": "content",
                    "description": "Search file contents or only matching relative file paths."
                },
                "file_glob": {
                    "type": "string",
                    "description": "Optional bounded glob filter such as '*.rs' or 'src/**/*.ts' (max 256 bytes)."
                },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": SEARCH_MAX_CONTEXT_LINES,
                    "default": 0,
                    "description": "Context lines before and after each content hit, clamped to 0-5."
                },
                "case_insensitive": {
                    "type": "boolean",
                    "default": false,
                    "description": "Match content case-insensitively."
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let pattern = patch_or_query_string(&args, "pattern", "query")?;
        let requested_path = optional_string(&args, "path", ".")?;
        let target = match optional_string(&args, "target", "content")?.as_str() {
            "content" => SearchTarget::Content,
            "files" => SearchTarget::Files,
            other => {
                return Err(ToolError::InvalidArguments(format!(
                    "unknown search target '{other}'; expected content or files"
                ))
                .into());
            }
        };
        let raw_file_glob = optional_string(&args, "file_glob", "")?;
        let file_glob = (!raw_file_glob.trim().is_empty())
            .then(|| GlobPattern::new(&raw_file_glob))
            .transpose()?;
        let context_lines =
            optional_usize(&args, "context_lines", 0)?.min(SEARCH_MAX_CONTEXT_LINES);
        let case_insensitive = optional_bool(&args, "case_insensitive", false)?;
        let spec = SearchSpec::new(target, &pattern, file_glob, context_lines, case_insensitive)?;
        let report_pattern = pattern.clone();
        let report_glob = raw_file_glob;
        let path_policy = ctx.path_policy.clone();
        let hermes_home = ctx.hermes_home.clone();
        let (root, hits, truncated, matched) =
            tokio::task::spawn_blocking(move || -> HermesResult<_> {
                search_files_blocking(&path_policy, &hermes_home, &requested_path, &spec)
            })
            .await
            .map_err(|error| {
                HermesError::Tool(format!("search_files worker task failed: {error}"))
            })??;

        Ok(ToolResult {
            output: hits.join("\n"),
            is_error: false,
            metadata: json!({
                "pattern": report_pattern,
                "path": root.display().to_string(),
                "target": match target {
                    SearchTarget::Content => "content",
                    SearchTarget::Files => "files"
                },
                "file_glob": if report_glob.is_empty() { Value::Null } else { Value::String(report_glob) },
                "context_lines": context_lines,
                "case_insensitive": case_insensitive,
                "hits": matched,
                "output_lines": hits.len(),
                "truncated": truncated
            }),
        })
    }
}

/// Which part of the workspace a search inspects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchTarget {
    Content,
    Files,
}

/// Immutable search configuration moved into the blocking worker.
struct SearchSpec {
    target: SearchTarget,
    regex: Option<Regex>,
    path_pattern: Option<GlobPattern>,
    file_glob: Option<GlobPattern>,
    context_lines: usize,
}

impl SearchSpec {
    fn new(
        target: SearchTarget,
        pattern: &str,
        file_glob: Option<GlobPattern>,
        context_lines: usize,
        case_insensitive: bool,
    ) -> HermesResult<Self> {
        let (regex, path_pattern) = match target {
            SearchTarget::Content => {
                let regex = RegexBuilder::new(pattern)
                    .case_insensitive(case_insensitive)
                    .build()
                    .map_err(|error| {
                        ToolError::InvalidArguments(format!(
                            "invalid search regex '{pattern}': {error}"
                        ))
                    })?;
                (Some(regex), None)
            }
            SearchTarget::Files => (None, Some(GlobPattern::new(pattern)?)),
        };
        Ok(Self {
            target,
            regex,
            path_pattern,
            file_glob,
            context_lines,
        })
    }
}

/// Bounded glob pattern compiled into an anchored regular expression.
struct GlobPattern {
    source: String,
    matcher: Regex,
}

impl GlobPattern {
    fn new(source: &str) -> Result<Self, ToolError> {
        if source.len() > GLOB_MAX_PATTERN_BYTES {
            return Err(ToolError::InvalidArguments(format!(
                "glob pattern exceeds the {GLOB_MAX_PATTERN_BYTES}-byte limit"
            )));
        }
        let matcher = Regex::new(&glob_to_regex(source)).map_err(|error| {
            ToolError::InvalidArguments(format!("invalid glob pattern '{source}': {error}"))
        })?;
        Ok(Self {
            source: source.to_owned(),
            matcher,
        })
    }

    fn matches(&self, relative_path: &str) -> bool {
        let normalized = relative_path.replace('\\', "/");
        if self.source.contains('/') {
            self.matcher.is_match(&normalized)
        } else {
            self.matcher
                .is_match(normalized.rsplit('/').next().unwrap_or(normalized.as_str()))
        }
    }
}

/// Convert a bounded glob to an anchored regex without external crates.
fn glob_to_regex(source: &str) -> String {
    let characters: Vec<char> = source.chars().collect();
    let mut regex = String::from("^");
    let mut literal = String::new();
    let mut index = 0_usize;
    while index < characters.len() {
        match characters[index] {
            '*' if characters.get(index.saturating_add(1)) == Some(&'*') => {
                flush_glob_literal(&mut regex, &mut literal);
                if characters.get(index.saturating_add(2)) == Some(&'/') {
                    regex.push_str("(?:.*/)?");
                    index = index.saturating_add(3);
                } else {
                    regex.push_str(".*");
                    index = index.saturating_add(2);
                }
            }
            '*' => {
                flush_glob_literal(&mut regex, &mut literal);
                regex.push_str("[^/]*");
                index = index.saturating_add(1);
            }
            '?' => {
                flush_glob_literal(&mut regex, &mut literal);
                regex.push_str("[^/]");
                index = index.saturating_add(1);
            }
            character => {
                literal.push(character);
                index = index.saturating_add(1);
            }
        }
    }
    flush_glob_literal(&mut regex, &mut literal);
    regex.push('$');
    regex
}

fn flush_glob_literal(pattern: &mut String, literal: &mut String) {
    if !literal.is_empty() {
        pattern.push_str(&regex::escape(literal.as_str()));
        literal.clear();
    }
}

/// Accumulated hit lines, match count, and bounded output accounting.
#[derive(Default)]
struct SearchResults {
    lines: Vec<String>,
    matched: usize,
    truncated: bool,
    output_bytes: usize,
}

impl SearchResults {
    /// Append one rendered hit/context line while enforcing the output budget.
    fn push_entry(
        &mut self,
        display_path: &Path,
        line_number: usize,
        line: &str,
    ) -> ControlFlow<()> {
        let snippet = if line.len() > SEARCH_MAX_LINE_BYTES {
            self.truncated = true;
            Cow::Owned(format!(
                "{}...",
                &line[..line.floor_char_boundary(SEARCH_MAX_LINE_BYTES)]
            ))
        } else {
            Cow::Borrowed(line)
        };
        let entry = format!("{}:{line_number}:{snippet}", display_path.display());
        let added = entry
            .len()
            .saturating_add(usize::from(!self.lines.is_empty()));
        if self.output_bytes.saturating_add(added) > SEARCH_MAX_OUTPUT_BYTES {
            self.truncated = true;
            return ControlFlow::Break(());
        }
        self.output_bytes = self.output_bytes.saturating_add(added);
        self.lines.push(entry);
        ControlFlow::Continue(())
    }

    fn record_match(&mut self) -> bool {
        self.matched = self.matched.saturating_add(1);
        if self.matched >= SEARCH_MAX_HITS {
            self.truncated = true;
            true
        } else {
            false
        }
    }
}

/// Search files synchronously while enforcing visit, read, and output bounds.
fn search_files_blocking(
    path_policy: &PathPolicy,
    hermes_home: &HermesHome,
    requested_path: &str,
    spec: &SearchSpec,
) -> HermesResult<(PathBuf, Vec<String>, bool, usize)> {
    let mut results = SearchResults::default();
    let mut files_scanned: usize = 0;
    let mut bytes_scanned: u64 = 0;
    let workspace_root = path_policy.root().to_path_buf();
    let safety_policy =
        file_safety_policy_for(&workspace_root, hermes_home).map_err(file_safety_error)?;
    let root = path_policy.walk_files_read(
        Path::new(requested_path),
        is_skipped_directory_name,
        |display_path, file| {
            let candidate = workspace_root.join(display_path);
            files_scanned = files_scanned.saturating_add(1);
            if files_scanned > SEARCH_MAX_FILES {
                results.truncated = true;
                return Ok(ControlFlow::Break(()));
            }
            if safety_policy.check_read_path(&candidate).is_err() {
                tracing::warn!(
                    path = %display_path.display(),
                    "skipping search file refused by file-safety guard"
                );
                return Ok(ControlFlow::Continue(()));
            }
            let relative = display_path.to_string_lossy().replace('\\', "/");
            if let Some(glob) = spec.file_glob.as_ref()
                && !glob.matches(&relative)
            {
                return Ok(ControlFlow::Continue(()));
            }
            match spec.target {
                SearchTarget::Files => Ok(search_files_only(&relative, spec, &mut results)),
                SearchTarget::Content => {
                    let Some(regex) = spec.regex.as_ref() else {
                        return Err(ToolError::Execution(
                            "content search regex was not initialized".to_owned(),
                        )
                        .into());
                    };
                    Ok(search_content_file(
                        display_path,
                        file,
                        spec,
                        regex,
                        &mut bytes_scanned,
                        &mut results,
                    ))
                }
            }
        },
    )?;
    Ok((root, results.lines, results.truncated, results.matched))
}

/// Match only relative paths for `target: "files"` without reading contents.
fn search_files_only(
    relative: &str,
    spec: &SearchSpec,
    results: &mut SearchResults,
) -> ControlFlow<()> {
    let Some(glob) = spec.path_pattern.as_ref() else {
        return ControlFlow::Break(());
    };
    if !glob.matches(relative) {
        return ControlFlow::Continue(());
    }
    let added = relative
        .len()
        .saturating_add(usize::from(!results.lines.is_empty()));
    if results.output_bytes.saturating_add(added) > SEARCH_MAX_OUTPUT_BYTES {
        results.truncated = true;
        return ControlFlow::Break(());
    }
    results.output_bytes = results.output_bytes.saturating_add(added);
    results.lines.push(relative.to_owned());
    if results.record_match() {
        return ControlFlow::Break(());
    }
    ControlFlow::Continue(())
}

/// Search one file's lines and append hits plus optional context lines.
fn search_content_file(
    display_path: &Path,
    file: File,
    spec: &SearchSpec,
    regex: &Regex,
    bytes_scanned: &mut u64,
    results: &mut SearchResults,
) -> ControlFlow<()> {
    let metadata = match file.metadata() {
        Ok(metadata) => metadata,
        Err(error) => {
            tracing::warn!(
                path = %display_path.display(),
                %error,
                "skipping search file with unreadable metadata"
            );
            return ControlFlow::Continue(());
        }
    };
    if metadata.len() > SEARCH_MAX_FILE_BYTES {
        tracing::warn!(
            path = %display_path.display(),
            bytes = metadata.len(),
            "skipping oversized search file"
        );
        return ControlFlow::Continue(());
    }
    if (*bytes_scanned).saturating_add(metadata.len()) > SEARCH_MAX_SCANNED_BYTES {
        results.truncated = true;
        return ControlFlow::Break(());
    }
    let mut bytes = Vec::new();
    let remaining = SEARCH_MAX_SCANNED_BYTES.saturating_sub(*bytes_scanned);
    let read_limit = SEARCH_MAX_FILE_BYTES.min(remaining).saturating_add(1);
    if let Err(error) = file.take(read_limit).read_to_end(&mut bytes) {
        tracing::warn!(
            path = %display_path.display(),
            %error,
            "skipping unreadable search file"
        );
        return ControlFlow::Continue(());
    }
    if (bytes.len() as u64) > SEARCH_MAX_FILE_BYTES {
        tracing::warn!(
            path = %display_path.display(),
            bytes = bytes.len(),
            "skipping search file that grew past size limit"
        );
        return ControlFlow::Continue(());
    }
    *bytes_scanned = (*bytes_scanned).saturating_add(bytes.len() as u64);
    if *bytes_scanned > SEARCH_MAX_SCANNED_BYTES {
        results.truncated = true;
        return ControlFlow::Break(());
    }
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let mut emitted_through: Option<usize> = None;
    for (index, line) in lines.iter().enumerate() {
        if !regex.is_match(line) {
            continue;
        }
        let hit_limit = results.record_match();
        let start = index.saturating_sub(spec.context_lines);
        let end = index
            .saturating_add(spec.context_lines)
            .min(lines.len().saturating_sub(1));
        let from = match emitted_through {
            Some(last) if last >= start => last.saturating_add(1),
            _ => start,
        };
        for line_index in from..=end {
            let Some(context) = lines.get(line_index) else {
                continue;
            };
            if results
                .push_entry(display_path, line_index.saturating_add(1), context)
                .is_break()
            {
                return ControlFlow::Break(());
            }
        }
        emitted_through = Some(end);
        if hit_limit {
            return ControlFlow::Break(());
        }
    }
    ControlFlow::Continue(())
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

/// Extract an optional boolean field, falling back to `default`.
fn optional_bool(args: &Value, key: &str, default: bool) -> Result<bool, ToolError> {
    if args.get(key).is_none_or(Value::is_null) {
        return Ok(default);
    }
    args.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| ToolError::InvalidArguments(format!("'{key}' must be a boolean")))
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
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use hermes_core::{HermesHome, SessionId};
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{LocalTerminal, TerminalBackend};
    use tempfile::TempDir;

    use super::*;

    fn context(root: &Path) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        context_with_home(root, home)
    }

    fn context_with_home(root: &Path, home: HermesHome) -> ToolContext {
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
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

    #[tokio::test]
    async fn read_file_pages_past_64_kib_and_reports_total_lines_and_next_offset() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let mut content = String::new();
        for index in 1..=3_000 {
            use std::fmt::Write as _;
            let _ = writeln!(content, "line-{index:04}-abcdefghijklmnop");
        }
        assert!(content.len() > 64 * 1024);
        std::fs::write(directory.path().join("large.txt"), content).unwrap();

        let result = ReadFileTool::new()
            .execute(
                json!({"path": "large.txt", "offset": 2_500, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        let expected = (2_500..=2_509)
            .map(|line| format!("{line}\tline-{line:04}-abcdefghijklmnop"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(result.output, expected);
        assert_eq!(result.metadata["lines_returned"], 10);
        assert_eq!(result.metadata["total_lines"], 3_000);
        assert_eq!(result.metadata["next_offset"], 2_510);

        let last_page = ReadFileTool::new()
            .execute(
                json!({"path": "large.txt", "offset": 2_995, "limit": 10}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(last_page.metadata["lines_returned"], 6);
        assert_eq!(last_page.metadata["total_lines"], 3_000);
        assert!(last_page.metadata["next_offset"].is_null());
    }

    #[tokio::test]
    async fn patch_file_replace_all_and_unique_trailing_whitespace_fuzzy_match() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("all.txt"), "foo foo foo").unwrap();
        let all = PatchFileTool::new()
            .execute(
                json!({
                    "path": "all.txt",
                    "old_text": "foo",
                    "new_text": "bar",
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(all.metadata["replacements"], 3);
        assert_eq!(
            std::fs::read_to_string(directory.path().join("all.txt")).unwrap(),
            "bar bar bar"
        );

        std::fs::write(
            directory.path().join("fuzzy.txt"),
            "let x = 1;   \nlet y = 2;\n",
        )
        .unwrap();
        let fuzzy = PatchFileTool::new()
            .execute(
                json!({
                    "path": "fuzzy.txt",
                    "old_text": "let x = 1;\nlet y = 2;",
                    "new_text": "let x = 1;\nlet z = 3;"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(fuzzy.metadata["fuzzy"], true);
        assert_eq!(fuzzy.metadata["replacements"], 1);
        assert_eq!(
            std::fs::read_to_string(directory.path().join("fuzzy.txt")).unwrap(),
            "let x = 1;\nlet z = 3;\n"
        );
    }

    #[tokio::test]
    async fn patch_file_rejects_ambiguous_trailing_whitespace_fuzzy_match() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("ambiguous.txt");
        std::fs::write(&path, "alpha   \nalpha\t\n").unwrap();
        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "ambiguous.txt",
                    "old_text": "alpha\n",
                    "new_text": "beta\n"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("ambiguous"), "{error}");
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "alpha   \nalpha\t\n"
        );
    }

    #[tokio::test]
    async fn search_files_files_mode_and_glob_content_context_and_case_insensitivity() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(directory.path().join("a.rs"), "needle").unwrap();
        std::fs::write(directory.path().join("b.txt"), "needle").unwrap();
        std::fs::create_dir(directory.path().join("nested")).unwrap();
        std::fs::write(directory.path().join("nested/c.rs"), "needle").unwrap();

        let files = SearchFilesTool::new()
            .execute(
                json!({"pattern": "*", "target": "files", "file_glob": "*.rs"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(files.metadata["target"], "files");
        assert_eq!(files.metadata["hits"], 2);
        assert!(files.output.contains("a.rs"));
        assert!(files.output.contains("nested/c.rs"));
        assert!(!files.output.contains("b.txt"));

        std::fs::write(
            directory.path().join("context.txt"),
            "before\nNEEDLE\nafter\n",
        )
        .unwrap();
        let content = SearchFilesTool::new()
            .execute(
                json!({
                    "pattern": "needle",
                    "path": "context.txt",
                    "case_insensitive": true,
                    "context_lines": 1
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(content.metadata["hits"], 1);
        assert_eq!(content.metadata["context_lines"], 1);
        assert_eq!(content.metadata["case_insensitive"], true);
        assert!(content.output.contains("before"));
        assert!(content.output.contains("NEEDLE"));
        assert!(content.output.contains("after"));
    }

    #[tokio::test]
    async fn patch_file_rejects_expanding_replace_all_and_oversized_update_without_allocating() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let path = directory.path().join("expand.txt");
        let original = "a".repeat(64);
        std::fs::write(&path, &original).unwrap();

        let err = PatchFileTool::new()
            .execute(
                json!({
                    "path": "expand.txt",
                    "old_text": "a",
                    "new_text": "b".repeat(128 * 1024),
                    "replace_all": true
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);

        let overflow = ensure_patched_size_within_limit(&path, 10, 1, usize::MAX, 10).unwrap_err();
        assert!(matches!(overflow, HermesError::Validation(_)), "{overflow}");

        let small = directory.path().join("small.txt");
        std::fs::write(&small, "ok").unwrap();
        let bounded_err = ctx
            .path_policy
            .update_file_atomic_bounded(Path::new("small.txt"), 16, |_, _| Ok(vec![b'x'; 32]))
            .unwrap_err();
        assert!(
            matches!(bounded_err, HermesError::Validation(_)),
            "{bounded_err}"
        );
        assert_eq!(std::fs::read_to_string(&small).unwrap(), "ok");
    }

    #[tokio::test]
    async fn patch_file_fuzzy_rejects_overlapping_matches_and_handles_eof_and_crlf() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());

        let overlap = directory.path().join("overlap.txt");
        std::fs::write(&overlap, "a\na\na\n").unwrap();
        let err = PatchFileTool::new()
            .execute(
                json!({
                    "path": "overlap.txt",
                    "old_text": "a\na ",
                    "new_text": "b\nb"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("ambiguous"), "{err}");
        assert_eq!(std::fs::read_to_string(&overlap).unwrap(), "a\na\na\n");

        let eof = directory.path().join("eof.txt");
        std::fs::write(&eof, "alpha   \nbeta   ").unwrap();
        let eof_res = PatchFileTool::new()
            .execute(
                json!({
                    "path": "eof.txt",
                    "old_text": "alpha\nbeta",
                    "new_text": "ALPHA\nBETA"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(eof_res.metadata["fuzzy"], true);
        assert_eq!(std::fs::read_to_string(&eof).unwrap(), "ALPHA\nBETA");

        let crlf = directory.path().join("crlf.txt");
        std::fs::write(&crlf, "one   \r\ntwo   \r\nthree\r\n").unwrap();
        let crlf_res = PatchFileTool::new()
            .execute(
                json!({
                    "path": "crlf.txt",
                    "old_text": "one\ntwo",
                    "new_text": "ONE\r\nTWO"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(crlf_res.metadata["fuzzy"], true);
        assert_eq!(
            std::fs::read_to_string(&crlf).unwrap(),
            "ONE\r\nTWO\r\nthree\r\n"
        );
    }

    fn assert_file_safety_error(error: &HermesError) {
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[tokio::test]
    async fn read_file_blocks_project_dotenv_and_device_paths_but_allows_templates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for name in [".env", ".env.local", ".envrc"] {
            std::fs::write(directory.path().join(name), "ordinary placeholder text").unwrap();
        }
        std::fs::write(
            directory.path().join(".env.example"),
            "PUBLIC_SETTING=example\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("notes.txt"), "ordinary notes\n").unwrap();

        for name in [".env", ".env.local", ".envrc"] {
            let error = ReadFileTool::new()
                .execute(json!({"path": name}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }
        for path in ["/dev/zero", "/proc/self/environ"] {
            let error = ReadFileTool::new()
                .execute(json!({"path": path}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }

        let template = ReadFileTool::new()
            .execute(json!({"path": ".env.example"}), &ctx)
            .await
            .unwrap();
        assert!(template.output.contains("PUBLIC_SETTING"));
        let notes = ReadFileTool::new()
            .execute(json!({"path": "notes.txt"}), &ctx)
            .await
            .unwrap();
        assert!(notes.output.contains("ordinary notes"));
    }

    #[tokio::test]
    async fn write_and_patch_block_credentials_shell_rc_and_pseudo_filesystems() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        for name in [".env", ".envrc", "id_rsa", ".bashrc"] {
            let error = WriteFileTool::new()
                .execute(json!({"path": name, "content": "alpha"}), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert!(!directory.path().join(name).exists(), "{name} was created");
        }
        let error = WriteFileTool::new()
            .execute(
                json!({"path": "/proc/sys/kernel", "content": "alpha"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_file_safety_error(&error);

        let template = directory.path().join(".env.example");
        std::fs::write(&template, "alpha\n").unwrap();
        let normal = directory.path().join("ordinary.txt");
        std::fs::write(&normal, "alpha\n").unwrap();
        for name in [".env", ".envrc", "id_rsa"] {
            std::fs::write(directory.path().join(name), "alpha").unwrap();
            let error = PatchFileTool::new()
                .execute(
                    json!({"path": name, "old_text": "alpha", "new_text": "beta"}),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert_eq!(
                std::fs::read_to_string(directory.path().join(name)).unwrap(),
                "alpha",
                "{name} changed"
            );
        }
        let error = PatchFileTool::new()
            .execute(
                json!({
                    "path": "/proc/sys/kernel",
                    "old_text": "alpha",
                    "new_text": "beta"
                }),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_file_safety_error(&error);

        std::fs::remove_file(&template).unwrap();
        let written = WriteFileTool::new()
            .execute(
                json!({"path": ".env.example", "content": "PUBLIC_SETTING=example"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(written.metadata["created"], true);
        let normal_written = WriteFileTool::new()
            .execute(json!({"path": "ordinary.txt", "content": "beta\n"}), &ctx)
            .await
            .unwrap();
        assert_eq!(normal_written.metadata["bytes_written"], 5);

        let template_patch = PatchFileTool::new()
            .execute(
                json!({
                    "path": ".env.example",
                    "old_text": "PUBLIC_SETTING=example",
                    "new_text": "PUBLIC_SETTING=sample"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(template_patch.metadata["replacements"], 1);
        let normal_patch = PatchFileTool::new()
            .execute(
                json!({"path": "ordinary.txt", "old_text": "beta", "new_text": "gamma"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(normal_patch.metadata["replacements"], 1);
        assert_eq!(std::fs::read_to_string(&normal).unwrap(), "gamma\n");
    }

    #[tokio::test]
    async fn search_files_skips_project_dotenv_but_searches_templates_and_sources() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        std::fs::write(
            directory.path().join(".env"),
            "needle ordinary placeholder text",
        )
        .unwrap();
        std::fs::write(
            directory.path().join(".env.example"),
            "template needle marker\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("main.rs"), "source needle marker\n").unwrap();

        let result = SearchFilesTool::new()
            .execute(json!({"pattern": "needle"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 2);
        assert!(result.output.contains(".env.example:1:"));
        assert!(result.output.contains("main.rs:1:"));
        assert!(
            !result.output.lines().any(|line| line.starts_with(".env:")),
            "{}",
            result.output
        );

        let files = SearchFilesTool::new()
            .execute(json!({"pattern": "*", "target": "files"}), &ctx)
            .await
            .unwrap();
        assert!(!files.output.lines().any(|line| line == ".env"));
        assert!(files.output.lines().any(|line| line == ".env.example"));
        assert!(files.output.lines().any(|line| line == "main.rs"));
    }

    #[tokio::test]
    async fn workspace_home_and_hermes_overlap_blocks_credentials_and_store_templates() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let files = [
            (".ssh/id_rsa", "needle private placeholder\n"),
            (".hermes/auth.json", "needle auth placeholder\n"),
            (
                ".hermes/profiles/sibling/auth.json",
                "needle sibling auth placeholder\n",
            ),
            (".ssh/.env.example", "needle template placeholder\n"),
            (
                ".hermes/vault/.env.example",
                "needle vault template placeholder\n",
            ),
            (".hermes/vault/secret.txt", "needle vault secret\n"),
            ("notes.txt", "needle ordinary note\n"),
        ];
        for (relative, content) in files {
            let path = directory.path().join(relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(path, content).unwrap();
        }

        for relative in [
            ".ssh/id_rsa",
            ".hermes/auth.json",
            ".hermes/profiles/sibling/auth.json",
        ] {
            let error = ReadFileTool::new()
                .execute(json!({ "path": relative }), &ctx)
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
        }
        for relative in [".ssh/.env.example", ".hermes/vault/.env.example"] {
            let error = WriteFileTool::new()
                .execute(
                    json!({ "path": relative, "content": "replacement\n" }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            let error = PatchFileTool::new()
                .execute(
                    json!({
                        "path": relative,
                        "old_text": "needle template placeholder",
                        "new_text": "replacement"
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert_file_safety_error(&error);
            assert_eq!(
                std::fs::read_to_string(directory.path().join(relative)).unwrap(),
                if relative.starts_with(".hermes") {
                    "needle vault template placeholder\n"
                } else {
                    "needle template placeholder\n"
                }
            );
        }

        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": "needle" }), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["hits"], 1);
        assert!(result.output.contains("notes.txt:1:"));
        for blocked in [
            "id_rsa",
            "auth.json",
            "profiles/sibling/auth.json",
            "vault/secret.txt",
        ] {
            assert!(!result.output.contains(blocked), "{}", result.output);
        }
    }

    #[tokio::test]
    async fn relative_tool_paths_are_anchored_to_workspace_not_process_cwd() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let relative = format!(
            "anchor-probe-{}-{}",
            std::process::id(),
            directory.path().file_name().unwrap().to_string_lossy()
        );
        let workspace_path = directory.path().join(&relative);
        std::fs::write(&workspace_path, "workspace contents\n").unwrap();

        #[cfg(unix)]
        let cwd_probe: Option<PathBuf> = std::env::current_dir().ok().and_then(|cwd| {
            let probe = cwd.join(&relative);
            let _ = std::fs::remove_file(&probe);
            std::os::unix::fs::symlink(directory.path().join("missing-process-cwd-target"), &probe)
                .ok()
                .map(|()| probe)
        });

        let read_result = ReadFileTool::new()
            .execute(json!({ "path": relative.clone() }), &ctx)
            .await;
        let write_result = WriteFileTool::new()
            .execute(
                json!({ "path": relative.clone(), "content": "updated workspace\n" }),
                &ctx,
            )
            .await;

        #[cfg(unix)]
        if let Some(probe) = cwd_probe.as_ref() {
            let _ = std::fs::remove_file(probe);
        }

        let read = read_result.unwrap();
        let write = write_result.unwrap();
        assert!(
            read.output.contains("workspace contents"),
            "{}",
            read.output
        );
        assert_eq!(write.metadata["bytes_written"], 18);
        assert_eq!(
            std::fs::read_to_string(&workspace_path).unwrap(),
            "updated workspace\n"
        );
    }

    fn assert_guard_error(result: HermesResult<ToolResult>, operation: &str) {
        match result {
            Ok(result) => panic!("{operation} unexpectedly succeeded: {}", result.output),
            Err(error) => {
                assert!(
                    matches!(&error, HermesError::Security(_)),
                    "{operation}: {error}"
                );
                assert!(
                    error.to_string().contains("file-safety guard refused path"),
                    "{operation}: {error}"
                );
            }
        }
    }

    async fn assert_blocked_everywhere(ctx: &ToolContext, path: &str) {
        assert_guard_error(
            ReadFileTool::new()
                .execute(json!({ "path": path }), ctx)
                .await,
            &format!("read_file({path})"),
        );
        assert_guard_error(
            WriteFileTool::new()
                .execute(
                    json!({ "path": path, "content": "placeholder replacement" }),
                    ctx,
                )
                .await,
            &format!("write_file({path})"),
        );
        assert_guard_error(
            PatchFileTool::new()
                .execute(
                    json!({
                        "path": path,
                        "old_text": "placeholder",
                        "new_text": "revised placeholder"
                    }),
                    ctx,
                )
                .await,
            &format!("patch_file({path})"),
        );
    }

    async fn assert_search_excludes(ctx: &ToolContext, pattern: &str, forbidden: &[&str]) {
        let result = SearchFilesTool::new()
            .execute(json!({ "pattern": pattern }), ctx)
            .await
            .unwrap();
        for &value in forbidden {
            assert!(
                !result.output.contains(value),
                "search exposed {value}: {}",
                result.output
            );
        }
    }

    async fn assert_fail_closed(ctx: &ToolContext, paths: &[&str]) {
        for &path in paths {
            assert_guard_error(
                ReadFileTool::new()
                    .execute(json!({ "path": path }), ctx)
                    .await,
                &format!("read_file({path})"),
            );
            assert_guard_error(
                WriteFileTool::new()
                    .execute(
                        json!({ "path": path, "content": "placeholder replacement" }),
                        ctx,
                    )
                    .await,
                &format!("write_file({path})"),
            );
            assert_guard_error(
                PatchFileTool::new()
                    .execute(
                        json!({
                            "path": path,
                            "old_text": "placeholder",
                            "new_text": "revised placeholder"
                        }),
                        ctx,
                    )
                    .await,
                &format!("patch_file({path})"),
            );
        }
        assert_guard_error(
            SearchFilesTool::new()
                .execute(json!({ "pattern": "needle" }), ctx)
                .await,
            "search_files",
        );
    }

    #[tokio::test]
    async fn custom_named_hermes_home_blocks_root_credentials_and_store_templates() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        assert_ne!(root.file_name(), Some(OsStr::new(".hermes")));
        std::fs::create_dir_all(root.join("vault")).unwrap();
        std::fs::write(root.join("auth.json"), "placeholder auth body\n").unwrap();
        std::fs::write(root.join("vault/.env.example"), "placeholder env example\n").unwrap();
        std::fs::write(root.join("notes.txt"), "ordinary needle\n").unwrap();
        let ctx = context_with_home(root, HermesHome::new(root, "default").unwrap());

        for path in ["auth.json", "vault/.env.example"] {
            assert_blocked_everywhere(&ctx, path).await;
        }

        let read = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(read.output.contains("ordinary needle"));

        let write = WriteFileTool::new()
            .execute(
                json!({ "path": "notes.txt", "content": "ordinary replacement needle\n" }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(
            write.metadata["bytes_written"],
            json!("ordinary replacement needle\n".len())
        );

        let patch = PatchFileTool::new()
            .execute(
                json!({
                    "path": "notes.txt",
                    "old_text": "replacement",
                    "new_text": "patched"
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(patch.metadata["replacements"], 1);

        let search = SearchFilesTool::new()
            .execute(json!({ "pattern": "patched" }), &ctx)
            .await
            .unwrap();
        assert!(search.output.contains("notes.txt:1:"));
        assert_search_excludes(&ctx, "placeholder", &["auth.json", ".env.example"]).await;
    }

    #[tokio::test]
    async fn custom_named_base_blocks_base_active_and_sibling_profile_credentials() {
        let directory = TempDir::new().unwrap();
        let base = directory.path().join("custom-home");
        let files = [
            ("auth.json", "placeholder-profile base auth\n"),
            (
                "profiles/work/auth.json",
                "placeholder-profile active auth\n",
            ),
            (
                "profiles/sibling/auth.json",
                "placeholder-profile sibling auth\n",
            ),
            (
                "profiles/sibling/vault/.env.example",
                "placeholder-profile sibling template\n",
            ),
            ("notes.txt", "ordinary profile note\n"),
        ];
        for (relative, content) in files {
            let path = base.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, content).unwrap();
        }
        let active = base.join("profiles/work");
        let ctx = context_with_home(&base, HermesHome::new(active.as_path(), "work").unwrap());

        for path in [
            "auth.json",
            "profiles/work/auth.json",
            "profiles/sibling/auth.json",
            "profiles/sibling/vault/.env.example",
        ] {
            assert_blocked_everywhere(&ctx, path).await;
        }

        let read = ReadFileTool::new()
            .execute(json!({ "path": "notes.txt" }), &ctx)
            .await
            .unwrap();
        assert!(read.output.contains("ordinary profile note"));
        assert_search_excludes(
            &ctx,
            "placeholder-profile",
            &["auth.json", ".env.example", "placeholder-profile"],
        )
        .await;
    }

    #[tokio::test]
    async fn sibling_profile_discovery_fails_closed_when_entry_limit_is_exceeded() {
        let directory = TempDir::new().unwrap();
        let root = directory.path();
        let profiles = root.join("profiles");
        std::fs::create_dir_all(profiles.join("sibling")).unwrap();
        for index in 0..MAX_DISCOVERED_HERMES_PROFILES {
            std::fs::write(
                profiles.join(format!("filler-{index:03}.txt")),
                "placeholder filler\n",
            )
            .unwrap();
        }
        std::fs::write(
            profiles.join("sibling/auth.json"),
            "placeholder sibling auth\n",
        )
        .unwrap();
        std::fs::write(root.join("notes.txt"), "ordinary needle\n").unwrap();
        let ctx = context(root);

        assert_fail_closed(&ctx, &["notes.txt", "profiles/sibling/auth.json"]).await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn sibling_profile_discovery_fails_closed_for_dangling_and_unreadable_dirs() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dangling_directory = TempDir::new().unwrap();
        let dangling_root = dangling_directory.path().join("custom-home");
        std::fs::create_dir_all(&dangling_root).unwrap();
        symlink(
            dangling_root.join("missing-profiles-target"),
            dangling_root.join("profiles"),
        )
        .unwrap();
        std::fs::write(dangling_root.join("notes.txt"), "ordinary needle\n").unwrap();
        let dangling_ctx = context_with_home(
            &dangling_root,
            HermesHome::new(dangling_root.as_path(), "default").unwrap(),
        );
        assert_fail_closed(&dangling_ctx, &["notes.txt", "profiles/sibling/auth.json"]).await;

        let unreadable_directory = TempDir::new().unwrap();
        let unreadable_root = unreadable_directory.path().join("custom-home");
        let profiles = unreadable_root.join("profiles");
        std::fs::create_dir_all(&profiles).unwrap();
        std::fs::write(unreadable_root.join("notes.txt"), "ordinary needle\n").unwrap();
        let unreadable_ctx = context_with_home(
            &unreadable_root,
            HermesHome::new(unreadable_root.as_path(), "default").unwrap(),
        );
        let original_permissions = std::fs::metadata(&profiles).unwrap().permissions();
        let mut blocked_permissions = original_permissions.clone();
        blocked_permissions.set_mode(0o000);
        std::fs::set_permissions(&profiles, blocked_permissions).unwrap();
        let read_dir_is_blocked = std::fs::read_dir(&profiles).is_err();

        if read_dir_is_blocked {
            let results = vec![
                (
                    "read_file",
                    ReadFileTool::new()
                        .execute(json!({ "path": "notes.txt" }), &unreadable_ctx)
                        .await,
                ),
                (
                    "write_file",
                    WriteFileTool::new()
                        .execute(
                            json!({
                                "path": "notes.txt",
                                "content": "placeholder replacement"
                            }),
                            &unreadable_ctx,
                        )
                        .await,
                ),
                (
                    "patch_file",
                    PatchFileTool::new()
                        .execute(
                            json!({
                                "path": "notes.txt",
                                "old_text": "ordinary",
                                "new_text": "revised"
                            }),
                            &unreadable_ctx,
                        )
                        .await,
                ),
                (
                    "search_files",
                    SearchFilesTool::new()
                        .execute(json!({ "pattern": "needle" }), &unreadable_ctx)
                        .await,
                ),
            ];
            std::fs::set_permissions(&profiles, original_permissions).unwrap();
            for (operation, result) in results {
                assert_guard_error(result, operation);
            }
        } else {
            std::fs::set_permissions(&profiles, original_permissions).unwrap();
        }
    }
}
