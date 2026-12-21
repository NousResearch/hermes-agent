//! Read-only planning and atomic application of agent-home imports.
//!
//! The importer accepts a narrow, source-specific view of another agent's home
//! directory and copies only instructions, memories, skills, and MCP
//! configuration into a Hermes home. Source symlinks, path escapes, oversized
//! files, and secret-bearing content fail closed. Planning never mutates the
//! filesystem; applying writes only planned items through an atomic `0600`
//! temporary file published by hard link when overwrite is disabled and by
//! rename only when replacement was explicitly requested.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::error::{HermesError, HermesResult};
use hermes_core::paths::ensure_private_dir;
use hermes_security::outbound_safety::{OutboundSafetyPolicy, OutboundUploadScanner};
use hermes_security::path::PathPolicy;
use hermes_security::redact::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

/// Default per-file byte ceiling (`1 MiB`).
const DEFAULT_MAX_FILE_BYTES: usize = 1_048_576;
/// Default candidate-file ceiling.
const DEFAULT_MAX_FILES: usize = 256;
/// Hard per-file byte ceiling (`4 MiB`).
const MAX_FILE_BYTES_HARD_CAP: usize = 4_194_304;
/// Hard candidate-file ceiling.
const MAX_FILES_HARD_CAP: usize = 1024;
/// Maximum directory depth inspected below an import source root.
const MAX_WALK_DEPTH: usize = 16;
/// Maximum number of filesystem entries inspected in one source walk.
const MAX_WALKED_ENTRIES: usize = 8_192;
/// Replacement used for raw MCP environment credentials.
const REDACTED_ENV_VALUE: &str = "${REDACTED_SECRET}";
/// Collision-checked sentinel opener used while protecting `${VAR}`
/// placeholders. Generated tokens contain spaces after the opener so a token
/// can never match the contiguous non-whitespace secret assignment value
/// recognized by [`Redactor`] or [`OutboundUploadScanner`].
const ENV_PLACEHOLDER_PREFIX: &str = "<";
/// Prefix for import temporary files.
const TEMP_PREFIX: &str = ".hermes-import-";
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A supported external agent home that can be imported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ImportSource {
    /// A Hermes profile home.
    HermesHome,
    /// A Claude Code home or project directory.
    ClaudeCode,
    /// An OpenAI Codex home or project directory.
    Codex,
    /// A Cursor home or project directory.
    Cursor,
    /// An OpenClaw home.
    OpenClaw,
}

impl ImportSource {
    /// Stable, lowercase identifier used in plans, logs, and configuration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HermesHome => "hermes-home",
            Self::ClaudeCode => "claude-code",
            Self::Codex => "codex",
            Self::Cursor => "cursor",
            Self::OpenClaw => "openclaw",
        }
    }
}

impl FromStr for ImportSource {
    type Err = HermesError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "hermes-home" | "hermes_home" | "hermes" | "home" => Ok(Self::HermesHome),
            "claude-code" | "claude_code" | "claude" | "claudecode" => Ok(Self::ClaudeCode),
            "codex" | "openai-codex" | "openai_codex" => Ok(Self::Codex),
            "cursor" => Ok(Self::Cursor),
            "openclaw" | "open-claw" | "open_claw" => Ok(Self::OpenClaw),
            _ => Err(HermesError::Validation(format!(
                "unsupported import source: {value}"
            ))),
        }
    }
}

impl std::fmt::Display for ImportSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The kind of portable artifact discovered in an external home.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ImportArtifactKind {
    /// Agent instructions or persona material.
    Instructions,
    /// Long-lived memories and memory notes.
    Memory,
    /// A skill file or its supporting assets.
    Skill,
    /// MCP server configuration.
    McpConfig,
}

impl ImportArtifactKind {
    /// Stable, lowercase identifier for this artifact kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Instructions => "instructions",
            Self::Memory => "memory",
            Self::Skill => "skill",
            Self::McpConfig => "mcp-config",
        }
    }
}

/// Options controlling discovery, safety checks, and writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportOptions {
    /// Plan without writing when `true`; this is the default.
    pub dry_run: bool,
    /// Replace an existing regular target file when `true`.
    pub overwrite: bool,
    /// Scrub detected secrets and continue instead of blocking their files.
    pub redact_secrets: bool,
    /// Maximum bytes read from any candidate source file.
    pub max_file_bytes: usize,
    /// Maximum number of candidate artifacts included in a plan.
    pub max_files: usize,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            dry_run: true,
            overwrite: false,
            redact_secrets: false,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
            max_files: DEFAULT_MAX_FILES,
        }
    }
}

impl ImportOptions {
    fn bounded(self) -> Self {
        Self {
            max_file_bytes: self.max_file_bytes.min(MAX_FILE_BYTES_HARD_CAP),
            max_files: self.max_files.min(MAX_FILES_HARD_CAP),
            ..self
        }
    }

    fn scan_limit(self) -> usize {
        self.max_file_bytes.max(1)
    }
}

/// The safety outcome for one planned artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ImportDisposition {
    /// The item is safe and would be written by a non-dry-run apply.
    Planned,
    /// The item was written by a non-dry-run apply.
    Written,
    /// A regular target already exists and overwriting was not requested.
    SkippedExists,
    /// Secret material was detected and the file was not imported.
    BlockedSecret {
        /// Number of independent secret findings.
        finding_count: usize,
    },
    /// A symlink, escaping path, or other unsafe filesystem shape was found.
    BlockedUnsafePath {
        /// Human-readable reason for the refusal.
        reason: String,
    },
    /// The source file exceeded the configured byte ceiling.
    BlockedOversized {
        /// Observed source size in bytes.
        bytes: u64,
    },
}

/// One discovered artifact and its planned or actual disposition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportItem {
    /// Artifact category.
    pub kind: ImportArtifactKind,
    /// Safe, slash-separated path relative to the source root.
    pub source_rel: String,
    /// Safe, slash-separated path relative to the target home.
    pub target_rel: String,
    /// SHA-256 of the exact bytes that would be written, or an empty string
    /// when no candidate bytes were produced.
    pub sha256: String,
    /// Number of exact candidate bytes.
    pub bytes: usize,
    /// Whether secret content was scrubbed before hashing.
    pub redacted: bool,
    /// Current safety or write disposition.
    pub disposition: ImportDisposition,
}

/// A read-only import plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportPlan {
    /// Source that was inspected.
    pub source: ImportSource,
    /// Discovered artifacts in deterministic walk order.
    pub items: Vec<ImportItem>,
    /// Number of items ready to be written.
    pub planned_count: usize,
    /// Number of existing targets that would be skipped.
    pub skipped_count: usize,
    /// Number of unsafe, secret-bearing, or oversized items.
    pub blocked_count: usize,
}

/// The result of applying an import plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportApplyReport {
    /// Source that was imported.
    pub source: ImportSource,
    /// Whether this run was a dry run.
    pub dry_run: bool,
    /// Items with their final dispositions.
    pub items: Vec<ImportItem>,
    /// Number of files atomically written.
    pub written_count: usize,
    /// Number of existing targets skipped.
    pub skipped_count: usize,
    /// Number of blocked items.
    pub blocked_count: usize,
}

/// Stateless importer entry point.
#[derive(Debug, Clone, Copy, Default)]
pub struct HomeImporter;

impl HomeImporter {
    /// Inspect `source_root` and return a deterministic, strictly read-only plan.
    ///
    /// # Errors
    ///
    /// Returns an error when the source root is missing, not a directory, a
    /// symlink, unreadable, or when a safe target cannot be determined.
    pub fn plan(
        source: ImportSource,
        source_root: &Path,
        target_home: &Path,
        options: &ImportOptions,
    ) -> HermesResult<ImportPlan> {
        let options = (*options).bounded();
        let canonical_source = canonical_source_root(source_root)?;
        let target = TargetContext::inspect(target_home)?;
        let policy = OutboundSafetyPolicy::new(
            [canonical_source.clone()],
            [canonical_source.join(".hermes")],
        );
        let scanner = OutboundUploadScanner::with_max_bytes(&policy, None, options.scan_limit())?;
        let source_policy = PathPolicy::new(canonical_source.clone())?;

        let mut pending = Vec::new();
        let pending_limit = options.max_files.saturating_mul(4).min(MAX_FILES_HARD_CAP);
        for entry in WalkDir::new(&canonical_source)
            .follow_links(false)
            .max_depth(MAX_WALK_DEPTH)
            .sort_by_file_name()
            .into_iter()
            .take(MAX_WALKED_ENTRIES)
        {
            if pending.len() >= pending_limit {
                break;
            }
            let entry = entry.map_err(|error| {
                HermesError::Io(std::io::Error::other(format!(
                    "walking import source failed: {error}"
                )))
            })?;
            if entry.depth() == 0 {
                continue;
            }

            let file_type = entry.file_type();
            if file_type.is_symlink() {
                let (source_rel, path_reason) = relative_or_lossy(entry.path(), &canonical_source);
                let kind =
                    classify(source, &source_rel).unwrap_or(ImportArtifactKind::Instructions);
                let reason =
                    path_reason.unwrap_or_else(|| "symbolic links are not imported".to_owned());
                pending.push(PendingEntry {
                    kind,
                    source_rel,
                    unsafe_reason: Some(reason),
                });
                continue;
            }
            if !file_type.is_file() {
                continue;
            }

            match relative_path(entry.path(), &canonical_source) {
                Ok(source_rel) => {
                    if let Some(kind) = classify(source, &source_rel) {
                        pending.push(PendingEntry {
                            kind,
                            source_rel,
                            unsafe_reason: None,
                        });
                    }
                }
                Err(reason) => {
                    let (source_rel, _) = relative_or_lossy(entry.path(), &canonical_source);
                    if let Some(kind) = classify(source, &source_rel) {
                        pending.push(PendingEntry {
                            kind,
                            source_rel,
                            unsafe_reason: Some(reason),
                        });
                    }
                }
            }
        }

        let mut items = Vec::new();
        for item in pending {
            if items.len() >= options.max_files {
                break;
            }
            let item = if let Some(reason) = item.unsafe_reason {
                blocked_item(
                    item.kind,
                    item.source_rel,
                    ImportDisposition::BlockedUnsafePath { reason },
                )
            } else {
                prepare_item(
                    item.kind,
                    &item.source_rel,
                    &target,
                    &source_policy,
                    &options,
                    &scanner,
                )?
                .item
            };
            items.push(item);
        }

        let (planned_count, skipped_count, blocked_count) = disposition_counts(&items);
        Ok(ImportPlan {
            source,
            items,
            planned_count,
            skipped_count,
            blocked_count,
        })
    }

    /// Apply an import atomically, honoring [`ImportOptions::dry_run`].
    ///
    /// With the default options this method performs zero filesystem mutations.
    ///
    /// # Errors
    ///
    /// Returns an error when planning fails, a target or parent is a symlink,
    /// the source changes between planning and writing, or an atomic write
    /// fails.
    pub fn apply(
        source: ImportSource,
        source_root: &Path,
        target_home: &Path,
        options: &ImportOptions,
    ) -> HermesResult<ImportApplyReport> {
        let options = (*options).bounded();
        let plan = Self::plan(source, source_root, target_home, &options)?;
        if options.dry_run {
            return Ok(ImportApplyReport {
                source,
                dry_run: true,
                items: plan.items,
                written_count: 0,
                skipped_count: plan.skipped_count,
                blocked_count: plan.blocked_count,
            });
        }

        let canonical_source = canonical_source_root(source_root)?;
        let target_root = prepare_target_root(target_home)?;
        let target = TargetContext {
            root: target_root.clone(),
        };
        let policy = OutboundSafetyPolicy::new(
            [canonical_source.clone()],
            [canonical_source.join(".hermes")],
        );
        let scanner = OutboundUploadScanner::with_max_bytes(&policy, None, options.scan_limit())?;
        let source_policy = PathPolicy::new(canonical_source.clone())?;

        let mut items = Vec::with_capacity(plan.items.len());
        let mut written_count = 0;
        let mut skipped_count = 0;
        let mut blocked_count = 0;

        for planned in plan.items {
            match planned.disposition.clone() {
                ImportDisposition::Planned => {
                    let PreparedArtifact { mut item, content } = prepare_item(
                        planned.kind,
                        &planned.source_rel,
                        &target,
                        &source_policy,
                        &options,
                        &scanner,
                    )?;

                    if item.disposition == ImportDisposition::Planned
                        && (item.sha256 != planned.sha256 || item.bytes != planned.bytes)
                    {
                        return Err(HermesError::Security(
                            "import source changed between plan and apply".to_owned(),
                        ));
                    }

                    match item.disposition.clone() {
                        ImportDisposition::Planned => {
                            match write_atomically(
                                &target_root,
                                &item.target_rel,
                                &content,
                                options.overwrite,
                            )? {
                                WriteOutcome::Written => {
                                    item.disposition = ImportDisposition::Written;
                                    written_count += 1;
                                }
                                WriteOutcome::SkippedExists => {
                                    item.disposition = ImportDisposition::SkippedExists;
                                    skipped_count += 1;
                                }
                            }
                        }
                        ImportDisposition::SkippedExists => skipped_count += 1,
                        ImportDisposition::BlockedSecret { .. }
                        | ImportDisposition::BlockedUnsafePath { .. }
                        | ImportDisposition::BlockedOversized { .. } => blocked_count += 1,
                        ImportDisposition::Written => {
                            return Err(HermesError::Validation(
                                "import preparation returned a written disposition".to_owned(),
                            ));
                        }
                    }
                    items.push(item);
                }
                ImportDisposition::SkippedExists => {
                    skipped_count += 1;
                    items.push(planned);
                }
                ImportDisposition::BlockedSecret { .. }
                | ImportDisposition::BlockedUnsafePath { .. }
                | ImportDisposition::BlockedOversized { .. } => {
                    blocked_count += 1;
                    items.push(planned);
                }
                ImportDisposition::Written => {
                    return Err(HermesError::Validation(
                        "import plan contained an already-written item".to_owned(),
                    ));
                }
            }
        }

        Ok(ImportApplyReport {
            source,
            dry_run: false,
            items,
            written_count,
            skipped_count,
            blocked_count,
        })
    }
}

/// A discovered source entry awaiting safety checks.
struct PendingEntry {
    kind: ImportArtifactKind,
    source_rel: String,
    unsafe_reason: Option<String>,
}

/// Canonical target root used for path validation.
struct TargetContext {
    root: PathBuf,
}

impl TargetContext {
    fn inspect(target_home: &Path) -> HermesResult<Self> {
        if target_home.as_os_str().is_empty() {
            return Err(HermesError::Validation(
                "target home must not be empty".to_owned(),
            ));
        }
        let absolute = if target_home.is_absolute() {
            target_home.to_path_buf()
        } else {
            std::env::current_dir()?.join(target_home)
        };
        match fs::symlink_metadata(&absolute) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink target home: {}",
                        absolute.display()
                    )));
                }
                if !metadata.is_dir() {
                    return Err(HermesError::Validation(format!(
                        "target home is not a directory: {}",
                        absolute.display()
                    )));
                }
                Ok(Self {
                    root: fs::canonicalize(&absolute)?,
                })
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(Self { root: absolute })
            }
            Err(error) => Err(error.into()),
        }
    }
}

/// Exact candidate bytes plus their public descriptor.
struct PreparedArtifact {
    item: ImportItem,
    content: Vec<u8>,
}

/// Result of publishing one temporary import file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WriteOutcome {
    /// The target file was created or replaced.
    Written,
    /// A concurrently created target existed and was left untouched.
    SkippedExists,
}

fn canonical_source_root(source_root: &Path) -> HermesResult<PathBuf> {
    let metadata = match fs::symlink_metadata(source_root) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(HermesError::Validation(format!(
                "import source does not exist: {}",
                source_root.display()
            )));
        }
        Err(error) => return Err(error.into()),
    };
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink import source: {}",
            source_root.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(format!(
            "import source is not a directory: {}",
            source_root.display()
        )));
    }
    let canonical = fs::canonicalize(source_root)?;
    if !fs::symlink_metadata(&canonical)?.is_dir() {
        return Err(HermesError::Validation(format!(
            "import source is not a directory: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn prepare_target_root(target_home: &Path) -> HermesResult<PathBuf> {
    ensure_private_dir(target_home)?;
    let canonical = fs::canonicalize(target_home)?;
    let metadata = fs::symlink_metadata(&canonical)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe target home: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

fn blocked_artifact(
    kind: ImportArtifactKind,
    source_rel: &str,
    disposition: ImportDisposition,
) -> PreparedArtifact {
    PreparedArtifact {
        item: blocked_item(kind, source_rel.to_owned(), disposition),
        content: Vec::new(),
    }
}

enum CandidateText {
    Ready(String),
    Blocked(PreparedArtifact),
}

fn read_candidate_text(
    kind: ImportArtifactKind,
    source_rel: &str,
    source_policy: &PathPolicy,
    max_file_bytes: usize,
) -> HermesResult<CandidateText> {
    let file = match source_policy.open_read_resolved(Path::new(source_rel)) {
        Ok((file, _resolved)) => file,
        Err(HermesError::Security(reason)) => {
            return Ok(CandidateText::Blocked(blocked_artifact(
                kind,
                source_rel,
                ImportDisposition::BlockedUnsafePath {
                    reason: format!("source file failed secure open: {reason}"),
                },
            )));
        }
        Err(error) => return Err(error),
    };
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Ok(CandidateText::Blocked(blocked_artifact(
            kind,
            source_rel,
            ImportDisposition::BlockedUnsafePath {
                reason: "source is not a regular file".to_owned(),
            },
        )));
    }
    if metadata.len() > max_file_bytes as u64 {
        return Ok(CandidateText::Blocked(blocked_artifact(
            kind,
            source_rel,
            ImportDisposition::BlockedOversized {
                bytes: metadata.len(),
            },
        )));
    }

    let source_bytes = read_bounded(file, max_file_bytes)?;
    if source_bytes.len() > max_file_bytes {
        return Ok(CandidateText::Blocked(blocked_artifact(
            kind,
            source_rel,
            ImportDisposition::BlockedOversized {
                bytes: source_bytes.len() as u64,
            },
        )));
    }
    let Ok(source_text) = String::from_utf8(source_bytes) else {
        return Ok(CandidateText::Blocked(blocked_artifact(
            kind,
            source_rel,
            ImportDisposition::BlockedUnsafePath {
                reason: "import candidates must be valid UTF-8".to_owned(),
            },
        )));
    };
    Ok(CandidateText::Ready(source_text))
}

fn prepare_item(
    kind: ImportArtifactKind,
    source_rel: &str,
    target: &TargetContext,
    source_policy: &PathPolicy,
    options: &ImportOptions,
    scanner: &OutboundUploadScanner<'_>,
) -> HermesResult<PreparedArtifact> {
    let target_rel = target_rel_for(kind, source_rel);
    let target_disposition = target_disposition(&target.root, &target_rel, options.overwrite)?;
    if matches!(
        &target_disposition,
        ImportDisposition::BlockedUnsafePath { .. }
    ) {
        return Ok(blocked_artifact(kind, source_rel, target_disposition));
    }

    let source_text =
        match read_candidate_text(kind, source_rel, source_policy, options.max_file_bytes)? {
            CandidateText::Ready(text) => text,
            CandidateText::Blocked(artifact) => return Ok(artifact),
        };

    let scan_text = scan_safe_text(kind, &source_text);
    let scan_failed = scanner.scan_bytes(scan_text.as_bytes()).is_err();
    let redactor_changed = Redactor::redact_text(&scan_text, None) != scan_text;
    let mcp_findings = if kind == ImportArtifactKind::McpConfig {
        mcp_env_secret_count(&source_text, source_rel)
    } else {
        0
    };
    let finding_count = mcp_findings.max(usize::from(scan_failed || redactor_changed));

    if finding_count > 0 && !options.redact_secrets {
        return Ok(PreparedArtifact {
            item: ImportItem {
                kind,
                source_rel: source_rel.to_owned(),
                target_rel,
                sha256: String::new(),
                bytes: 0,
                redacted: false,
                disposition: ImportDisposition::BlockedSecret { finding_count },
            },
            content: Vec::new(),
        });
    }

    let (mut working, _) = if finding_count > 0 && kind == ImportArtifactKind::McpConfig {
        scrub_mcp_env_secrets(&source_text, source_rel)
    } else {
        (source_text.clone(), 0)
    };
    let (protected, placeholders) = if kind == ImportArtifactKind::McpConfig {
        protect_env_placeholders(&working)
    } else {
        (working.clone(), Vec::new())
    };
    working = restore_env_placeholders(Redactor::redact_text(&protected, None), &placeholders);

    let post_scan_text = scan_safe_text(kind, &working);
    let post_scan_failed = scanner.scan_bytes(post_scan_text.as_bytes()).is_err();
    let post_mcp_findings = if kind == ImportArtifactKind::McpConfig {
        mcp_env_secret_count(&working, source_rel)
    } else {
        0
    };
    if post_scan_failed || post_mcp_findings > 0 {
        return Ok(PreparedArtifact {
            item: ImportItem {
                kind,
                source_rel: source_rel.to_owned(),
                target_rel,
                sha256: String::new(),
                bytes: 0,
                redacted: working != source_text,
                disposition: ImportDisposition::BlockedSecret {
                    finding_count: finding_count.max(post_mcp_findings).max(1),
                },
            },
            content: Vec::new(),
        });
    }

    let content = working.into_bytes();
    let redacted = content.as_slice() != source_text.as_bytes();
    Ok(PreparedArtifact {
        item: ImportItem {
            kind,
            source_rel: source_rel.to_owned(),
            target_rel,
            sha256: sha256_hex(&content),
            bytes: content.len(),
            redacted,
            disposition: target_disposition,
        },
        content,
    })
}

fn blocked_item(
    kind: ImportArtifactKind,
    source_rel: String,
    disposition: ImportDisposition,
) -> ImportItem {
    ImportItem {
        kind,
        target_rel: target_rel_for(kind, &source_rel),
        source_rel,
        sha256: String::new(),
        bytes: 0,
        redacted: false,
        disposition,
    }
}

fn disposition_counts(items: &[ImportItem]) -> (usize, usize, usize) {
    let mut planned = 0;
    let mut skipped = 0;
    let mut blocked = 0;
    for item in items {
        match &item.disposition {
            ImportDisposition::Planned => planned += 1,
            ImportDisposition::SkippedExists | ImportDisposition::Written => skipped += 1,
            ImportDisposition::BlockedSecret { .. }
            | ImportDisposition::BlockedUnsafePath { .. }
            | ImportDisposition::BlockedOversized { .. } => blocked += 1,
        }
    }
    (planned, skipped, blocked)
}

fn target_rel_for(kind: ImportArtifactKind, source_rel: &str) -> String {
    match kind {
        ImportArtifactKind::McpConfig => format!("mcp/{source_rel}"),
        ImportArtifactKind::Instructions
        | ImportArtifactKind::Memory
        | ImportArtifactKind::Skill => source_rel.to_owned(),
    }
}

fn target_disposition(
    target_root: &Path,
    target_rel: &str,
    overwrite: bool,
) -> HermesResult<ImportDisposition> {
    let target_path = target_path(target_root, target_rel)?;
    if let Some(parent) = target_path.parent() {
        let relative_parent = parent
            .strip_prefix(target_root)
            .map_err(|_| HermesError::Security("target path escaped the target home".to_owned()))?;
        let mut current = target_root.to_path_buf();
        for component in relative_parent.components() {
            let Component::Normal(part) = component else {
                return Err(HermesError::Security(
                    "target path contains an unsafe component".to_owned(),
                ));
            };
            current.push(part);
            match fs::symlink_metadata(&current) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    return Ok(ImportDisposition::BlockedUnsafePath {
                        reason: format!("target parent is a symlink: {}", current.display()),
                    });
                }
                Ok(metadata) if !metadata.is_dir() => {
                    return Ok(ImportDisposition::BlockedUnsafePath {
                        reason: format!("target parent is not a directory: {}", current.display()),
                    });
                }
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                Err(error) => return Err(error.into()),
            }
        }
    }

    match fs::symlink_metadata(&target_path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Ok(ImportDisposition::BlockedUnsafePath {
                reason: format!("target is a symlink: {}", target_path.display()),
            })
        }
        Ok(metadata) if metadata.is_file() => {
            if overwrite {
                Ok(ImportDisposition::Planned)
            } else {
                Ok(ImportDisposition::SkippedExists)
            }
        }
        Ok(_) => Ok(ImportDisposition::BlockedUnsafePath {
            reason: format!("target is not a regular file: {}", target_path.display()),
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(ImportDisposition::Planned)
        }
        Err(error) => Err(error.into()),
    }
}

fn target_path(target_root: &Path, target_rel: &str) -> HermesResult<PathBuf> {
    validate_relative(target_rel)?;
    Ok(target_root.join(target_rel))
}

fn validate_relative(relative: &str) -> HermesResult<()> {
    if relative.is_empty() {
        return Err(HermesError::Security(
            "relative path must not be empty".to_owned(),
        ));
    }
    let path = Path::new(relative);
    if path.is_absolute() {
        return Err(HermesError::Security(format!(
            "absolute paths are not allowed: {relative}"
        )));
    }
    let mut saw_component = false;
    for component in path.components() {
        match component {
            Component::Normal(part) => {
                let part = part.to_str().ok_or_else(|| {
                    HermesError::Security("relative path is not valid UTF-8".to_owned())
                })?;
                validate_component(part)?;
                saw_component = true;
            }
            _ => {
                return Err(HermesError::Security(format!(
                    "unsafe relative path component in: {relative}"
                )));
            }
        }
    }
    if !saw_component {
        return Err(HermesError::Security(
            "relative path must contain a normal component".to_owned(),
        ));
    }
    Ok(())
}

fn validate_component(component: &str) -> HermesResult<()> {
    if component.is_empty()
        || component == "."
        || component == ".."
        || component.chars().any(is_forbidden_path_char)
    {
        return Err(HermesError::Security(format!(
            "unsafe path component: {component}"
        )));
    }
    Ok(())
}

fn is_forbidden_path_char(character: char) -> bool {
    character == '\0'
        || character.is_control()
        || matches!(
            character,
            '\u{061c}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn relative_path(path: &Path, root: &Path) -> Result<String, String> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| "source path escaped the source root".to_owned())?;
    let mut parts = Vec::new();
    for component in relative.components() {
        match component {
            Component::Normal(part) => {
                let part = part
                    .to_str()
                    .ok_or_else(|| "source path is not valid UTF-8".to_owned())?;
                validate_component(part).map_err(|error| error.to_string())?;
                parts.push(part);
            }
            _ => return Err("source path contains an unsafe component".to_owned()),
        }
    }
    if parts.is_empty() {
        return Err("source path is empty".to_owned());
    }
    Ok(parts.join("/"))
}

fn relative_or_lossy(path: &Path, root: &Path) -> (String, Option<String>) {
    match relative_path(path, root) {
        Ok(relative) => (relative, None),
        Err(reason) => (
            path.strip_prefix(root).map_or_else(
                |_| ".".to_owned(),
                |relative| relative.to_string_lossy().replace('\\', "/"),
            ),
            Some(reason),
        ),
    }
}

fn classify(source: ImportSource, relative: &str) -> Option<ImportArtifactKind> {
    let lower = relative.replace('\\', "/").to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or_default();
    let root_level = !lower.contains('/');

    if lower.starts_with("skills/")
        || lower.starts_with(".claude/skills/")
        || lower.starts_with(".cursor/skills/")
        || lower.starts_with(".openclaw/skills/")
    {
        return Some(ImportArtifactKind::Skill);
    }
    if file_name == "memory.md"
        || lower.starts_with("memories/")
        || lower.starts_with("memory/")
        || lower.starts_with(".claude/memories/")
        || lower.starts_with(".cursor/memories/")
    {
        return Some(ImportArtifactKind::Memory);
    }
    if lower == ".cursorrules"
        || (lower.starts_with(".cursor/rules/")
            && Path::new(file_name).extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("mdc")
            }))
    {
        return Some(ImportArtifactKind::Instructions);
    }
    if is_mcp_config(source, &lower, file_name, root_level) {
        return Some(ImportArtifactKind::McpConfig);
    }

    let instructions: &[&str] = match source {
        ImportSource::HermesHome => &["soul.md", "agents.md", "hermes.md", "claude.md"],
        ImportSource::ClaudeCode => &["claude.md", "agents.md", "claude.local.md"],
        ImportSource::Codex => &["agents.md", "codex.md", "instructions.md"],
        ImportSource::Cursor => &[".cursorrules", "agents.md", "claude.md", "cursor.md"],
        ImportSource::OpenClaw => &["soul.md", "agents.md", "claude.md", "openclaw.md"],
    };
    if root_level && instructions.contains(&file_name) {
        return Some(ImportArtifactKind::Instructions);
    }
    if matches!(
        lower.as_str(),
        ".openclaw/soul.md"
            | ".openclaw/agents.md"
            | ".openclaw/claude.md"
            | ".claude/claude.md"
            | ".codex/agents.md"
    ) {
        return Some(ImportArtifactKind::Instructions);
    }
    None
}

fn is_mcp_config(_source: ImportSource, lower: &str, file_name: &str, root_level: bool) -> bool {
    let named = matches!(
        file_name,
        ".mcp.json"
            | "mcp.json"
            | "mcp.yaml"
            | "mcp.yml"
            | "mcp.toml"
            | "settings.json"
            | "config.yaml"
            | "config.yml"
            | "config.toml"
            | "openclaw.json"
    );
    if !named {
        return false;
    }
    root_level
        || lower.starts_with(".cursor/")
        || lower.starts_with(".claude/")
        || lower.starts_with(".codex/")
        || lower.starts_with(".openclaw/")
}

fn read_bounded(file: fs::File, max_bytes: usize) -> HermesResult<Vec<u8>> {
    let limit = u64::try_from(max_bytes.saturating_add(1)).unwrap_or(u64::MAX);
    let mut reader = file.take(limit);
    let mut bytes = Vec::new();
    reader.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn write_atomically(
    target_root: &Path,
    target_rel: &str,
    bytes: &[u8],
    overwrite: bool,
) -> HermesResult<WriteOutcome> {
    let target = target_path(target_root, target_rel)?;
    let parent = target.parent().ok_or_else(|| {
        HermesError::Validation(format!("target has no parent directory: {target_rel}"))
    })?;
    ensure_private_dir(parent)?;
    let canonical_parent = fs::canonicalize(parent)?;
    if !canonical_parent.starts_with(target_root) {
        return Err(HermesError::Security(
            "target parent escaped the canonical target home".to_owned(),
        ));
    }
    match fs::symlink_metadata(&target) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(format!(
                "refusing symlink target: {}",
                target.display()
            )));
        }
        Ok(metadata) if metadata.is_dir() => {
            return Err(HermesError::Validation(format!(
                "target is a directory: {}",
                target.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let temporary = unique_temp_path(parent);
    let result = (|| -> HermesResult<WriteOutcome> {
        let mut open_options = OpenOptions::new();
        open_options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_options.mode(0o600);
        }
        let mut file = open_options.open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        drop(file);
        publish_temporary(&temporary, &target, overwrite)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn publish_temporary(
    temporary: &Path,
    target: &Path,
    overwrite: bool,
) -> HermesResult<WriteOutcome> {
    let outcome = if overwrite {
        fs::rename(temporary, target)?;
        WriteOutcome::Written
    } else {
        match fs::hard_link(temporary, target) {
            Ok(()) => WriteOutcome::Written,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                WriteOutcome::SkippedExists
            }
            Err(error) => {
                let _ = fs::remove_file(temporary);
                return Err(error.into());
            }
        }
    };
    let _ = fs::remove_file(temporary);
    Ok(outcome)
}

fn unique_temp_path(parent: &Path) -> PathBuf {
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or_default(|duration| duration.as_nanos());
    parent.join(format!(
        "{TEMP_PREFIX}{}-{nanos}-{counter}.tmp",
        std::process::id()
    ))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

fn is_secret_env_name(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    upper.ends_with("_KEY")
        || upper.ends_with("_TOKEN")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_PASSWORD")
        || upper.ends_with("_PASSWD")
        || upper.ends_with("_CREDENTIAL")
        || upper.ends_with("_CREDENTIALS")
        || upper.ends_with("_PRIVATE_KEY")
}

fn is_env_placeholder(value: &str) -> bool {
    value
        .trim()
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
        .is_some_and(|name| !name.trim().is_empty())
}

fn scan_safe_text(kind: ImportArtifactKind, text: &str) -> String {
    if kind == ImportArtifactKind::McpConfig {
        protect_env_placeholders(text).0
    } else {
        text.to_owned()
    }
}

fn protect_env_placeholders(text: &str) -> (String, Vec<(String, String)>) {
    let mut output = String::with_capacity(text.len());
    let mut replacements = Vec::new();
    let nonce = placeholder_nonce(text);
    let mut rest = text;

    while let Some(start) = rest.find("${") {
        output.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        let Some(end) = after_open.find('}') else {
            output.push_str("${");
            rest = after_open;
            continue;
        };
        let name = &after_open[..end];
        if name.trim().is_empty()
            || name.chars().any(|character| {
                character.is_control() || character.is_whitespace() || character == '{'
            })
        {
            output.push_str("${");
            rest = after_open;
            continue;
        }

        let end_index = start + 2 + end + 1;
        let token = placeholder_token(nonce, replacements.len());
        output.push_str(&token);
        replacements.push((token, rest[start..end_index].to_owned()));
        rest = &rest[end_index..];
    }
    output.push_str(rest);
    (output, replacements)
}

fn placeholder_nonce(text: &str) -> u64 {
    let mut nonce = 0_u64;
    loop {
        let prefix = format!("{ENV_PLACEHOLDER_PREFIX} {nonce} ");
        if !text.contains(&prefix) {
            return nonce;
        }
        nonce = nonce.saturating_add(1);
    }
}

fn restore_env_placeholders(mut text: String, replacements: &[(String, String)]) -> String {
    for (token, original) in replacements {
        text = text.replace(token.as_str(), original.as_str());
    }
    text
}

fn placeholder_token(nonce: u64, index: usize) -> String {
    format!("{ENV_PLACEHOLDER_PREFIX} {nonce} {index} >")
}

fn is_env_container(name: &str) -> bool {
    name.eq_ignore_ascii_case("env") || name.eq_ignore_ascii_case("environment")
}

fn scrub_json_env_values(value: &mut Value) -> usize {
    match value {
        Value::Object(map) => {
            let mut count = 0;
            for (key, child) in map.iter_mut() {
                if is_env_container(key)
                    && let Value::Object(environment) = child
                {
                    for (name, candidate) in environment.iter_mut() {
                        if is_secret_env_name(name)
                            && let Value::String(text) = candidate
                            && !is_env_placeholder(text)
                        {
                            REDACTED_ENV_VALUE.clone_into(text);
                            count += 1;
                        }
                    }
                }
                count += scrub_json_env_values(child);
            }
            count
        }
        Value::Array(values) => values.iter_mut().map(scrub_json_env_values).sum(),
        _ => 0,
    }
}

fn mcp_env_secret_count(text: &str, source_rel: &str) -> usize {
    if is_yaml(source_rel) {
        return serde_yaml_ng::from_str::<Value>(text)
            .map_or(1, |mut value| scrub_json_env_values(&mut value));
    }
    if is_json(source_rel) {
        return serde_json::from_str::<Value>(text)
            .map_or(1, |mut value| scrub_json_env_values(&mut value));
    }
    scrub_mcp_env_lines(text).1
}

fn scrub_mcp_env_secrets(text: &str, source_rel: &str) -> (String, usize) {
    if is_yaml(source_rel) {
        match serde_yaml_ng::from_str::<Value>(text) {
            Ok(mut value) => {
                let count = scrub_json_env_values(&mut value);
                if count == 0 {
                    return (text.to_owned(), 0);
                }
                if let Ok(serialized) = serde_yaml_ng::to_string(&value) {
                    return (preserve_trailing_newline(text, serialized), count);
                }
            }
            Err(_) => return (text.to_owned(), 1),
        }
    } else if is_json(source_rel) {
        match serde_json::from_str::<Value>(text) {
            Ok(mut value) => {
                let count = scrub_json_env_values(&mut value);
                if count == 0 {
                    return (text.to_owned(), 0);
                }
                if let Ok(serialized) = serde_json::to_string_pretty(&value) {
                    return (preserve_trailing_newline(text, serialized), count);
                }
            }
            Err(_) => return (text.to_owned(), 1),
        }
    }
    scrub_mcp_env_lines(text)
}

fn preserve_trailing_newline(original: &str, mut replacement: String) -> String {
    if original.ends_with('\n') && !replacement.ends_with('\n') {
        replacement.push('\n');
    }
    replacement
}

fn scrub_mcp_env_lines(text: &str) -> (String, usize) {
    let mut output = Vec::new();
    let mut env_indent = None;
    let mut toml_env = false;
    let mut count = 0;

    for line in text.lines() {
        let trimmed_start = line.trim_start_matches([' ', '\t']);
        let indent = line.len() - trimmed_start.len();
        if trimmed_start.trim().is_empty() {
            output.push(line.to_owned());
            continue;
        }
        if trimmed_start.starts_with('[') {
            toml_env = false;
        }
        if env_indent.is_some_and(|base| indent <= base) {
            env_indent = None;
        }
        if let Some(base) = env_indent
            && indent > base
            && let Some(replacement) = scrub_env_line(trimmed_start)
        {
            output.push(format!("{}{}", &line[..indent], replacement));
            count += 1;
            continue;
        }
        if toml_env && let Some(replacement) = scrub_env_line(trimmed_start) {
            output.push(format!("{}{}", &line[..indent], replacement));
            count += 1;
            continue;
        }
        if is_toml_env_header(trimmed_start) {
            toml_env = true;
        } else if is_env_header(trimmed_start) {
            env_indent = Some(indent);
        }
        output.push(line.to_owned());
    }

    let mut result = output.join("\n");
    if text.ends_with('\n') {
        result.push('\n');
    }
    (result, count)
}

fn is_env_header(trimmed: &str) -> bool {
    let Some(colon) = trimmed.find(':') else {
        return false;
    };
    let key = trimmed[..colon].trim().trim_matches('"').trim_matches('\'');
    if !is_env_container(key) {
        return false;
    }
    let rest = trimmed[colon + 1..].trim();
    rest.is_empty() || rest.starts_with('{') || rest.starts_with('[')
}

fn is_toml_env_header(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('[') else {
        return false;
    };
    let Some(end) = rest.find(']') else {
        return false;
    };
    let section = rest[..end].trim_start_matches('[');
    section
        .rsplit('.')
        .next()
        .is_some_and(|leaf| is_env_container(leaf.trim().trim_matches('"').trim_matches('\'')))
}

fn scrub_env_line(trimmed: &str) -> Option<String> {
    let delimiter = trimmed.find([':', '='])?;
    let key = trimmed[..delimiter]
        .trim()
        .trim_matches('"')
        .trim_matches('\'');
    if !is_secret_env_name(key) {
        return None;
    }
    let after = &trimmed[delimiter + 1..];
    let value = after.trim();
    let without_comma = value.strip_suffix(',').unwrap_or(value).trim();
    if without_comma.is_empty() || without_comma.starts_with('{') {
        return None;
    }
    let unquoted = without_comma.trim_matches('"').trim_matches('\'');
    if is_env_placeholder(unquoted) {
        return None;
    }
    let leading = &after[..after.len() - after.trim_start().len()];
    let comma = if value.ends_with(',') { "," } else { "" };
    Some(format!(
        "{}{}{}{}",
        &trimmed[..=delimiter],
        leading,
        quote_redacted_env_value(),
        comma
    ))
}

fn quote_redacted_env_value() -> String {
    format!("\"{REDACTED_ENV_VALUE}\"")
}

fn is_yaml(source_rel: &str) -> bool {
    let lower = source_rel.to_ascii_lowercase();
    Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
}

fn is_json(source_rel: &str) -> bool {
    let lower = source_rel.to_ascii_lowercase();
    Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use tempfile::tempdir;

    use super::*;

    fn write_candidate(root: &Path, relative: &str, body: &str) {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, body).unwrap();
    }

    fn synthetic_token() -> String {
        [
            "sk",
            "-",
            "live",
            "_",
            "unit",
            "test",
            "secret",
            "1234567890",
        ]
        .concat()
    }

    #[test]
    fn default_options_are_dry_run_and_apply_writes_zero_files() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, "AGENTS.md", "# Imported instructions\n");

        let plan = HomeImporter::plan(
            ImportSource::HermesHome,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.planned_count, 1);
        assert_eq!(plan.items[0].disposition, ImportDisposition::Planned);
        assert!(!target.join("AGENTS.md").exists());

        let report = HomeImporter::apply(
            ImportSource::HermesHome,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert!(report.dry_run);
        assert_eq!(report.written_count, 0);
        assert!(!target.join("AGENTS.md").exists());
    }

    #[test]
    fn all_five_sources_discover_instructions_and_skills() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir_all(&target).unwrap();

        for source_kind in [
            ImportSource::HermesHome,
            ImportSource::ClaudeCode,
            ImportSource::Codex,
            ImportSource::Cursor,
            ImportSource::OpenClaw,
        ] {
            let source = temp.path().join(source_kind.as_str());
            fs::create_dir_all(&source).unwrap();
            write_candidate(&source, "AGENTS.md", "# Instructions\n");
            write_candidate(&source, "skills/demo/SKILL.md", "# Demo skill\n");

            let plan = HomeImporter::plan(source_kind, &source, &target, &ImportOptions::default())
                .unwrap();
            assert!(
                plan.items
                    .iter()
                    .any(|item| item.kind == ImportArtifactKind::Instructions),
                "{source_kind:?}"
            );
            assert!(
                plan.items
                    .iter()
                    .any(|item| item.kind == ImportArtifactKind::Skill),
                "{source_kind:?}"
            );
        }
    }

    #[test]
    fn source_identifiers_round_trip_through_str_and_serde() {
        for source in [
            ImportSource::HermesHome,
            ImportSource::ClaudeCode,
            ImportSource::Codex,
            ImportSource::Cursor,
            ImportSource::OpenClaw,
        ] {
            assert_eq!(source.as_str().parse::<ImportSource>().unwrap(), source);
            let encoded = serde_json::to_string(&source).unwrap();
            let decoded: ImportSource = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, source);
        }
        assert!("not-a-source".parse::<ImportSource>().is_err());
    }

    #[test]
    fn plaintext_secret_blocks_without_writing() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let token = synthetic_token();
        write_candidate(&source, "CLAUDE.md", &format!("token: {token}\n"));

        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        let item = plan
            .items
            .iter()
            .find(|item| item.source_rel == "CLAUDE.md")
            .unwrap();
        assert!(matches!(
            &item.disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert!(!item.redacted);
        assert_eq!(item.sha256, "");
        assert_eq!(item.bytes, 0);
        assert_eq!(plan.blocked_count, 1);
        assert!(!target.join("CLAUDE.md").exists());
    }

    #[test]
    fn redact_secrets_scrubs_without_leaking_raw_bytes() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let token = synthetic_token();
        write_candidate(&source, "CLAUDE.md", &format!("token: {token}\n"));

        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::ClaudeCode, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 1);
        assert_eq!(report.blocked_count, 0);
        let written = fs::read_to_string(target.join("CLAUDE.md")).unwrap();
        assert!(!written.contains(&token));
        assert!(written.contains("REDACTED"));
        assert!(report.items[0].redacted);
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_rejected_and_not_imported() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        let outside = temp.path().join("outside.txt");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(&outside, "outside\n").unwrap();
        write_candidate(&source, "AGENTS.md", "# Instructions\n");
        std::os::unix::fs::symlink(&outside, source.join("leak.md")).unwrap();

        let plan = HomeImporter::plan(
            ImportSource::HermesHome,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert!(plan.items.iter().any(|item| matches!(
            &item.disposition,
            ImportDisposition::BlockedUnsafePath { .. }
        )));
        assert!(plan.blocked_count >= 1);
    }

    #[test]
    fn oversized_file_is_blocked_before_reading() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, "AGENTS.md", &"a".repeat(128));

        let options = ImportOptions {
            max_file_bytes: 16,
            ..ImportOptions::default()
        };
        let plan =
            HomeImporter::plan(ImportSource::HermesHome, &source, &target, &options).unwrap();
        let item = plan
            .items
            .iter()
            .find(|item| item.source_rel == "AGENTS.md")
            .unwrap();
        assert!(matches!(
            &item.disposition,
            ImportDisposition::BlockedOversized { bytes } if *bytes >= 128
        ));
    }

    #[test]
    fn overwrite_false_skips_existing_target_then_overwrite_true_replaces() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, "AGENTS.md", "# New\n");
        fs::write(target.join("AGENTS.md"), "# Old\n").unwrap();

        let no_overwrite = ImportOptions {
            dry_run: false,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &no_overwrite).unwrap();
        assert_eq!(report.written_count, 0);
        assert_eq!(report.skipped_count, 1);
        assert_eq!(
            fs::read_to_string(target.join("AGENTS.md")).unwrap(),
            "# Old\n"
        );

        let overwrite = ImportOptions {
            dry_run: false,
            overwrite: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &overwrite).unwrap();
        assert_eq!(report.written_count, 1);
        assert_eq!(
            fs::read_to_string(target.join("AGENTS.md")).unwrap(),
            "# New\n"
        );
    }

    #[test]
    fn non_overwrite_write_never_clobbers_existing_target() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir_all(&target).unwrap();
        let target = fs::canonicalize(&target).unwrap();
        fs::write(target.join("AGENTS.md"), "# Existing\n").unwrap();

        let outcome = write_atomically(&target, "AGENTS.md", b"# Replacement\n", false).unwrap();
        assert_eq!(outcome, WriteOutcome::SkippedExists);
        assert_eq!(
            fs::read_to_string(target.join("AGENTS.md")).unwrap(),
            "# Existing\n"
        );
        for entry in fs::read_dir(&target).unwrap() {
            let entry = entry.unwrap();
            assert!(!entry.file_name().to_string_lossy().starts_with(TEMP_PREFIX));
        }
    }

    #[test]
    fn env_placeholder_sentinel_avoids_existing_text_collisions() {
        let text = "${A} < 0 0 > ${B}";
        let (protected, replacements) = protect_env_placeholders(text);
        assert_eq!(replacements[0].0, "< 1 0 >");
        assert_eq!(replacements[1].0, "< 1 1 >");
        assert!(protected.contains("< 0 0 >"));
        let restored = restore_env_placeholders(protected, &replacements);
        assert_eq!(restored.as_str(), text);
    }

    #[test]
    fn mcp_raw_env_secret_is_blocked_but_placeholder_is_allowed() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir_all(&target).unwrap();
        let token = synthetic_token();

        let raw_source = temp.path().join("raw");
        fs::create_dir_all(&raw_source).unwrap();
        let raw =
            format!("{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_API_KEY\":\"{token}\"}}}}}}}}");
        write_candidate(&raw_source, ".mcp.json", &raw);
        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &raw_source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert!(matches!(
            &plan.items[0].disposition,
            ImportDisposition::BlockedSecret { .. }
        ));

        let safe_source = temp.path().join("safe");
        fs::create_dir_all(&safe_source).unwrap();
        write_candidate(
            &safe_source,
            ".mcp.json",
            "{\"mcpServers\":{\"demo\":{\"env\":{\"DEMO_API_KEY\":\"${DEMO_API_KEY}\"}}}}",
        );
        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &safe_source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.items[0].disposition, ImportDisposition::Planned);
        assert_eq!(plan.items[0].kind, ImportArtifactKind::McpConfig);
    }

    #[test]
    fn toml_mcp_env_secret_is_detected_and_scrubbed() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let plaintext = "plain-toml-secret-value";
        write_candidate(
            &source,
            "mcp.toml",
            &format!("[mcp_servers.demo.env]\nDEMO_API_KEY = \"{plaintext}\"\n"),
        );

        let plan = HomeImporter::plan(
            ImportSource::HermesHome,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.items.len(), 1);
        assert_eq!(plan.items[0].kind, ImportArtifactKind::McpConfig);
        assert!(matches!(
            &plan.items[0].disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(plan.items[0].sha256, "");
        assert_eq!(plan.items[0].bytes, 0);

        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 1);
        assert_eq!(report.blocked_count, 0);
        let written = fs::read_to_string(target.join("mcp/mcp.toml")).unwrap();
        assert!(!written.contains(plaintext));
        assert!(written.contains(REDACTED_ENV_VALUE));
    }

    #[test]
    fn malformed_single_line_json_mcp_config_fails_closed() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(
            &source,
            ".mcp.json",
            r#"{"mcpServers":{"demo":{"env":{"DEMO_API_KEY":"plain-value"}"#,
        );

        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.items.len(), 1);
        assert!(matches!(
            &plan.items[0].disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(plan.items[0].sha256, "");
        assert_eq!(plan.items[0].bytes, 0);
    }

    #[cfg(unix)]
    #[test]
    fn written_file_has_owner_only_permissions() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, "AGENTS.md", "# Permissions\n");

        let options = ImportOptions {
            dry_run: false,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 1);
        let metadata = fs::metadata(target.join("AGENTS.md")).unwrap();
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_source_root_is_rejected() {
        let temp = tempdir().unwrap();
        let real = temp.path().join("real");
        let linked = temp.path().join("linked");
        let target = temp.path().join("target");
        fs::create_dir_all(&real).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&real, "AGENTS.md", "# Instructions\n");
        std::os::unix::fs::symlink(&real, &linked).unwrap();

        let error = HomeImporter::plan(
            ImportSource::HermesHome,
            &linked,
            &target,
            &ImportOptions::default(),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
    }
}
