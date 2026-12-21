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

use hermes_core::SecretScope;
use hermes_core::error::{HermesError, HermesResult};
use hermes_core::paths::ensure_private_dir;
use hermes_security::outbound_safety::{OutboundSafetyPolicy, OutboundUploadScanner};
use hermes_security::path::PathPolicy;
use hermes_security::redact::Redactor;
use serde::de::{DeserializeSeed, Deserializer, Error as DeError, MapAccess, SeqAccess, Visitor};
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
/// Maximum nesting depth for TOML inline tables and arrays. Deeper input fails
/// closed instead of risking unbounded recursion on hostile configuration.
const MAX_TOML_INLINE_DEPTH: usize = 32;
/// Maximum nesting depth accepted while parsing JSON/YAML MCP configuration.
const MAX_MCP_PARSE_DEPTH: usize = 64;
/// Refusal returned when YAML flow collection nesting exceeds the depth budget.
const FLOW_DEPTH_ERROR: &str = "YAML flow collection exceeds maximum nesting depth";
/// Maximum number of nodes accepted while parsing JSON/YAML MCP configuration.
const MAX_MCP_PARSE_NODES: usize = 65_536;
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
        Self::plan_with_secrets(source, source_root, target_home, options, None)
    }

    /// Inspect `source_root` with an optional active profile [`SecretScope`].
    ///
    /// Scoped secret values are treated as secret material by both the outbound
    /// scanner and the redactor, so a credential that does not match a built-in
    /// shape is still blocked (or scrubbed when redaction is requested).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::plan`].
    pub fn plan_with_secrets(
        source: ImportSource,
        source_root: &Path,
        target_home: &Path,
        options: &ImportOptions,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ImportPlan> {
        let options = (*options).bounded();
        let canonical_source = canonical_source_root(source_root)?;
        let target = TargetContext::inspect(target_home)?;
        let policy = OutboundSafetyPolicy::new(
            [canonical_source.clone()],
            [canonical_source.join(".hermes")],
        );
        let scanner =
            OutboundUploadScanner::with_max_bytes(&policy, secrets, options.scan_limit())?;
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
                let classified = classify(source, &source_rel);
                if classified.is_none() && !is_classified_ancestor(source, &source_rel) {
                    // Unrelated project links (for example dependency-manager
                    // shims) must not consume the bounded pending queue.
                    continue;
                }
                let kind = classified
                    .or_else(|| classify(source, &format!("{source_rel}/probe")))
                    .unwrap_or(ImportArtifactKind::Instructions);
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
                    secrets,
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
        Self::apply_with_secrets(source, source_root, target_home, options, None)
    }

    /// Apply an import with an optional active profile [`SecretScope`].
    ///
    /// Both planning and the re-scan performed immediately before each write
    /// use the supplied scope, so scoped credentials are blocked or scrubbed
    /// consistently.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::apply`].
    pub fn apply_with_secrets(
        source: ImportSource,
        source_root: &Path,
        target_home: &Path,
        options: &ImportOptions,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ImportApplyReport> {
        let options = (*options).bounded();
        let plan = Self::plan_with_secrets(source, source_root, target_home, &options, secrets)?;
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
        let scanner =
            OutboundUploadScanner::with_max_bytes(&policy, secrets, options.scan_limit())?;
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
                        secrets,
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
    secrets: Option<&SecretScope>,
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
    let redactor_changed = Redactor::redact_text(&scan_text, secrets) != scan_text;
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
    let (protected, nonce, originals) = if kind == ImportArtifactKind::McpConfig {
        protect_env_placeholders(&working)
    } else {
        (working.clone(), 0, Vec::new())
    };
    working = restore_env_placeholders(
        &Redactor::redact_text(&protected, secrets),
        nonce,
        &originals,
    );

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
                | '\u{200b}'..='\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2060}'
                | '\u{2066}'..='\u{206f}'
                | '\u{feff}'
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

/// Return whether `relative` names a directory that can contain a classified
/// import artifact. Used to keep unrelated project symlinks out of the pending
/// queue while still reporting links that shadow an import root.
fn is_classified_ancestor(source: ImportSource, relative: &str) -> bool {
    let lower = relative.replace('\\', "/").to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if classify(source, &format!("{lower}/probe")).is_some()
        || classify(source, &format!("{lower}/probe.md")).is_some()
    {
        return true;
    }
    let prefix = format!("{lower}/");
    [
        "skills",
        "memories",
        "memory",
        ".claude",
        ".cursor",
        ".codex",
        ".openclaw",
        "mcp",
    ]
    .iter()
    .any(|root| *root == lower.as_str() || root.starts_with(prefix.as_str()))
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
    // Validate the relative path and canonical root before touching any
    // directory. `ensure_private_dir` must never see an unverified path.
    let _ = target_path(target_root, target_rel)?;
    let canonical_root = canonical_target_root(target_root)?;
    let relative_parent = Path::new(target_rel)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let canonical_parent = prepare_private_parent(&canonical_root, relative_parent)?;

    let file_name = Path::new(target_rel)
        .file_name()
        .ok_or_else(|| HermesError::Validation("target has no file name".to_owned()))?;
    let target = canonical_parent.join(file_name);
    check_existing_target(&target)?;

    // The parent was reached only through real directories; tightening its
    // permissions cannot traverse a symlink at this point.
    ensure_private_dir(&canonical_parent)?;
    let canonical_parent = fs::canonicalize(&canonical_parent)?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err(HermesError::Security(
            "target parent escaped the canonical target home".to_owned(),
        ));
    }
    let target = canonical_parent.join(file_name);

    let temporary = unique_temp_path(&canonical_parent);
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

        // Re-verify both paths immediately before publication so a concurrent
        // replacement cannot redirect the final write.
        verify_private_parent(&canonical_root, &canonical_parent)?;
        check_existing_target(&target)?;
        publish_temporary(&temporary, &target, overwrite)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn canonical_target_root(target_root: &Path) -> HermesResult<PathBuf> {
    let metadata = fs::symlink_metadata(target_root)?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink target home: {}",
            target_root.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(format!(
            "target home is not a directory: {}",
            target_root.display()
        )));
    }
    let canonical = fs::canonicalize(target_root)?;
    let metadata = fs::symlink_metadata(&canonical)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing unsafe target home: {}",
            canonical.display()
        )));
    }
    Ok(canonical)
}

/// Walk and create each parent component beneath an already verified canonical
/// root, refusing symbolic links before any directory is created or chmodded.
fn prepare_private_parent(root: &Path, relative: &Path) -> HermesResult<PathBuf> {
    let mut current = root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return Err(HermesError::Security(
                "target parent contains an unsafe component".to_owned(),
            ));
        };
        current.push(part);
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink target parent: {}",
                    current.display()
                )));
            }
            Ok(metadata) if !metadata.is_dir() => {
                return Err(HermesError::Validation(format!(
                    "target parent is not a directory: {}",
                    current.display()
                )));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                create_private_directory(&current)?;
                let metadata = fs::symlink_metadata(&current)?;
                if metadata.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink target parent: {}",
                        current.display()
                    )));
                }
                if !metadata.is_dir() {
                    return Err(HermesError::Validation(format!(
                        "target parent is not a directory: {}",
                        current.display()
                    )));
                }
            }
            Err(error) => return Err(error.into()),
        }
        let canonical = fs::canonicalize(&current)?;
        if !canonical.starts_with(root) {
            return Err(HermesError::Security(
                "target parent escaped the canonical target home".to_owned(),
            ));
        }
        current = canonical;
    }
    Ok(current)
}

fn create_private_directory(path: &Path) -> HermesResult<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(path) {
        Ok(()) => Ok(()),
        // A concurrent creator may have won the race. The caller re-inspects
        // the entry with `symlink_metadata` and still refuses a symlink.
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn verify_private_parent(root: &Path, parent: &Path) -> HermesResult<()> {
    let metadata = fs::symlink_metadata(parent)?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink target parent: {}",
            parent.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Validation(format!(
            "target parent is not a directory: {}",
            parent.display()
        )));
    }
    let canonical = fs::canonicalize(parent)?;
    if !canonical.starts_with(root) || canonical.as_path() != parent {
        return Err(HermesError::Security(
            "target parent escaped the canonical target home".to_owned(),
        ));
    }
    Ok(())
}

fn check_existing_target(target: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(target) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink target: {}",
            target.display()
        ))),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(format!(
            "target is a directory: {}",
            target.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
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

/// Standalone environment-variable names that always carry secret material.
const SECRET_ENV_STANDALONE_NAMES: &[&str] = &[
    "PASSWORD",
    "PASSWD",
    "SECRET",
    "TOKEN",
    "CREDENTIAL",
    "CREDENTIALS",
    "AUTHORIZATION",
    "COOKIE",
    "BEARER",
    "APIKEY",
    "API_KEY",
    "PASSPHRASE",
    "DSN",
    "PRIVATE_KEY",
];

/// Suffixes that mark an environment-variable name as secret-bearing.
const SECRET_ENV_NAME_SUFFIXES: &[&str] = &[
    "_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
    "_PRIVATE_KEY",
    "_APIKEY",
    "APIKEY",
    "_PASSPHRASE",
    "_DSN",
    "_CONNECTION_STRING",
    "_CONN_STR",
    "_AUTH",
    "_JWT",
    "_COOKIE",
    "_BEARER",
    "_WEBHOOK_URL",
    "_DATABASE_URL",
    "_REDIS_URL",
    "_POSTGRES_URL",
];

fn is_secret_env_name(name: &str) -> bool {
    let upper = name.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return false;
    }
    SECRET_ENV_STANDALONE_NAMES.contains(&upper.as_str())
        || SECRET_ENV_NAME_SUFFIXES.iter().any(|suffix| {
            upper.ends_with(*suffix) || upper.as_str() == suffix.trim_start_matches('_')
        })
}

/// Return whether `name` is a valid POSIX environment-variable identifier.
///
/// Only `[A-Za-z_][A-Za-z0-9_]*` values of at most 128 bytes are treated as
/// placeholders. Arbitrary token text wrapped in `${...}` must stay visible to
/// the outbound scanner and redactor.
fn is_posix_env_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    let first = bytes[0];
    if first != b'_' && !first.is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|byte| *byte == b'_' || byte.is_ascii_alphanumeric())
}

fn is_env_placeholder(value: &str) -> bool {
    value
        .trim()
        .strip_prefix("${")
        .and_then(|rest| rest.strip_suffix('}'))
        .is_some_and(is_posix_env_name)
}

/// Detect URL userinfo carrying any credential material.
///
/// Both colon-separated sides (`user:pass`, `:pass`, `user:`) and passwordless
/// bearer tokens (`token@host`) leak credentials. Empty parts and `${VAR}`
/// placeholders are the only accepted userinfo components.
fn contains_url_userinfo(value: &str) -> bool {
    let mut rest = value;
    while let Some(index) = rest.find("://") {
        let after_scheme = &rest[index + 3..];
        let authority_end = after_scheme
            .find(['/', '?', '#', ' ', '\t', '\r', '\n'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if let Some(at) = authority.rfind('@') {
            let userinfo = &authority[..at];
            if !userinfo.is_empty()
                && !userinfo
                    .split(':')
                    .filter(|part| !part.is_empty())
                    .all(is_env_placeholder)
            {
                return true;
            }
        }
        rest = after_scheme;
    }
    false
}

fn scan_safe_text(kind: ImportArtifactKind, text: &str) -> String {
    if kind == ImportArtifactKind::McpConfig {
        protect_env_placeholders(text).0
    } else {
        text.to_owned()
    }
}

fn protect_env_placeholders(text: &str) -> (String, u64, Vec<String>) {
    let mut output = String::with_capacity(text.len());
    let mut originals = Vec::new();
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
        if !is_posix_env_name(name) {
            output.push_str("${");
            rest = after_open;
            continue;
        }

        let end_index = start + 2 + end + 1;
        let token = placeholder_token(nonce, originals.len());
        output.push_str(&token);
        originals.push(rest[start..end_index].to_owned());
        rest = &rest[end_index..];
    }
    output.push_str(rest);
    (output, nonce, originals)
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

fn restore_env_placeholders(text: &str, nonce: u64, originals: &[String]) -> String {
    if originals.is_empty() {
        return text.to_owned();
    }
    let prefix = format!("{ENV_PLACEHOLDER_PREFIX} {nonce} ");
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;

    while let Some(offset) = text[cursor..].find(&prefix) {
        let hit = cursor + offset;
        output.push_str(&text[cursor..hit]);
        let index_start = hit + prefix.len();
        let mut index_end = index_start;
        while text
            .as_bytes()
            .get(index_end)
            .is_some_and(u8::is_ascii_digit)
        {
            index_end += 1;
        }
        if index_end > index_start
            && text[index_end..].starts_with(" >")
            && let Some(original) = text[index_start..index_end]
                .parse::<usize>()
                .ok()
                .and_then(|index| originals.get(index))
        {
            output.push_str(original);
            cursor = index_end + 2;
        } else {
            output.push_str(&prefix);
            cursor = index_start;
        }
    }
    output.push_str(&text[cursor..]);
    output
}

fn placeholder_token(nonce: u64, index: usize) -> String {
    format!("{ENV_PLACEHOLDER_PREFIX} {nonce} {index} >")
}

fn is_env_container(name: &str) -> bool {
    name.eq_ignore_ascii_case("env") || name.eq_ignore_ascii_case("environment")
}

fn scrub_env_entry_value(value: &mut Value, secret_named: bool, fail_closed: bool) -> usize {
    match value {
        Value::String(text) => {
            if !is_env_placeholder(text)
                && (fail_closed || secret_named || contains_url_userinfo(text))
            {
                REDACTED_ENV_VALUE.clone_into(text);
                1
            } else {
                0
            }
        }
        // Arrays are never a legitimate environment value shape. Fail closed
        // by scrubbing every non-placeholder string anywhere inside them.
        Value::Array(values) => values
            .iter_mut()
            .map(|child| scrub_env_entry_value(child, secret_named, true))
            .sum(),
        Value::Object(map) => map
            .iter_mut()
            .map(|(key, child)| {
                scrub_env_entry_value(child, secret_named || is_secret_env_name(key), fail_closed)
            })
            .sum(),
        _ => 0,
    }
}

fn scrub_json_env_values(value: &mut Value) -> usize {
    match value {
        Value::Object(map) => {
            let mut count = 0;
            for (key, child) in map.iter_mut() {
                if is_env_container(key) {
                    if let Value::Object(environment) = child {
                        for (name, candidate) in environment.iter_mut() {
                            count +=
                                scrub_env_entry_value(candidate, is_secret_env_name(name), false);
                        }
                    } else if matches!(child, Value::Array(_)) {
                        // Arrays are not a legitimate environment shape. Every
                        // string inside them is redacted fail-closed.
                        count += scrub_env_entry_value(child, true, true);
                    } else {
                        count += scrub_env_entry_value(child, false, false);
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

/// Byte offsets of one logical line inside a YAML document.
#[derive(Clone, Copy)]
struct LineSpan {
    /// First byte of the line content.
    start: usize,
    /// One past the last byte of the line content, before the break.
    end: usize,
}

/// Zero-allocation iterator over the logical lines of a string.
struct LineSpans<'a> {
    input: &'a str,
    cursor: usize,
}

impl Iterator for LineSpans<'_> {
    type Item = LineSpan;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.input.len() {
            return None;
        }
        let start = self.cursor;
        for (offset, character) in self.input[start..].char_indices() {
            if is_line_break(character) {
                let end = start + offset;
                let mut next = end + character.len_utf8();
                if character == '\r' && self.input[next..].starts_with('\n') {
                    next += 1;
                }
                self.cursor = next;
                return Some(LineSpan { start, end });
            }
        }
        let end = self.input.len();
        self.cursor = end;
        Some(LineSpan { start, end })
    }
}

/// Returns an iterator over logical line spans in `input`.
const fn line_spans(input: &str) -> LineSpans<'_> {
    LineSpans { input, cursor: 0 }
}

/// Reports whether a character ends a line for YAML scanning purposes.
const fn is_line_break(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r'
            | '\u{000B}'
            | '\u{000C}'
            | '\u{001C}'
            | '\u{001D}'
            | '\u{001E}'
            | '\u{0085}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// Active block-scalar tracking for the pre-parse alias scanner.
struct BlockScalar {
    /// Indentation of the enclosing block collection, or `None` for a
    /// document-root block scalar with no enclosing collection.
    header_indent: Option<usize>,
    /// Content indentation once discovered, or the explicit indicator value.
    content_indent: Option<usize>,
}

/// Parsed details of a valid YAML block-scalar header.
struct BlockScalarHeader {
    /// Explicit indentation digit (`1`..=`9`), when supplied.
    explicit_indent: Option<usize>,
}

/// Parses the remainder of a line after a `|` or `>` block-scalar marker.
///
/// A valid header consists of an optional chomping indicator (`+` or `-`) and
/// an optional explicit indentation digit (`1`..=`9`) in either order,
/// followed only by spaces/tabs and an optional `# comment`.
fn block_scalar_header(rest: &[u8]) -> Option<BlockScalarHeader> {
    let mut chomping = false;
    let mut explicit_indent = None;
    let mut index = 0;
    while let Some(&byte) = rest.get(index) {
        match byte {
            b'+' | b'-' if !chomping => {
                chomping = true;
                index += 1;
            }
            b'1'..=b'9' if explicit_indent.is_none() => {
                explicit_indent = Some(usize::from(byte - b'0'));
                index += 1;
            }
            _ => break,
        }
    }
    while rest
        .get(index)
        .is_some_and(|byte| matches!(*byte, b' ' | b'\t'))
    {
        index += 1;
    }
    match rest.get(index) {
        None | Some(b'#') => Some(BlockScalarHeader { explicit_indent }),
        Some(_) => None,
    }
}

/// Computes the column of the first mapping-key token after leading structural
/// `-`, `?`, or `:` indicators on a YAML line.
///
/// Compact sequence and explicit-key mappings such as `  - key: |`, `? key: |`,
/// and `: key: |` place the mapping key after their leading indicators, while
/// `: |`, `? |`, and `- |` have no key before the block scalar marker and keep
/// that leading indicator's column. Block scalar markers and comments do not
/// count as keys.
fn first_key_column(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut index = bytes.iter().take_while(|&&byte| byte == b' ').count();
    let mut leading_indicator_col = None;
    loop {
        match bytes.get(index) {
            Some(b'-' | b'?' | b':') => match bytes.get(index + 1) {
                None => return leading_indicator_col.or(Some(index)),
                Some(b' ' | b'\t') => {
                    leading_indicator_col = Some(index);
                    let mut after = index + 1;
                    while matches!(bytes.get(after), Some(b' ' | b'\t')) {
                        after += 1;
                    }
                    index = after;
                }
                Some(_) => break,
            },
            Some(_) => break,
            None => return leading_indicator_col,
        }
    }
    match bytes.get(index) {
        None | Some(b'|' | b'>' | b'#') => leading_indicator_col,
        Some(_) => Some(index),
    }
}

/// Reports whether a `:` followed by `next` is a YAML mapping delimiter.
fn is_mapping_colon(next: Option<&u8>) -> bool {
    next.is_none_or(|byte| {
        matches!(
            *byte,
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}'
        )
    })
}

/// Reports whether `bytes[index]` is a whitespace-delimited block sequence
/// indicator (`-`).
fn is_block_sequence_indicator(bytes: &[u8], index: usize) -> bool {
    let preceded_by_ws = index == 0
        || bytes
            .get(index - 1)
            .is_some_and(|byte| matches!(*byte, b' ' | b'\t'));
    let followed_by_ws = bytes
        .get(index + 1)
        .is_none_or(|byte| matches!(*byte, b' ' | b'\t'));
    preceded_by_ws && followed_by_ws
}

/// Rejects an anchor or alias beginning at `bytes[index]`.
fn reject_anchor_or_alias(bytes: &[u8], index: usize) -> Result<(), &'static str> {
    let malformed = bytes
        .get(index + 1)
        .is_some_and(|next| !matches!(*next, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}'));
    if malformed {
        return Err("YAML anchors and aliases are not allowed");
    }
    Ok(())
}

/// Rejects a YAML merge key (`<<:`) beginning at `bytes[index]`.
fn reject_merge_key(bytes: &[u8], index: usize) -> Result<(), &'static str> {
    let mut probe = index + 2;
    while bytes
        .get(probe)
        .is_some_and(|byte| matches!(*byte, b' ' | b'\t'))
    {
        probe += 1;
    }
    if bytes.get(probe) == Some(&b':') {
        return Err("YAML merge keys are not allowed");
    }
    Ok(())
}

/// Parses a YAML tag token beginning at `bytes[index]` (`!`).
///
/// Verbatim tags (`!<...>`) consume through the closing `>`, while shorthand
/// tags consume up to whitespace or a flow delimiter. The second return value
/// reports whether the token is the YAML merge tag.
fn scan_tag_token(bytes: &[u8], index: usize) -> (usize, bool) {
    if bytes.get(index + 1) == Some(&b'<') {
        let start = index + 2;
        let mut end = start;
        while let Some(&byte) = bytes.get(end) {
            if byte == b'>' {
                let is_merge = bytes.get(start..end) == Some(&b"tag:yaml.org,2002:merge"[..]);
                return (end + 1, is_merge);
            }
            end += 1;
        }
        return (bytes.len(), false);
    }
    let mut end = index + 1;
    while let Some(&byte) = bytes.get(end) {
        if matches!(
            byte,
            b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}'
        ) {
            break;
        }
        end += 1;
    }
    let is_merge = bytes.get(index..end) == Some(&b"!!merge"[..]);
    (end, is_merge)
}

/// Reports whether `bytes` starts with a YAML document marker at column 0.
///
/// A marker is `---` or `...` followed by a space, a tab, or end of line.
fn is_document_marker(bytes: &[u8]) -> bool {
    (bytes.starts_with(b"---") || bytes.starts_with(b"..."))
        && bytes
            .get(3)
            .is_none_or(|byte| matches!(*byte, b' ' | b'\t'))
}

/// Scalar context of the pre-parse alias scanner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScalarMode {
    /// Outside any scalar.
    None,
    /// Inside a plain scalar.
    Plain,
    /// Inside a single-quoted scalar.
    Single,
    /// Inside a double-quoted scalar.
    Double,
}

/// Lexical boundary immediately before the current byte of the alias scanner.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Boundary {
    /// Start of line or immediately after whitespace (allows `#` comments and delimiters).
    Whitespace,
    /// Immediately after a structural delimiter such as `:`, `-`, `,`, `[`, `{`, `]`, `}` (not whitespace, so `#` is plain text).
    Delimiter,
    /// Immediately after ordinary scalar content.
    Content,
}

impl Boundary {
    /// Reports whether the boundary is whitespace or a line start.
    const fn is_ws(self) -> bool {
        matches!(self, Self::Whitespace)
    }

    /// Reports whether the boundary permits anchors, aliases, or merge keys.
    const fn is_delim(self) -> bool {
        !matches!(self, Self::Content)
    }
}

/// Per-line tracking for block-scalar parent indentation.
#[derive(Default)]
struct LineContext {
    /// Column of the first mapping-key token after leading structural
    /// `-`, `?`, or `:` indicators on the current line.
    first_key_col: Option<usize>,
    /// Effective indentation of the mapping key for the most recent mapping
    /// colon on the current line.
    mapping_key_indent: Option<usize>,
    /// Column of the most recent block sequence or explicit key indicator on
    /// the current line.
    last_block_indicator_col: Option<usize>,
    /// Parent indentation to record when the line ends expecting a block value.
    pending_value_indent: Option<usize>,
    /// Whether the line contained a concrete node or collection token.
    saw_node_token: bool,
}

/// Mutable state of the pre-parse alias scanner.
struct AliasScanner {
    /// Active scalar context.
    scalar: ScalarMode,
    /// Whether the next byte in a double-quoted scalar is escaped.
    escaped: bool,
    /// Lexical boundary immediately before the current byte.
    boundary: Boundary,
    /// Whether a quoted scalar may start at the current byte.
    can_start_quote: bool,
    /// Current flow collection nesting depth.
    flow_depth: usize,
    /// Mapping indentation of a plain scalar that may continue on the next line.
    plain_continuation: Option<usize>,
    /// Active block scalar, when one has been opened.
    block_scalar: Option<BlockScalar>,
    /// Parent indentation expected for a block value opened on a later line.
    pending_block_indent: Option<usize>,
}

impl Default for AliasScanner {
    fn default() -> Self {
        Self {
            scalar: ScalarMode::None,
            escaped: false,
            boundary: Boundary::Whitespace,
            can_start_quote: true,
            flow_depth: 0,
            plain_continuation: None,
            block_scalar: None,
            pending_block_indent: None,
        }
    }
}

impl AliasScanner {
    /// Scans every line of `input`, rejecting anchors, aliases, and merge keys.
    fn scan(&mut self, input: &str) -> Result<(), &'static str> {
        for span in line_spans(input) {
            let line = &input[span.start..span.end];
            if self.skip_block_scalar_line(line) {
                continue;
            }
            self.scan_line(line)?;
        }
        Ok(())
    }

    /// Reports whether `line` belongs to the active block scalar body.
    ///
    /// Document markers always terminate an active block scalar. Otherwise the
    /// first non-blank line after a header determines the content indentation;
    /// when it is not indented past the parent collection indentation, the
    /// block scalar ends immediately and the line is scanned normally.
    fn skip_block_scalar_line(&mut self, line: &str) -> bool {
        let bytes = line.as_bytes();
        let document_marker = is_document_marker(bytes);
        let blank = bytes.iter().all(|&byte| matches!(byte, b' ' | b'\t'));
        let line_indent = bytes.iter().take_while(|&&byte| byte == b' ').count();
        let keep = match self.block_scalar.as_mut() {
            None => return false,
            Some(_) if document_marker => false,
            Some(_) if blank => true,
            Some(active) => match active.content_indent {
                None => {
                    let inside = active
                        .header_indent
                        .is_none_or(|header| line_indent > header);
                    if inside {
                        active.content_indent = Some(line_indent);
                    }
                    inside
                }
                Some(min_indent) => line_indent >= min_indent,
            },
        };
        if !keep {
            self.block_scalar = None;
        }
        self.boundary = Boundary::Whitespace;
        keep
    }

    /// Scans one logical line outside an active block scalar.
    fn scan_line(&mut self, line: &str) -> Result<(), &'static str> {
        let bytes = line.as_bytes();
        if bytes.iter().all(|&byte| matches!(byte, b' ' | b'\t')) {
            if self.scalar == ScalarMode::Double {
                self.escaped = false;
            } else if self.scalar == ScalarMode::None {
                self.boundary = Boundary::Whitespace;
            }
            return Ok(());
        }
        let line_indent = bytes.iter().take_while(|&&byte| byte == b' ').count();
        let comment_only = self.scalar != ScalarMode::Single
            && self.scalar != ScalarMode::Double
            && bytes
                .iter()
                .find(|&&byte| !matches!(byte, b' ' | b'\t'))
                .is_some_and(|&byte| byte == b'#');
        if !comment_only
            && self
                .pending_block_indent
                .is_some_and(|pending| line_indent <= pending)
        {
            self.pending_block_indent = None;
        }
        let continuation_base = self.plain_continuation.filter(|&base| line_indent > base);
        if continuation_base.is_none() && self.scalar == ScalarMode::Plain {
            self.scalar = ScalarMode::None;
        }
        self.can_start_quote = continuation_base.is_none();
        let mut value_base_indent = continuation_base.unwrap_or(line_indent);
        self.plain_continuation = None;
        let mut line_context = LineContext {
            first_key_col: first_key_column(line),
            ..LineContext::default()
        };
        let mut index = 0;
        while index < bytes.len() {
            if self.advance_quote(bytes, &mut index) {
                continue;
            }
            if self.handle_unquoted(bytes, &mut index, &mut value_base_indent, &mut line_context)? {
                break;
            }
        }
        if self.scalar == ScalarMode::Double {
            self.escaped = false;
        } else if self.scalar != ScalarMode::Single {
            self.boundary = Boundary::Whitespace;
        }
        if self.scalar == ScalarMode::Plain {
            self.plain_continuation = Some(value_base_indent);
        }
        if self.block_scalar.is_some() || self.scalar != ScalarMode::None {
            self.pending_block_indent = None;
        } else if let Some(pending) = line_context.pending_value_indent {
            self.pending_block_indent = Some(pending);
        } else if line_context.saw_node_token {
            self.pending_block_indent = None;
        }
        Ok(())
    }

    /// Advances `index` while inside a quoted scalar.
    ///
    /// Returns `true` when the byte at `index` was handled inside a quote and
    /// the caller should continue scanning at the updated `index`.
    fn advance_quote(&mut self, bytes: &[u8], index: &mut usize) -> bool {
        let byte = bytes[*index];
        match self.scalar {
            ScalarMode::Single => {
                if byte == b'\'' {
                    if bytes.get(*index + 1).is_some_and(|next| *next == b'\'') {
                        *index += 2;
                        return true;
                    }
                    self.scalar = ScalarMode::None;
                    self.boundary = Boundary::Content;
                    self.can_start_quote = false;
                }
                *index += 1;
                true
            }
            ScalarMode::Double => {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.scalar = ScalarMode::None;
                    self.boundary = Boundary::Content;
                    self.can_start_quote = false;
                }
                *index += 1;
                true
            }
            ScalarMode::None | ScalarMode::Plain => false,
        }
    }

    /// Updates flow nesting and scalar state for a flow indicator byte.
    const fn apply_flow_indicator(&mut self, byte: u8) -> Result<(), &'static str> {
        if self.flow_depth > MAX_MCP_PARSE_DEPTH {
            return Err(FLOW_DEPTH_ERROR);
        }
        let structural = match byte {
            b'[' | b'{' => {
                let structural = self.can_start_quote || self.flow_depth > 0;
                if structural {
                    self.flow_depth = self.flow_depth.saturating_add(1);
                    if self.flow_depth > MAX_MCP_PARSE_DEPTH {
                        return Err(FLOW_DEPTH_ERROR);
                    }
                }
                structural
            }
            b']' | b'}' => {
                let structural = self.flow_depth > 0;
                if structural {
                    self.flow_depth = self.flow_depth.saturating_sub(1);
                }
                structural
            }
            _ => self.flow_depth > 0,
        };
        self.scalar = if structural {
            ScalarMode::None
        } else {
            ScalarMode::Plain
        };
        self.can_start_quote = structural;
        self.boundary = Boundary::Delimiter;
        Ok(())
    }

    /// Updates mapping colon state at `bytes[index]`.
    fn handle_colon(
        &mut self,
        bytes: &[u8],
        index: usize,
        value_base_indent: &mut usize,
        line: &mut LineContext,
    ) {
        self.boundary = Boundary::Delimiter;
        let next = bytes.get(index + 1);
        let mapping = is_mapping_colon(next)
            || (self.flow_depth > 0
                && self.scalar != ScalarMode::Plain
                && matches!(next, Some(b'"' | b'\'')));
        if mapping {
            let key_col = line.first_key_col.unwrap_or(index);
            *value_base_indent = key_col;
            if self.flow_depth == 0 {
                line.mapping_key_indent = Some(key_col);
                line.pending_value_indent = Some(key_col);
            } else {
                line.pending_value_indent = None;
            }
        } else {
            line.pending_value_indent = None;
        }
        line.saw_node_token = true;
        self.scalar = if mapping {
            ScalarMode::None
        } else {
            ScalarMode::Plain
        };
        self.can_start_quote = mapping;
    }

    /// Updates block sequence indicator state at `bytes[index]`.
    fn handle_dash(&mut self, bytes: &[u8], index: usize, line: &mut LineContext) {
        let structural =
            self.scalar != ScalarMode::Plain && is_block_sequence_indicator(bytes, index);
        line.saw_node_token = true;
        if structural {
            if self.flow_depth == 0 {
                line.last_block_indicator_col = Some(index);
                line.pending_value_indent = Some(index);
            } else {
                line.pending_value_indent = None;
            }
        } else {
            self.scalar = ScalarMode::Plain;
            self.can_start_quote = false;
            line.pending_value_indent = None;
        }
        self.boundary = Boundary::Delimiter;
    }

    /// Updates explicit key indicator state at `bytes[index]`.
    fn handle_question(&mut self, bytes: &[u8], index: usize, line: &mut LineContext) {
        let followed_by_space = bytes
            .get(index + 1)
            .is_none_or(|byte| matches!(*byte, b' ' | b'\t'));
        let structural =
            self.flow_depth > 0 || (self.scalar != ScalarMode::Plain && followed_by_space);
        line.saw_node_token = true;
        if structural {
            self.scalar = ScalarMode::None;
            self.can_start_quote = true;
            self.boundary = Boundary::Delimiter;
            if self.flow_depth == 0 {
                line.last_block_indicator_col = Some(index);
                line.pending_value_indent = Some(index);
            } else {
                line.pending_value_indent = None;
            }
        } else {
            self.scalar = ScalarMode::Plain;
            self.can_start_quote = false;
            self.boundary = Boundary::Content;
            line.pending_value_indent = None;
        }
    }

    /// Opens a block scalar at `bytes[index]` when its header is valid.
    fn open_block_scalar(&mut self, bytes: &[u8], index: usize, line: &LineContext) -> bool {
        let Some(header) = block_scalar_header(&bytes[index + 1..]) else {
            return false;
        };
        let parent_indent = line
            .mapping_key_indent
            .or(line.last_block_indicator_col)
            .or(self.pending_block_indent);
        self.scalar = ScalarMode::None;
        self.pending_block_indent = None;
        self.block_scalar = Some(BlockScalar {
            header_indent: parent_indent,
            content_indent: header
                .explicit_indent
                .map(|digit| parent_indent.map_or(digit, |parent| parent.saturating_add(digit))),
        });
        true
    }

    /// Starts or continues a plain scalar at the current byte.
    const fn start_plain_scalar(&mut self) {
        self.scalar = ScalarMode::Plain;
        self.boundary = Boundary::Content;
        self.can_start_quote = false;
    }

    /// Processes one byte outside a quoted scalar.
    ///
    /// `value_base_indent` tracks the indentation of the enclosing mapping key
    /// so continuation lines of a plain scalar value cannot start quotes.
    ///
    /// Returns `true` when the rest of the line must be ignored, either after
    /// a comment starts or a block scalar opens.
    fn handle_unquoted(
        &mut self,
        bytes: &[u8],
        index: &mut usize,
        value_base_indent: &mut usize,
        line: &mut LineContext,
    ) -> Result<bool, &'static str> {
        let byte = bytes[*index];
        match byte {
            b'#' if self.boundary.is_ws() => return Ok(true),
            b'\'' if self.can_start_quote => {
                self.scalar = ScalarMode::Single;
                self.boundary = Boundary::Content;
                self.can_start_quote = false;
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b'"' if self.can_start_quote => {
                self.scalar = ScalarMode::Double;
                self.boundary = Boundary::Content;
                self.can_start_quote = false;
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b'&' | b'*' if self.boundary.is_delim() => {
                reject_anchor_or_alias(bytes, *index)?;
                self.start_plain_scalar();
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b'<' if self.boundary.is_delim() && bytes.get(*index + 1) == Some(&b'<') => {
                reject_merge_key(bytes, *index)?;
                self.start_plain_scalar();
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b'!' if self.boundary.is_delim() && self.can_start_quote => {
                let (next, merge) = scan_tag_token(bytes, *index);
                if merge {
                    return Err("YAML merge keys are not permitted in MCP configuration");
                }
                self.scalar = ScalarMode::None;
                self.can_start_quote = true;
                self.boundary = Boundary::Delimiter;
                *index = next;
                return Ok(false);
            }
            b'|' | b'>'
                if self.boundary.is_delim() && self.can_start_quote && self.flow_depth == 0 =>
            {
                if self.open_block_scalar(bytes, *index, line) {
                    return Ok(true);
                }
                self.start_plain_scalar();
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b':' => self.handle_colon(bytes, *index, value_base_indent, line),
            b'-' => self.handle_dash(bytes, *index, line),
            b'?' => self.handle_question(bytes, *index, line),
            b'[' | b'{' | b']' | b'}' | b',' => {
                self.apply_flow_indicator(byte)?;
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
            b' ' | b'\t' | b'\r' | b'\n' => {
                self.boundary = Boundary::Whitespace;
            }
            _ => {
                self.start_plain_scalar();
                line.saw_node_token = true;
                line.pending_value_indent = None;
            }
        }
        *index += 1;
        Ok(false)
    }
}

/// Rejects YAML anchors, aliases, and merge keys before deserialization so
/// alias expansion cannot allocate unbounded memory prior to structural checks.
///
/// Comments follow YAML 1.2: `#` only starts a comment at the beginning of a
/// line or directly after whitespace, never directly after a delimiter such as
/// `:`, so `value#tag` keeps scanning as plain scalar text and cannot hide an
/// anchor in the remainder of the line.
///
/// YAML block scalars (`|` and `>`) are tracked with full parent-indentation
/// context, and node tags are consumed without hiding following anchors, so
/// quote characters and comments inside raw block content cannot desynchronize
/// the quote state and hide anchors or aliases in later lines.
fn reject_yaml_aliases_and_merges(input: &str) -> Result<(), &'static str> {
    let mut scanner = AliasScanner::default();
    scanner.scan(input)?;
    if matches!(scanner.scalar, ScalarMode::Single | ScalarMode::Double) || scanner.flow_depth > 0 {
        return Err("unterminated YAML quoted scalar or flow collection in MCP configuration");
    }
    Ok(())
}

/// Map key type that accepts JSON strings and YAML scalar keys while rejecting
/// complex keys such as sequences or mappings.
struct StrictKey(String);

impl<'de> Deserialize<'de> for StrictKey {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(StrictKeyVisitor)
    }
}

/// Visitor converting scalar map keys into their string form.
struct StrictKeyVisitor;

impl Visitor<'_> for StrictKeyVisitor {
    type Value = StrictKey;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a scalar map key")
    }

    fn visit_str<E: DeError>(self, value: &str) -> Result<Self::Value, E> {
        Ok(StrictKey(value.to_owned()))
    }

    fn visit_string<E: DeError>(self, value: String) -> Result<Self::Value, E> {
        Ok(StrictKey(value))
    }

    fn visit_bool<E: DeError>(self, value: bool) -> Result<Self::Value, E> {
        Ok(StrictKey(value.to_string()))
    }

    fn visit_i64<E: DeError>(self, value: i64) -> Result<Self::Value, E> {
        Ok(StrictKey(value.to_string()))
    }

    fn visit_u64<E: DeError>(self, value: u64) -> Result<Self::Value, E> {
        Ok(StrictKey(value.to_string()))
    }

    fn visit_f64<E: DeError>(self, value: f64) -> Result<Self::Value, E> {
        Ok(StrictKey(value.to_string()))
    }

    fn visit_unit<E: DeError>(self) -> Result<Self::Value, E> {
        Ok(StrictKey("null".to_owned()))
    }
}

/// Deserialize seed that builds a [`Value`] while enforcing the MCP parse
/// depth and node-count ceilings and rejecting duplicate object keys.
struct StrictValueSeed<'a> {
    depth: usize,
    nodes: &'a mut usize,
}

impl<'a> StrictValueSeed<'a> {
    /// Creates a root seed sharing the caller's node counter.
    const fn new(nodes: &'a mut usize) -> Self {
        Self { depth: 0, nodes }
    }
}

impl<'de> DeserializeSeed<'de> for StrictValueSeed<'_> {
    type Value = Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        *self.nodes = self.nodes.saturating_add(1);
        if *self.nodes > MAX_MCP_PARSE_NODES {
            return Err(DeError::custom(
                "MCP configuration exceeds maximum node count",
            ));
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for StrictValueSeed<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON or YAML value")
    }

    fn visit_bool<E: DeError>(self, value: bool) -> Result<Self::Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E: DeError>(self, value: i64) -> Result<Self::Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E: DeError>(self, value: u64) -> Result<Self::Value, E> {
        Ok(Value::from(value))
    }

    fn visit_f64<E: DeError>(self, value: f64) -> Result<Self::Value, E> {
        Ok(serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number))
    }

    fn visit_str<E: DeError>(self, value: &str) -> Result<Self::Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_string<E: DeError>(self, value: String) -> Result<Self::Value, E> {
        Ok(Value::String(value))
    }

    fn visit_unit<E: DeError>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_none<E: DeError>(self) -> Result<Self::Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<S: SeqAccess<'de>>(self, mut sequence: S) -> Result<Self::Value, S::Error> {
        if self.depth > MAX_MCP_PARSE_DEPTH {
            return Err(DeError::custom(
                "MCP configuration exceeds maximum nesting depth",
            ));
        }
        let child_depth = self.depth.saturating_add(1);
        let nodes = self.nodes;
        let mut values = Vec::new();
        while let Some(value) = sequence.next_element_seed(StrictValueSeed {
            depth: child_depth,
            nodes: &mut *nodes,
        })? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        if self.depth > MAX_MCP_PARSE_DEPTH {
            return Err(DeError::custom(
                "MCP configuration exceeds maximum nesting depth",
            ));
        }
        let child_depth = self.depth.saturating_add(1);
        let nodes = self.nodes;
        let mut object = serde_json::Map::new();
        while let Some(key) = map.next_key::<StrictKey>()? {
            let key = key.0;
            if object.contains_key(&key) {
                return Err(DeError::custom("duplicate key"));
            }
            let value = map.next_value_seed(StrictValueSeed {
                depth: child_depth,
                nodes: &mut *nodes,
            })?;
            object.insert(key, value);
        }
        Ok(Value::Object(object))
    }
}

/// Parses a JSON MCP configuration with depth, node, and duplicate-key limits.
fn parse_strict_json(text: &str) -> Result<Value, &'static str> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let mut nodes = 0_usize;
    let value = StrictValueSeed::new(&mut nodes)
        .deserialize(&mut deserializer)
        .map_err(|_| "invalid JSON MCP configuration")?;
    deserializer
        .end()
        .map_err(|_| "trailing data in JSON MCP configuration")?;
    Ok(value)
}

/// Parses a single-document YAML MCP configuration with alias rejection and
/// depth, node, and duplicate-key limits.
fn parse_strict_yaml(text: &str) -> Result<Value, &'static str> {
    reject_yaml_aliases_and_merges(text)?;
    let mut documents = serde_yaml_ng::Deserializer::from_str(text);
    let Some(document) = documents.next() else {
        return Err("YAML MCP configuration contains no document");
    };
    let mut nodes = 0_usize;
    let value = StrictValueSeed::new(&mut nodes)
        .deserialize(document)
        .map_err(|_| "invalid YAML MCP configuration")?;
    if documents.next().is_some() {
        return Err("multi-document YAML MCP configuration is not allowed");
    }
    Ok(value)
}

fn mcp_env_secret_count(text: &str, source_rel: &str) -> usize {
    if is_yaml(source_rel) {
        return parse_strict_yaml(text).map_or(1, |mut value| scrub_json_env_values(&mut value));
    }
    if is_json(source_rel) {
        return parse_strict_json(text).map_or(1, |mut value| scrub_json_env_values(&mut value));
    }
    if is_toml(source_rel) {
        return scrub_mcp_toml(text).1;
    }
    scrub_mcp_env_lines(text).1
}

fn scrub_mcp_env_secrets(text: &str, source_rel: &str) -> (String, usize) {
    if is_yaml(source_rel) {
        let Ok(mut value) = parse_strict_yaml(text) else {
            return (text.to_owned(), 1);
        };
        let count = scrub_json_env_values(&mut value);
        if count == 0 {
            return (text.to_owned(), 0);
        }
        return serde_yaml_ng::to_string(&value).map_or_else(
            |_| (text.to_owned(), 1),
            |serialized| (preserve_trailing_newline(text, serialized), count),
        );
    }
    if is_json(source_rel) {
        // Unparseable JSON (including JSONC comments or trailing data) is
        // fail-closed: never fall through to a line-based scan that could
        // report zero findings for a one-line document holding raw secrets.
        let Ok(mut value) = parse_strict_json(text) else {
            return (text.to_owned(), 1);
        };
        let count = scrub_json_env_values(&mut value);
        if count == 0 {
            return (text.to_owned(), 0);
        }
        return serde_json::to_string_pretty(&value).map_or_else(
            |_| (text.to_owned(), 1),
            |serialized| (preserve_trailing_newline(text, serialized), count),
        );
    }
    if is_toml(source_rel) {
        return scrub_mcp_toml(text);
    }
    scrub_mcp_env_lines(text)
}

/// Split a TOML line at the first `#` that starts a comment outside strings.
fn split_toml_comment(text: &str) -> (&str, &str) {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (index, character) in text.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '#' => return (&text[..index], &text[index..]),
                _ => {}
            }
        }
    }
    (text, "")
}

fn parse_toml_key_path(raw: &str) -> Result<Vec<String>, ()> {
    let mut parts = Vec::new();
    let mut rest = raw.trim();
    if rest.is_empty() {
        return Err(());
    }
    loop {
        rest = rest.trim_start();
        let (segment, remainder) = parse_toml_key_segment(rest)?;
        parts.push(segment);
        let remainder = remainder.trim_start();
        if remainder.is_empty() {
            return Ok(parts);
        }
        rest = remainder.strip_prefix('.').ok_or(())?;
    }
}

fn parse_toml_key_segment(raw: &str) -> Result<(String, &str), ()> {
    if let Some(rest) = raw.strip_prefix('"') {
        let mut value = String::new();
        let mut characters = rest.char_indices();
        while let Some((index, character)) = characters.next() {
            match character {
                '\\' => {
                    let (_, escaped) = characters.next().ok_or(())?;
                    match escaped {
                        'b' => value.push('\u{0008}'),
                        't' => value.push('\t'),
                        'n' => value.push('\n'),
                        'f' => value.push('\u{000c}'),
                        'r' => value.push('\r'),
                        '"' => value.push('"'),
                        '\\' => value.push('\\'),
                        'u' => value.push(decode_toml_unicode_escape(&mut characters, 4)?),
                        'U' => value.push(decode_toml_unicode_escape(&mut characters, 8)?),
                        _ => return Err(()),
                    }
                }
                '"' => return Ok((value, &rest[index + 1..])),
                character if character.is_control() => return Err(()),
                _ => value.push(character),
            }
        }
        return Err(());
    }
    if let Some(rest) = raw.strip_prefix('\'') {
        let end = rest.find('\'').ok_or(())?;
        let value = &rest[..end];
        if value.chars().any(char::is_control) {
            return Err(());
        }
        return Ok((value.to_owned(), &rest[end + 1..]));
    }
    let end = raw
        .find(|character: char| {
            !(character.is_ascii_alphanumeric() || character == '_' || character == '-')
        })
        .unwrap_or(raw.len());
    if end == 0 {
        return Err(());
    }
    Ok((raw[..end].to_owned(), &raw[end..]))
}

fn find_toml_header_close(text: &str, double: bool) -> Option<usize> {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let bytes = text.as_bytes();
    for (index, character) in text.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                ']' => {
                    if !double {
                        return Some(index);
                    }
                    if bytes.get(index + 1) == Some(&b']') {
                        return Some(index);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn parse_toml_header(trimmed: &str) -> Result<Option<Vec<String>>, ()> {
    let Some(rest) = trimmed.strip_prefix('[') else {
        return Ok(None);
    };
    let (body, after) = if let Some(array) = rest.strip_prefix('[') {
        let Some(end) = find_toml_header_close(array, true) else {
            return Err(());
        };
        (&array[..end], &array[end + 2..])
    } else {
        let Some(end) = find_toml_header_close(rest, false) else {
            return Err(());
        };
        (&rest[..end], &rest[end + 1..])
    };
    if !after.trim().is_empty() {
        return Err(());
    }
    parse_toml_key_path(body).map(Some)
}

fn find_toml_assignment(code: &str) -> Option<usize> {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    for (index, character) in code.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '=' => return Some(index),
                _ => {}
            }
        }
    }
    None
}

fn skip_inline_whitespace(text: &str, mut index: usize) -> usize {
    while text
        .as_bytes()
        .get(index)
        .is_some_and(u8::is_ascii_whitespace)
    {
        index += 1;
    }
    index
}

fn find_inline_equals(text: &str) -> Option<usize> {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let mut depth = 0_usize;
    for (index, character) in text.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    if depth == 0 {
                        return None;
                    }
                    depth -= 1;
                }
                '=' if depth == 0 => return Some(index),
                ',' if depth == 0 => return None,
                _ => {}
            }
        }
    }
    None
}

fn find_toml_value_end(text: &str, start: usize) -> usize {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let mut depth = 0_usize;
    for (offset, character) in text[start..].char_indices() {
        let index = start + offset;
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    if depth == 0 {
                        return index;
                    }
                    depth -= 1;
                }
                ',' if depth == 0 => return index,
                _ => {}
            }
        }
    }
    text.len()
}

fn find_toml_inline_table_close(text: &str) -> Option<usize> {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let mut depth = 0_usize;
    for (index, character) in text.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '{' => depth += 1,
                '}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

fn find_toml_array_close(text: &str) -> Option<usize> {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let mut depth = 0_usize;
    for (index, character) in text.char_indices() {
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '[' => depth += 1,
                ']' => {
                    if depth == 0 {
                        return None;
                    }
                    depth -= 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Find the end of one top-level array element. The returned flag is false when
/// a nested delimiter or quoted string remains unclosed.
fn find_toml_array_element_end(text: &str, start: usize) -> (usize, bool) {
    let mut in_basic = false;
    let mut in_literal = false;
    let mut escaped = false;
    let mut depth = 0_usize;
    for (offset, character) in text[start..].char_indices() {
        let index = start + offset;
        if in_basic {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_basic = false;
            }
        } else if in_literal {
            if character == '\'' {
                in_literal = false;
            }
        } else {
            match character {
                '"' => in_basic = true,
                '\'' => in_literal = true,
                '{' | '[' => depth += 1,
                '}' | ']' => {
                    if depth == 0 {
                        return (index, false);
                    }
                    depth -= 1;
                }
                ',' if depth == 0 => return (index, true),
                _ => {}
            }
        }
    }
    (text.len(), depth == 0 && !in_basic && !in_literal)
}

/// Decode `\uXXXX` or `\UXXXXXXXX` TOML Unicode escape digits.
///
/// Returns `Err(())` for a truncated escape, non-hex digits, or a code point
/// that is not a valid Unicode scalar value.
fn decode_toml_unicode_escape(
    characters: &mut impl Iterator<Item = (usize, char)>,
    width: usize,
) -> Result<char, ()> {
    let mut digits = String::with_capacity(width);
    for _ in 0..width {
        let (_, digit) = characters.next().ok_or(())?;
        if !digit.is_ascii_hexdigit() {
            return Err(());
        }
        digits.push(digit);
    }
    let code = u32::from_str_radix(&digits, 16).map_err(|_| ())?;
    char::from_u32(code).ok_or(())
}

/// Parse one TOML scalar and return its decoded text plus its source length.
///
/// Arrays, inline tables, and empty values return `Ok(None)`. Unterminated
/// strings and invalid Unicode escapes fail so callers can fail closed.
fn parse_toml_scalar(value: &str) -> Result<Option<(String, usize)>, ()> {
    if value.is_empty() {
        return Ok(None);
    }
    if let Some(rest) = value.strip_prefix('"') {
        let mut decoded = String::new();
        let mut characters = rest.char_indices();
        while let Some((index, character)) = characters.next() {
            if character == '\\' {
                let Some((_, escaped)) = characters.next() else {
                    return Err(());
                };
                match escaped {
                    'n' => decoded.push('\n'),
                    't' => decoded.push('\t'),
                    'r' => decoded.push('\r'),
                    'u' => decoded.push(decode_toml_unicode_escape(&mut characters, 4)?),
                    'U' => decoded.push(decode_toml_unicode_escape(&mut characters, 8)?),
                    _ => decoded.push(escaped),
                }
            } else if character == '"' {
                return Ok(Some((decoded, index + 2)));
            } else {
                decoded.push(character);
            }
        }
        return Err(());
    }
    if let Some(rest) = value.strip_prefix('\'') {
        let Some(end) = rest.find('\'') else {
            return Err(());
        };
        return Ok(Some((rest[..end].to_owned(), end + 2)));
    }
    if value.starts_with('[') || value.starts_with('{') {
        return Ok(None);
    }
    let end = value.find(char::is_whitespace).unwrap_or(value.len());
    if end == 0 {
        return Ok(None);
    }
    Ok(Some((value[..end].to_owned(), end)))
}

fn scrub_mcp_toml(text: &str) -> (String, usize) {
    let mut output = Vec::new();
    let mut in_env_section = false;
    let mut count = 0;
    let mut malformed = false;

    for line in text.lines() {
        let (code, comment) = split_toml_comment(line);
        let trimmed = code.trim_start();
        if trimmed.is_empty() {
            output.push(line.to_owned());
            continue;
        }
        if trimmed.starts_with('[') {
            match parse_toml_header(trimmed) {
                Ok(Some(path)) => {
                    in_env_section = path.iter().any(|segment| is_env_container(segment));
                }
                Ok(None) => {}
                Err(()) => malformed = true,
            }
            output.push(line.to_owned());
            continue;
        }

        let (rewritten, line_count, line_malformed) =
            scrub_toml_assignment(code, in_env_section, 0);
        count += line_count;
        malformed |= line_malformed;
        if line_count == 0 && !line_malformed {
            output.push(line.to_owned());
        } else {
            let mut rebuilt = rewritten;
            rebuilt.push_str(comment);
            output.push(rebuilt);
        }
    }

    if malformed && count == 0 {
        count = 1;
    }
    let mut result = output.join("\n");
    if text.ends_with('\n') {
        result.push('\n');
    }
    (result, count)
}

fn scrub_toml_assignment(code: &str, in_env_section: bool, depth: usize) -> (String, usize, bool) {
    if depth > MAX_TOML_INLINE_DEPTH {
        return (code.to_owned(), 0, true);
    }
    let Some(equal) = find_toml_assignment(code) else {
        return (code.to_owned(), 0, false);
    };
    let Ok(path) = parse_toml_key_path(&code[..equal]) else {
        return (code.to_owned(), 0, true);
    };
    let Some(last) = path.last() else {
        return (code.to_owned(), 0, true);
    };
    let parent_is_env = path[..path.len() - 1]
        .iter()
        .any(|segment| is_env_container(segment));
    let env_scoped = in_env_section || parent_is_env;

    let value_part = &code[equal + 1..];
    let value_start = skip_inline_whitespace(value_part, 0);
    let leading = &value_part[..value_start];
    let value = &value_part[value_start..];
    let mut result = String::with_capacity(code.len());
    result.push_str(&code[..=equal]);
    result.push_str(leading);

    if value.starts_with('{') {
        let inline_env_scope = env_scoped || is_env_container(last);
        let (rewritten, count, malformed) =
            scrub_toml_inline_table(value, inline_env_scope, depth + 1);
        result.push_str(&rewritten);
        return (result, count, malformed);
    }

    if value.starts_with('[') {
        // Arrays under environment scope are not a legitimate shape and stay
        // fail-closed. Other arrays are still parsed because they can contain
        // inline tables with their own `env` tables.
        if env_scoped || is_env_container(last) || is_secret_env_name(last) {
            result.push_str(value);
            return (result, 0, true);
        }
        let (rewritten, count, malformed) = scrub_toml_array(value, false, depth + 1);
        result.push_str(&rewritten);
        return (result, count, malformed);
    }

    let parsed = match parse_toml_scalar(value) {
        Ok(Some(parsed)) => parsed,
        Ok(None) => {
            result.push_str(value);
            return (result, 0, false);
        }
        Err(()) => {
            result.push_str(value);
            return (result, 0, true);
        }
    };
    let (decoded, token_len) = parsed;
    let trailing = &value[token_len..];
    let malformed = !trailing.trim().is_empty();
    if (env_scoped || is_secret_env_name(last) || contains_url_userinfo(&decoded))
        && !is_env_placeholder(&decoded)
    {
        result.push_str(&quote_redacted_env_value());
        result.push_str(trailing);
        return (result, 1, malformed);
    }
    result.push_str(value);
    (result, 0, malformed)
}

fn scrub_toml_inline_table(text: &str, env_scope: bool, depth: usize) -> (String, usize, bool) {
    if depth > MAX_TOML_INLINE_DEPTH {
        return (text.to_owned(), 0, true);
    }
    let Some(close) = find_toml_inline_table_close(text) else {
        return (text.to_owned(), 0, true);
    };
    let inner = &text[1..close];
    let after = &text[close + 1..];
    let (rewritten, count, mut malformed) = scrub_toml_inline_inner(inner, env_scope, depth);
    if !after.trim().is_empty() {
        malformed = true;
    }
    let mut output = String::with_capacity(text.len() + 1);
    output.push('{');
    output.push_str(&rewritten);
    output.push('}');
    output.push_str(after);
    (output, count, malformed)
}

fn scrub_toml_inline_inner(inner: &str, env_scope: bool, depth: usize) -> (String, usize, bool) {
    if depth > MAX_TOML_INLINE_DEPTH {
        return (inner.to_owned(), 0, true);
    }
    let mut output = String::with_capacity(inner.len());
    let mut cursor = 0;
    let mut count = 0;
    let mut malformed = false;

    loop {
        let whitespace_end = skip_inline_whitespace(inner, cursor);
        output.push_str(&inner[cursor..whitespace_end]);
        cursor = whitespace_end;
        if cursor >= inner.len() {
            break;
        }
        let Some(equal_offset) = find_inline_equals(&inner[cursor..]) else {
            output.push_str(&inner[cursor..]);
            malformed = true;
            break;
        };
        let equal = cursor + equal_offset;
        let Ok(path) = parse_toml_key_path(&inner[cursor..equal]) else {
            output.push_str(&inner[cursor..]);
            malformed = true;
            break;
        };
        let Some(last) = path.last() else {
            output.push_str(&inner[cursor..]);
            malformed = true;
            break;
        };
        let value_start = skip_inline_whitespace(inner, equal + 1);
        let value_end = find_toml_value_end(inner, value_start);
        output.push_str(&inner[cursor..value_start]);
        let value_raw = &inner[value_start..value_end];
        let trimmed_start = value_raw.trim_start();
        let leading_len = value_raw.len() - trimmed_start.len();
        let trailing_ws_start = trimmed_start.trim_end().len();
        let value_trimmed = &trimmed_start[..trailing_ws_start];
        let trailing = &trimmed_start[trailing_ws_start..];
        output.push_str(&value_raw[..leading_len]);

        let parent_is_env = path[..path.len() - 1]
            .iter()
            .any(|segment| is_env_container(segment));
        let local_env_scope = env_scope || parent_is_env;

        if value_trimmed.starts_with('{') {
            let nested_env_scope = local_env_scope || is_env_container(last);
            let (rewritten, nested_count, nested_malformed) =
                scrub_toml_inline_table(value_trimmed, nested_env_scope, depth + 1);
            count += nested_count;
            malformed |= nested_malformed;
            output.push_str(&rewritten);
        } else if value_trimmed.starts_with('[') {
            if local_env_scope || is_env_container(last) || is_secret_env_name(last) {
                malformed = true;
                output.push_str(value_trimmed);
            } else {
                let (rewritten, nested_count, nested_malformed) =
                    scrub_toml_array(value_trimmed, false, depth + 1);
                count += nested_count;
                malformed |= nested_malformed;
                output.push_str(&rewritten);
            }
        } else if value_trimmed.is_empty() {
            malformed = true;
        } else if let Ok(Some((decoded, token_len))) = parse_toml_scalar(value_trimmed) {
            if (local_env_scope || is_secret_env_name(last) || contains_url_userinfo(&decoded))
                && !is_env_placeholder(&decoded)
            {
                output.push_str(&quote_redacted_env_value());
                count += 1;
            } else {
                output.push_str(value_trimmed);
            }
            if !value_trimmed[token_len..].trim().is_empty() {
                malformed = true;
            }
        } else {
            malformed = true;
            output.push_str(value_trimmed);
        }
        output.push_str(trailing);
        cursor = value_end;
        if cursor >= inner.len() {
            break;
        }
        if inner.as_bytes()[cursor] == b',' {
            output.push(',');
            cursor += 1;
        } else {
            malformed = true;
            output.push_str(&inner[cursor..]);
            break;
        }
    }

    (output, count, malformed)
}

fn scrub_toml_array(text: &str, env_scope: bool, depth: usize) -> (String, usize, bool) {
    if depth > MAX_TOML_INLINE_DEPTH || env_scope || !text.starts_with('[') {
        return (text.to_owned(), 0, true);
    }
    let Some(close) = find_toml_array_close(text) else {
        return (text.to_owned(), 0, true);
    };
    let inner = &text[1..close];
    let after = &text[close + 1..];
    let (rewritten, count, mut malformed) = scrub_toml_array_inner(inner, env_scope, depth);
    if !after.trim().is_empty() {
        malformed = true;
    }
    let mut output = String::with_capacity(text.len() + 1);
    output.push('[');
    output.push_str(&rewritten);
    output.push(']');
    output.push_str(after);
    (output, count, malformed)
}

fn scrub_toml_array_inner(inner: &str, env_scope: bool, depth: usize) -> (String, usize, bool) {
    let mut output = String::with_capacity(inner.len());
    let mut cursor = 0;
    let mut count = 0;
    let mut malformed = false;

    loop {
        let whitespace_end = skip_inline_whitespace(inner, cursor);
        output.push_str(&inner[cursor..whitespace_end]);
        cursor = whitespace_end;
        if cursor >= inner.len() {
            break;
        }
        if inner.as_bytes()[cursor] == b',' {
            malformed = true;
            output.push(',');
            cursor += 1;
            continue;
        }

        let (value_end, balanced) = find_toml_array_element_end(inner, cursor);
        if !balanced {
            malformed = true;
        }
        let raw = &inner[cursor..value_end];
        let trimmed_start = raw.trim_start();
        let leading_len = raw.len() - trimmed_start.len();
        let trailing_ws_start = trimmed_start.trim_end().len();
        let value_trimmed = &trimmed_start[..trailing_ws_start];
        let trailing = &trimmed_start[trailing_ws_start..];
        output.push_str(&raw[..leading_len]);

        if value_trimmed.is_empty() {
            malformed = true;
        } else if value_trimmed.starts_with('{') {
            let (rewritten, nested_count, nested_malformed) =
                scrub_toml_inline_table(value_trimmed, env_scope, depth + 1);
            count += nested_count;
            malformed |= nested_malformed;
            output.push_str(&rewritten);
        } else if value_trimmed.starts_with('[') {
            let (rewritten, nested_count, nested_malformed) =
                scrub_toml_array(value_trimmed, env_scope, depth + 1);
            count += nested_count;
            malformed |= nested_malformed;
            output.push_str(&rewritten);
        } else if let Ok(Some((decoded, token_len))) = parse_toml_scalar(value_trimmed) {
            if contains_url_userinfo(&decoded) && !is_env_placeholder(&decoded) {
                output.push_str(&quote_redacted_env_value());
                count += 1;
            } else {
                output.push_str(value_trimmed);
            }
            if !value_trimmed[token_len..].trim().is_empty() {
                malformed = true;
            }
        } else {
            malformed = true;
            output.push_str(value_trimmed);
        }

        output.push_str(trailing);
        cursor = value_end;
        if cursor >= inner.len() {
            break;
        }
        if inner.as_bytes()[cursor] == b',' {
            output.push(',');
            cursor += 1;
        } else {
            malformed = true;
            output.push_str(&inner[cursor..]);
            break;
        }
    }

    (output, count, malformed)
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
    let (code, _) = split_toml_comment(trimmed);
    parse_toml_header(code.trim())
        .ok()
        .flatten()
        .is_some_and(|path| path.iter().any(|segment| is_env_container(segment)))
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

fn is_toml(source_rel: &str) -> bool {
    let lower = source_rel.to_ascii_lowercase();
    Path::new(&lower)
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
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

    fn assert_mcp_secret_blocks_and_redacts(
        source_kind: ImportSource,
        source_rel: &str,
        body: &str,
        marker: &str,
    ) {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, source_rel, body);

        let plan =
            HomeImporter::plan(source_kind, &source, &target, &ImportOptions::default()).unwrap();
        assert!(
            plan.items.iter().any(|item| matches!(
                &item.disposition,
                ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
            )),
            "expected {source_rel} to be blocked"
        );

        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report = HomeImporter::apply(source_kind, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 1);
        assert_eq!(report.blocked_count, 0);

        let target_rel = format!("mcp/{source_rel}");
        let written = fs::read_to_string(target.join(target_rel)).unwrap();
        assert!(!written.contains(marker));
        assert!(written.contains(REDACTED_ENV_VALUE));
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
        std::os::unix::fs::symlink(&outside, source.join("CLAUDE.md")).unwrap();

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
        let (protected, nonce, originals) = protect_env_placeholders(text);
        assert_eq!(nonce, 1);
        assert_eq!(originals.len(), 2);
        assert_eq!(originals[0], "${A}");
        assert_eq!(originals[1], "${B}");
        assert!(protected.contains("< 0 0 >"));
        assert!(protected.contains("< 1 0 >"));
        assert!(protected.contains("< 1 1 >"));
        let restored = restore_env_placeholders(&protected, nonce, &originals);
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

    #[test]
    fn env_placeholder_protection_requires_posix_identifier() {
        assert!(is_posix_env_name("_PRIVATE"));
        assert!(is_posix_env_name("DEMO_API_KEY"));
        assert!(!is_posix_env_name("1BAD"));
        assert!(!is_posix_env_name("A-B"));
        assert!(!is_posix_env_name(""));
        assert!(!is_posix_env_name(&"A".repeat(129)));

        assert!(is_env_placeholder("${DEMO_API_KEY}"));
        assert!(!is_env_placeholder("${unit-test-secret-value}"));
        assert!(!is_env_placeholder("${ A }"));
        assert!(!is_env_placeholder("${}"));

        let (protected, nonce, originals) = protect_env_placeholders("${DEMO_API_KEY}");
        assert_eq!(originals.len(), 1);
        assert_eq!(originals[0], "${DEMO_API_KEY}");
        assert_eq!(
            restore_env_placeholders(&protected, nonce, &originals),
            "${DEMO_API_KEY}"
        );

        let bypass = "${unit-test-secret-value}";
        let (unprotected, _, empty_originals) = protect_env_placeholders(bypass);
        assert_eq!(empty_originals.len(), 0);
        assert_eq!(unprotected, bypass);
    }

    #[test]
    fn non_posix_placeholder_cannot_bypass_mcp_secret_blocking() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let wrapped = concat!("unit", "-test", "-secret", "-value");
        write_candidate(
            &source,
            ".mcp.json",
            &format!(
                "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_API_KEY\":\"${{{wrapped}}}\"}}}}}}}}"
            ),
        );

        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert!(matches!(
            &plan.items[0].disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(plan.items[0].bytes, 0);

        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::ClaudeCode, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 1);
        let written = fs::read_to_string(target.join("mcp/.mcp.json")).unwrap();
        assert!(!written.contains(wrapped));
        assert!(written.contains(REDACTED_ENV_VALUE));
    }

    #[test]
    fn wrapped_token_shape_stays_visible_to_the_outbound_scanner() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let token = concat!("sk", "-", "unit", "test", "wrapped", "value", "123456");
        let value = format!("${{{token}}}");
        write_candidate(
            &source,
            ".mcp.json",
            &format!("{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_VALUE\":\"{value}\"}}}}}}}}"),
        );

        let plan = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert!(matches!(
            &plan.items[0].disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(plan.items[0].bytes, 0);
    }

    #[test]
    fn toml_inline_env_table_redacts_and_preserves_comments() {
        let first = concat!("unit", "-inline", "-value");
        let second = concat!("unit", "-inline", "-other");
        let text = format!(
            "[mcp_servers.demo]\nenv = {{ OPENAI_API_KEY = \"{first}\", OTHER = '{second}' }} # keep section note\n"
        );
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 2);
        assert_eq!(mcp_env_secret_count(&text, "mcp.toml"), 2);
        assert!(!scrubbed.contains(first));
        assert!(!scrubbed.contains(second));
        assert!(scrubbed.contains("[mcp_servers.demo]"));
        assert!(scrubbed.contains("# keep section note"));
        assert_eq!(scrubbed.matches(REDACTED_ENV_VALUE).count(), 2);
    }

    #[test]
    fn toml_inline_env_table_handles_escaped_quotes() {
        let value = concat!("unit", "-quoted", "-value");
        let text = format!("[mcp_servers.demo]\nenv = {{ TOKEN = \"{value}\\\"tail\" }}\n");
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(value));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
    }

    #[test]
    fn toml_inline_env_table_allows_posix_placeholder() {
        let text = "[mcp_servers.demo]\nenv = { OPENAI_API_KEY = \"${OPENAI_API_KEY}\" }\n";
        assert_eq!(mcp_env_secret_count(text, "mcp.toml"), 0);
        let (scrubbed, count) = scrub_mcp_env_secrets(text, "mcp.toml");
        assert_eq!(count, 0);
        assert_eq!(scrubbed, text);
    }

    #[test]
    fn toml_dotted_env_keys_are_redacted_under_any_header() {
        let secrets = [
            concat!("unit", "-dotted", "-key"),
            concat!("unit", "-dotted", "-token"),
            concat!("unit", "-dotted", "-table"),
            concat!("unit", "-dotted", "-password"),
            concat!("unit", "-dotted", "-database"),
        ];
        let text = format!(
            "env.API_KEY = \"{}\"\nmcpServers.foo.env.TOKEN = \"{}\"\n[mcpServers.foo]\nenv.TOKEN = \"{}\"\nenvironment.PASSWORD = '{}'\ndatabase.password = \"{}\"\n",
            secrets[0], secrets[1], secrets[2], secrets[3], secrets[4]
        );
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 5);
        for secret in secrets {
            assert!(!scrubbed.contains(secret));
        }
        assert!(scrubbed.contains("env.API_KEY"));
        assert!(scrubbed.contains("database.password"));
        assert_eq!(mcp_env_secret_count(&text, "mcp.toml"), 5);
    }

    #[test]
    fn toml_env_section_with_comment_is_redacted() {
        let value = concat!("unit", "-section", "-value");
        let text = format!(
            "[mcp_servers.demo.env] # section note\nDEMO_API_KEY = \"{value}\" # value note\n"
        );
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(value));
        assert!(scrubbed.contains("# section note"));
        assert!(scrubbed.contains("# value note"));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
    }

    #[test]
    fn malformed_toml_inline_env_table_fails_closed() {
        let text = concat!(
            "[mcp_servers.demo]\n",
            "env = { OPENAI_API_KEY = \"unit-malformed-value\"\n"
        );
        assert!(mcp_env_secret_count(text, "mcp.toml") >= 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(text, "mcp.toml");
        assert!(count >= 1);
        assert_eq!(scrubbed, text);
    }

    #[test]
    fn malformed_toml_inline_env_table_blocks_redacted_apply() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(
            &source,
            "mcp.toml",
            &format!(
                "[mcp_servers.demo]\nenv = {{ OPENAI_API_KEY = \"{}\"\n",
                concat!("unit", "-malformed", "-value")
            ),
        );
        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 0);
        assert_eq!(report.blocked_count, 1);
        assert!(!target.join("mcp/mcp.toml").exists());
    }

    #[test]
    fn jsonc_json_fails_closed_instead_of_claiming_zero_findings() {
        let value = concat!("unit", "-jsonc", "-value");
        let text = format!(
            "{{\n  // opaque comment\n  \"mcpServers\": {{\"demo\": {{\"env\": {{\"DEMO_API_KEY\": \"{value}\"}}}}}}\n}}\n"
        );
        assert!(mcp_env_secret_count(&text, ".mcp.json") >= 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, ".mcp.json");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, text);
    }

    #[test]
    fn jsonc_json_is_blocked_even_when_redaction_requested() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(
            &source,
            ".mcp.json",
            &format!(
                "{{\n// comment\n\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_API_KEY\":\"{}\"}}}}}}\n}}",
                concat!("unit", "-jsonc", "-blocked")
            ),
        );
        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::ClaudeCode, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 0);
        assert_eq!(report.blocked_count, 1);
        assert!(!target.join("mcp/.mcp.json").exists());
    }

    #[test]
    fn secret_scope_blocks_and_redacts_unshaped_env_values() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let value = concat!("unit", "-scoped", "-value");
        write_candidate(
            &source,
            ".mcp.json",
            &format!(
                "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_SETTING\":\"{value}\"}}}}}}}}"
            ),
        );

        let without_scope = HomeImporter::plan(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        assert_eq!(
            without_scope.items[0].disposition,
            ImportDisposition::Planned
        );

        let mut scope = SecretScope::in_memory();
        scope.set("DEMO_SETTING", value).unwrap();
        let with_scope = HomeImporter::plan_with_secrets(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
            Some(&scope),
        )
        .unwrap();
        assert!(matches!(
            &with_scope.items[0].disposition,
            ImportDisposition::BlockedSecret { .. }
        ));

        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report = HomeImporter::apply_with_secrets(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &options,
            Some(&scope),
        )
        .unwrap();
        assert_eq!(report.written_count, 1);
        let written = fs::read_to_string(target.join("mcp/.mcp.json")).unwrap();
        assert!(!written.contains(value));
        assert!(written.contains("REDACTED"));
    }

    #[test]
    fn expanded_secret_env_names_are_recognized() {
        for name in [
            "PASSWORD",
            "PASSWD",
            "SECRET",
            "TOKEN",
            "CREDENTIAL",
            "CREDENTIALS",
            "AUTHORIZATION",
            "COOKIE",
            "BEARER",
            "APIKEY",
            "API_KEY",
            "PASSPHRASE",
            "DSN",
            "PRIVATE_KEY",
            "DATABASE_URL",
            "OPENAI_APIKEY",
            "DEMO_CONNECTION_STRING",
            "DEMO_CONN_STR",
            "BASIC_AUTH",
            "SESSION_JWT",
            "WEB_COOKIE",
            "API_BEARER",
            "HOOK_WEBHOOK_URL",
            "CACHE_REDIS_URL",
            "DB_POSTGRES_URL",
        ] {
            assert!(is_secret_env_name(name), "{name}");
        }
        for name in ["PATH", "PORT", "DEMO_SETTING", "ENVIRONMENT"] {
            assert!(!is_secret_env_name(name), "{name}");
        }

        let value = concat!("unit", "-env", "-value");
        let json = format!(
            "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"PASSWORD\":\"{value}\",\"DATABASE_URL\":\"{value}\",\"OPENAI_APIKEY\":\"{value}\"}}}}}}}}"
        );
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 3);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 3);
        assert!(!scrubbed.contains(value));
    }

    #[test]
    fn url_userinfo_values_are_sensitive_in_env_blocks() {
        let value = concat!("postgres", "://unit", ":pass", "@db.example/app");
        let redis = concat!("redis", "://user", ":pass", "@cache:6379/0");
        let empty_user = concat!("redis", "://", ":pass", "@cache:6379/0");
        let empty_password = concat!("postgres", "://user", ":", "@db.example/app");
        assert!(contains_url_userinfo(value));
        assert!(contains_url_userinfo(redis));
        assert!(contains_url_userinfo(empty_user));
        assert!(contains_url_userinfo(empty_password));
        assert!(!contains_url_userinfo(concat!(
            "redis",
            "://",
            ":",
            "@cache:6379/0"
        )));
        assert!(!contains_url_userinfo(concat!(
            "postgres",
            "://db.example/app"
        )));
        assert!(contains_url_userinfo(concat!(
            "postgres",
            "://user@db.example/app"
        )));
        assert!(!contains_url_userinfo(concat!(
            "postgres",
            "://${DB_USER}@db.example/app"
        )));
        assert!(!contains_url_userinfo(concat!(
            "postgres",
            "://${DB_USER}:${DB_PASS}@db.example/app"
        )));
        assert!(contains_url_userinfo(concat!(
            "postgres",
            "://${DB_USER}:rawpass@db.example/app"
        )));
        assert!(!contains_url_userinfo("https://example.invalid"));

        let userinfo = concat!("unit", ":pass");
        let json = format!(
            "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_ENDPOINT\":\"{value}\"}}}}}}}}"
        );
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(userinfo));

        for endpoint in [empty_user, empty_password] {
            let json = format!("{{\"env\":{{\"DEMO_ENDPOINT\":\"{endpoint}\"}}}}");
            assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 1);
            let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
            assert_eq!(count, 1);
            assert!(!scrubbed.contains('@'));
        }

        let toml = format!("[mcp_servers.demo]\nendpoint = \"{value}\"\n");
        let (toml_scrubbed, toml_count) = scrub_mcp_env_secrets(&toml, "mcp.toml");
        assert_eq!(toml_count, 1);
        assert!(!toml_scrubbed.contains(userinfo));
    }

    #[test]
    fn json_and_yaml_env_arrays_are_scrubbed_fail_closed() {
        let first = concat!("unit", "-array", "-one");
        let second = concat!("unit", "-array", "-two");
        let json = format!(
            "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"DEMO_SETTING\":[\"{first}\",42,{{\"nested\":\"{second}\"}}]}}}}}}}}"
        );
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 2);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 2);
        assert!(!scrubbed.contains(first));
        assert!(!scrubbed.contains(second));
        assert_eq!(scrubbed.matches(REDACTED_ENV_VALUE).count(), 2);

        let yaml = format!(
            "mcpServers:\n  demo:\n    env:\n      DEMO_SETTING:\n        - {first}\n        - {second}\n"
        );
        assert_eq!(mcp_env_secret_count(&yaml, "mcp.yaml"), 2);
        let (scrubbed, count) = scrub_mcp_env_secrets(&yaml, "mcp.yaml");
        assert_eq!(count, 2);
        assert!(!scrubbed.contains(first));
        assert!(!scrubbed.contains(second));
        assert_eq!(scrubbed.matches(REDACTED_ENV_VALUE).count(), 2);

        let placeholder = "{\"env\":{\"DEMO_SETTING\":[\"${DEMO_TOKEN}\"]}}";
        assert_eq!(mcp_env_secret_count(placeholder, ".mcp.json"), 0);
        let (scrubbed, count) = scrub_mcp_env_secrets(placeholder, ".mcp.json");
        assert_eq!(count, 0);
        assert_eq!(scrubbed, placeholder);
    }

    #[test]
    fn toml_env_array_values_fail_closed() {
        let inline_value = concat!("unit", "-toml", "-inline-array");
        let inline =
            format!("[mcp_servers.demo]\nenv = {{ DEMO_API_KEY = [\"{inline_value}\"] }}\n");
        assert_eq!(mcp_env_secret_count(&inline, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&inline, "mcp.toml");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, inline);

        let dotted_value = concat!("unit", "-toml", "-dotted-array");
        let dotted = format!("env.DEMO_API_KEY = [\"{dotted_value}\"]\n");
        assert_eq!(mcp_env_secret_count(&dotted, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&dotted, "mcp.toml");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, dotted);

        let section_value = concat!("unit", "-toml", "-section-array");
        let section =
            format!("[mcpServers.demo.env]\nDEMO_API_KEY = [\n  \"{section_value}\"\n]\n");
        assert_eq!(mcp_env_secret_count(&section, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&section, "mcp.toml");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, section);
    }

    #[test]
    fn toml_env_array_values_block_redacted_apply() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let value = concat!("unit", "-toml", "-array", "-blocked");
        write_candidate(
            &source,
            "mcp.toml",
            &format!("[mcp_servers.demo]\nenv = {{ DEMO_API_KEY = [\"{value}\"] }}\n"),
        );
        let options = ImportOptions {
            dry_run: false,
            redact_secrets: true,
            ..ImportOptions::default()
        };
        let report =
            HomeImporter::apply(ImportSource::HermesHome, &source, &target, &options).unwrap();
        assert_eq!(report.written_count, 0);
        assert_eq!(report.blocked_count, 1);
        assert!(!target.join("mcp/mcp.toml").exists());
    }

    #[test]
    fn toml_mcp_server_array_inline_env_is_detected_and_scrubbed() {
        let marker = concat!("unit", "-wave20", "-array", "-marker");
        let text = format!(
            "mcpServers = [{{ env = {{ OPENAI_APIKEY = \"{marker}\" }} }}] # keep array note\n"
        );
        assert_eq!(mcp_env_secret_count(&text, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(marker));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
        assert!(scrubbed.contains("# keep array note"));
        assert_mcp_secret_blocks_and_redacts(ImportSource::HermesHome, "mcp.toml", &text, marker);
    }

    #[test]
    fn toml_unicode_escaped_env_keys_are_detected_and_scrubbed() {
        let inline_marker = concat!("unit", "-wave20", "-unicode", "-inline");
        let inline =
            format!("\"\\u0065nv\" = {{ \"OPENAI_API\\u004bEY\" = \"{inline_marker}\" }}\n");
        assert_eq!(
            parse_toml_key_path("\"\\u0065nv\"").unwrap(),
            vec!["env".to_owned()]
        );
        assert_eq!(mcp_env_secret_count(&inline, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&inline, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(inline_marker));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
        assert_mcp_secret_blocks_and_redacts(
            ImportSource::HermesHome,
            "mcp.toml",
            &inline,
            inline_marker,
        );

        let header_marker = concat!("unit", "-wave20", "-unicode", "-header");
        let header = format!("[mcpServers.\"\\u0065nv\"]\nOPENAI_APIKEY = \"{header_marker}\"\n");
        assert_eq!(mcp_env_secret_count(&header, "mcp.toml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&header, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(header_marker));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
        assert_mcp_secret_blocks_and_redacts(
            ImportSource::HermesHome,
            "mcp.toml",
            &header,
            header_marker,
        );

        assert!(mcp_env_secret_count("\"\\uZZZZ\" = \"placeholder\"\n", "mcp.toml") >= 1);
    }

    #[test]
    fn json_and_yaml_env_arrays_are_detected_and_scrubbed() {
        let json_marker = concat!("unit", "-wave20", "-json", "-array");
        let json = format!("{{\"env\":[{{\"OPENAI_APIKEY\":\"{json_marker}\"}}]}}");
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(json_marker));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
        assert_mcp_secret_blocks_and_redacts(
            ImportSource::ClaudeCode,
            ".mcp.json",
            &json,
            json_marker,
        );

        let yaml_marker = concat!("unit", "-wave20", "-yaml", "-array");
        let yaml = format!("env:\n  - OPENAI_APIKEY: {yaml_marker}\n");
        assert_eq!(mcp_env_secret_count(&yaml, "mcp.yaml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&yaml, "mcp.yaml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(yaml_marker));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));
        assert_mcp_secret_blocks_and_redacts(
            ImportSource::HermesHome,
            "mcp.yaml",
            &yaml,
            yaml_marker,
        );
    }

    #[test]
    fn toml_unicode_escapes_decode_before_url_userinfo_detection() {
        let encoded = concat!("postgres", "\\u003a", "//user", ":pass", "@host.invalid/db");
        let decoded_userinfo = concat!("user", ":pass");
        let text = format!("[mcp_servers.demo]\nENDPOINT = \"{encoded}\"\n");
        let (scrubbed, count) = scrub_mcp_env_secrets(&text, "mcp.toml");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains(decoded_userinfo));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));

        let decoded = concat!("postgres", "://user", ":pass", "@host.invalid/db");
        let parsed = parse_toml_scalar(&format!("\"{encoded}\""))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.0, decoded);
        assert!(contains_url_userinfo(&parsed.0));

        let emoji = parse_toml_scalar("\"\\U0001F600\"").unwrap().unwrap();
        assert_eq!(emoji.0, "\u{1F600}");
        assert!(parse_toml_scalar("\"broken\\u12\"").is_err());
        assert!(parse_toml_scalar("\"broken\\uZZZZ\"").is_err());
        assert!(parse_toml_scalar("\"broken\\U0001F60\"").is_err());
    }

    #[cfg(unix)]
    #[test]
    fn write_atomically_refuses_symlink_parent_before_creating_dirs() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        let outside = temp.path().join("outside");
        fs::create_dir_all(&target).unwrap();
        fs::create_dir_all(&outside).unwrap();
        fs::set_permissions(&outside, fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&outside, target.join("skills")).unwrap();
        let root_mode = fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        let outside_mode = fs::metadata(&outside).unwrap().permissions().mode() & 0o777;

        let error =
            write_atomically(&target, "skills/demo/SKILL.md", b"# skill\n", false).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert!(!outside.join("demo").exists());
        assert_eq!(
            fs::metadata(&outside).unwrap().permissions().mode() & 0o777,
            outside_mode
        );
        assert_eq!(
            fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            root_mode
        );
    }

    #[cfg(unix)]
    #[test]
    fn write_atomically_creates_private_nested_parents() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target");
        fs::create_dir_all(&target).unwrap();
        let outcome =
            write_atomically(&target, "skills/demo/SKILL.md", b"# skill\n", false).unwrap();
        assert_eq!(outcome, WriteOutcome::Written);
        assert_eq!(
            fs::metadata(target.join("skills"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(target.join("skills/demo"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(target.join("skills/demo/SKILL.md"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }

    #[cfg(unix)]
    #[test]
    fn unrelated_symlink_flood_does_not_starve_skill_import() {
        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        let outside = temp.path().join("outside.txt");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::write(&outside, "outside\n").unwrap();
        write_candidate(&source, "AGENTS.md", "# Instructions\n");
        write_candidate(&source, "skills/demo/SKILL.md", "# Demo skill\n");
        for index in 0..40 {
            std::os::unix::fs::symlink(&outside, source.join(format!("000-link-{index:02}")))
                .unwrap();
        }

        let options = ImportOptions {
            max_files: 4,
            ..ImportOptions::default()
        };
        let plan =
            HomeImporter::plan(ImportSource::HermesHome, &source, &target, &options).unwrap();
        assert!(
            plan.items
                .iter()
                .any(|item| item.source_rel == "skills/demo/SKILL.md")
        );
        assert!(
            plan.items
                .iter()
                .all(|item| !item.source_rel.starts_with("000-link-"))
        );
    }

    #[test]
    fn zero_width_and_bidi_path_characters_are_forbidden() {
        for character in [
            '\u{200b}', '\u{200c}', '\u{200d}', '\u{200e}', '\u{200f}', '\u{202e}', '\u{2060}',
            '\u{206a}', '\u{206f}', '\u{feff}',
        ] {
            assert!(is_forbidden_path_char(character), "{character:?}");
        }
        assert!(!is_forbidden_path_char('a'));
        assert!(!is_forbidden_path_char('-'));

        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        let hidden_characters = ['\u{200b}', '\u{2060}'];
        for character in hidden_characters {
            let hidden = format!("skills/demo/{character}SKILL.md");
            write_candidate(&source, &hidden, "# Hidden skill\n");
        }
        let plan = HomeImporter::plan(
            ImportSource::HermesHome,
            &source,
            &target,
            &ImportOptions::default(),
        )
        .unwrap();
        for character in hidden_characters {
            assert!(plan.items.iter().any(|item| {
                item.source_rel.contains(character)
                    && matches!(
                        &item.disposition,
                        ImportDisposition::BlockedUnsafePath { .. }
                    )
            }));
        }
    }

    #[test]
    fn f1_restore_env_placeholders_is_linear_on_many_placeholders() {
        let placeholder_count = 20_000_usize;
        let text = "${VAR_A}".repeat(placeholder_count);
        let started = std::time::Instant::now();
        let (protected, nonce, originals) = protect_env_placeholders(&text);
        assert_eq!(originals.len(), placeholder_count);
        let restored = restore_env_placeholders(&protected, nonce, &originals);
        let elapsed = started.elapsed();
        assert_eq!(restored, text);
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "placeholder round-trip took {elapsed:?}"
        );
    }

    #[test]
    fn f2_yaml_alias_bomb_fails_closed_in_mcp_secret_scan() {
        let bomb = concat!(
            "a: &a [1, 1, 1, 1, 1, 1, 1, 1, 1]\n",
            "b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]\n",
            "c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b]\n",
            "d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c]\n",
            "e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d]\n",
            "f: &f [*e, *e, *e, *e, *e, *e, *e, *e, *e]\n",
            "g: &g [*f, *f, *f, *f, *f, *f, *f, *f, *f]\n",
            "h: &h [*g, *g, *g, *g, *g, *g, *g, *g, *g]\n",
            "i: &i [*h, *h, *h, *h, *h, *h, *h, *h, *h]\n",
        );
        let started = std::time::Instant::now();
        assert_eq!(mcp_env_secret_count(bomb, "mcp.yaml"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(bomb, "mcp.yaml");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, bomb);
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "alias bomb scan took {elapsed:?}"
        );

        let quote_desync = concat!(
            "extra: [a:\"]\n",
            "anchor: &x 1\n",
            "alias: *x\n",
            "z: [b:\"]\n",
        );
        assert_eq!(mcp_env_secret_count(quote_desync, "mcp.yaml"), 1);
        let (desync_scrubbed, desync_count) = scrub_mcp_env_secrets(quote_desync, "mcp.yaml");
        assert_eq!(desync_count, 1);
        assert_eq!(desync_scrubbed, quote_desync);

        let safe = concat!(
            "mcpServers:\n",
            "  demo:\n",
            "    description: \"uses & and * safely\"\n",
            "    env:\n",
            "      API_KEY: \"${API_KEY}\"\n",
        );
        assert_eq!(mcp_env_secret_count(safe, "mcp.yaml"), 0);
        let (safe_scrubbed, safe_count) = scrub_mcp_env_secrets(safe, "mcp.yaml");
        assert_eq!(safe_count, 0);
        assert_eq!(safe_scrubbed, safe);
    }

    #[test]
    fn yaml_block_scalar_attacks_are_rejected_before_deserialization() {
        let attacks = [
            "- |\n  \"\n- &a [1, 2]\n- *a\n",
            "- |\n  \"\n- &a [1, 2]\n- *a\n- |\n  \"\n",
            "- |2\n  \"\n- &a [1, 2]\n- *a\n",
            "- - |\n   \"\n  - &a [1, 2]\n  - *a\n",
            "foo:\n  |\n  \"\nbar: &a [1, 2]\nbaz: *a\n",
            "-\n  |\n  \"\n- &a [1, 2]\n- *a\n",
            "foo: !!str |\n  \"\nbar: &a [1, 2]\nbaz: *a\n",
            "- !!str |\n  \"\n- &a [1, 2]\n- *a\n",
            "? |\n  \"\n: &a [1, 2]\n",
            "  - a: |\n      \"\n  - b: &a [1, 2]\n",
        ];
        for attack in attacks {
            assert_eq!(
                parse_strict_yaml(attack).err(),
                Some("YAML anchors and aliases are not allowed"),
                "{attack:?}"
            );
            assert_eq!(mcp_env_secret_count(attack, "mcp.yaml"), 1, "{attack:?}");
        }

        let merge_tag_attacks = [
            "foo: !!merge [1, 2]\n",
            "items:\n  - !!merge\n",
            "!!merge\n",
        ];
        for attack in merge_tag_attacks {
            assert_eq!(
                parse_strict_yaml(attack).err(),
                Some("YAML merge keys are not permitted in MCP configuration"),
                "{attack:?}"
            );
            assert_eq!(mcp_env_secret_count(attack, "mcp.yaml"), 1, "{attack:?}");
        }

        for unterminated in ["foo: \"unterminated\n", "foo: [1, 2\n"] {
            assert_eq!(
                parse_strict_yaml(unterminated).err(),
                Some("unterminated YAML quoted scalar or flow collection in MCP configuration"),
                "{unterminated:?}"
            );
            assert_eq!(
                mcp_env_secret_count(unterminated, "mcp.yaml"),
                1,
                "{unterminated:?}"
            );
        }
    }

    #[test]
    fn yaml_block_scalars_with_literal_markers_and_quoted_urls_parse_cleanly() {
        let text = concat!(
            "items:\n",
            "  - |\n",
            "    cmd --flag &other *star\n",
            "    <<: literal\n",
            "url: \"https://example.test/path?a=1&b=2#fragment\"\n",
        );
        let parsed = parse_strict_yaml(text).unwrap();
        let object = parsed.as_object().unwrap();
        assert_eq!(
            object.get("url").and_then(Value::as_str),
            Some("https://example.test/path?a=1&b=2#fragment")
        );
        let items = object.get("items").and_then(Value::as_array).unwrap();
        assert_eq!(
            items.first().and_then(Value::as_str),
            Some("cmd --flag &other *star\n<<: literal\n")
        );
        assert_eq!(mcp_env_secret_count(text, "mcp.yaml"), 0);
        let (scrubbed, count) = scrub_mcp_env_secrets(text, "mcp.yaml");
        assert_eq!(count, 0);
        assert_eq!(scrubbed, text);
    }

    #[test]
    fn f3_duplicate_json_and_yaml_keys_fail_closed_in_mcp_secret_scan() {
        let secret = concat!("unit", "-duplicate", "-secret");
        let json = format!(
            "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"API_KEY\":\"{secret}\",\"API_KEY\":\"${{API_KEY}}\"}}}}}}}}"
        );
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 1);
        assert_eq!(scrubbed, json);

        let yaml = format!(
            "mcpServers:\n  demo:\n    env:\n      API_KEY: \"{secret}\"\n      API_KEY: \"${{API_KEY}}\"\n"
        );
        assert_eq!(mcp_env_secret_count(&yaml, "mcp.yaml"), 1);
        let (yaml_scrubbed, yaml_count) = scrub_mcp_env_secrets(&yaml, "mcp.yaml");
        assert_eq!(yaml_count, 1);
        assert_eq!(yaml_scrubbed, yaml);

        let duplicate_json_placeholders =
            "{\"env\":{\"API_KEY\":\"${API_KEY}\",\"API_KEY\":\"${API_KEY}\"}}";
        assert_eq!(
            mcp_env_secret_count(duplicate_json_placeholders, ".mcp.json"),
            1
        );
        let duplicate_yaml_placeholders =
            "env:\n  API_KEY: \"${API_KEY}\"\n  API_KEY: \"${API_KEY}\"\n";
        assert_eq!(
            mcp_env_secret_count(duplicate_yaml_placeholders, "mcp.yaml"),
            1
        );

        let temp = tempdir().unwrap();
        let source = temp.path().join("source");
        let target = temp.path().join("target");
        fs::create_dir_all(&source).unwrap();
        fs::create_dir_all(&target).unwrap();
        write_candidate(&source, ".mcp.json", &json);
        let json_plan = HomeImporter::plan_with_secrets(
            ImportSource::ClaudeCode,
            &source,
            &target,
            &ImportOptions::default(),
            None,
        )
        .unwrap();
        let json_item = json_plan
            .items
            .iter()
            .find(|item| item.source_rel == ".mcp.json")
            .unwrap();
        assert!(matches!(
            &json_item.disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(json_plan.blocked_count, 1);

        let yaml_temp = tempdir().unwrap();
        let yaml_source = yaml_temp.path().join("source");
        let yaml_target = yaml_temp.path().join("target");
        fs::create_dir_all(&yaml_source).unwrap();
        fs::create_dir_all(&yaml_target).unwrap();
        write_candidate(&yaml_source, "mcp.yaml", &yaml);
        let yaml_plan = HomeImporter::plan_with_secrets(
            ImportSource::HermesHome,
            &yaml_source,
            &yaml_target,
            &ImportOptions::default(),
            None,
        )
        .unwrap();
        let yaml_item = yaml_plan
            .items
            .iter()
            .find(|item| item.source_rel == "mcp.yaml")
            .unwrap();
        assert!(matches!(
            &yaml_item.disposition,
            ImportDisposition::BlockedSecret { finding_count } if *finding_count >= 1
        ));
        assert_eq!(yaml_plan.blocked_count, 1);
    }

    #[test]
    fn f4_passwordless_url_userinfo_token_is_detected_and_scrubbed() {
        let raw_url = concat!("https://", "custom_token_val", "@", "git.invalid/repo.git");
        let placeholder_url = concat!("https://", "${GIT_TOKEN}", "@", "git.invalid/repo.git");
        assert!(contains_url_userinfo(raw_url));
        assert!(!contains_url_userinfo(placeholder_url));

        let json =
            format!("{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"GIT_REMOTE\":\"{raw_url}\"}}}}}}}}");
        assert_eq!(mcp_env_secret_count(&json, ".mcp.json"), 1);
        let (scrubbed, count) = scrub_mcp_env_secrets(&json, ".mcp.json");
        assert_eq!(count, 1);
        assert!(!scrubbed.contains("custom_token_val"));
        assert!(scrubbed.contains(REDACTED_ENV_VALUE));

        let safe_json = format!(
            "{{\"mcpServers\":{{\"demo\":{{\"env\":{{\"GIT_REMOTE\":\"{placeholder_url}\"}}}}}}}}"
        );
        assert_eq!(mcp_env_secret_count(&safe_json, ".mcp.json"), 0);
        let (safe_scrubbed, safe_count) = scrub_mcp_env_secrets(&safe_json, ".mcp.json");
        assert_eq!(safe_count, 0);
        assert_eq!(safe_scrubbed, safe_json);
    }

    #[test]
    fn yaml_block_scalar_parent_columns_follow_leading_indicators() {
        for (line, expected_key_col) in [
            (": |", Some(0)),
            (": key: |", Some(2)),
            ("? key: |", Some(2)),
            ("? |", Some(0)),
            ("- |", Some(0)),
            ("  - key: |", Some(4)),
        ] {
            assert_eq!(
                first_key_column(line),
                expected_key_col,
                "first key column for {line:?}"
            );
        }

        for (line, expected_header) in [
            (": |", Some(0)),
            (": key: |", Some(2)),
            ("? key: |", Some(2)),
            ("? |", Some(0)),
            ("- |", Some(0)),
            ("  - key: |", Some(4)),
        ] {
            let mut scanner = AliasScanner::default();
            assert!(scanner.scan(line).is_ok(), "{line:?}");
            let actual = scanner.block_scalar.and_then(|block| block.header_indent);
            assert_eq!(actual, expected_header, "block scalar parent for {line:?}");
        }
    }

    #[test]
    fn compact_explicit_key_block_scalar_scoping_is_enforced() {
        let valid = "? key: |\n    &a x: 1\n    &b y: *a\n";
        assert!(
            reject_yaml_aliases_and_merges(valid).is_ok(),
            "valid compact explicit-key block scalar rejected: {:?}",
            reject_yaml_aliases_and_merges(valid).err()
        );

        let valid_sequence = "items:\n  - key: |\n      &a x: 1\n      &b y: *a\n";
        assert!(
            parse_strict_yaml(valid_sequence).is_ok(),
            "valid compact mapping block scalar rejected: {:?}",
            parse_strict_yaml(valid_sequence).err()
        );
        assert_eq!(mcp_env_secret_count(valid_sequence, "mcp.yaml"), 0);

        let post_block = "? key: |\n    &a x: 1\n  &a [1, 2]\n";
        assert_eq!(
            parse_strict_yaml(post_block).err(),
            Some("YAML anchors and aliases are not allowed"),
            "{post_block:?}"
        );
        assert_eq!(mcp_env_secret_count(post_block, "mcp.yaml"), 1);

        let colon_block = ": |\n  \"\nbar: &a [1, 2]\n";
        assert_eq!(
            parse_strict_yaml(colon_block).err(),
            Some("YAML anchors and aliases are not allowed"),
            "{colon_block:?}"
        );
        assert_eq!(mcp_env_secret_count(colon_block, "mcp.yaml"), 1);

        let colon_mapping = ": key: |\n  &a x: 1\n  &b y: *a\n";
        assert_eq!(
            parse_strict_yaml(colon_mapping).err(),
            Some("YAML anchors and aliases are not allowed"),
            "{colon_mapping:?}"
        );
        assert_eq!(mcp_env_secret_count(colon_mapping, "mcp.yaml"), 1);
    }

    #[test]
    fn yaml_verbatim_merge_tag_is_rejected() {
        assert!(scan_tag_token(b"!!merge [1]", 0).1);
        assert!(scan_tag_token(b"!<tag:yaml.org,2002:merge> [1]", 0).1);
        for attack in ["foo: !!merge [1, 2]\n", "foo: !<tag:yaml.org,2002:merge>\n"] {
            assert_eq!(
                parse_strict_yaml(attack).err(),
                Some("YAML merge keys are not permitted in MCP configuration"),
                "{attack:?}"
            );
            assert_eq!(mcp_env_secret_count(attack, "mcp.yaml"), 1);
        }
    }

    #[test]
    fn yaml_flow_collection_depth_is_rejected_before_deserialization() {
        let exact = format!(
            "{}1{}",
            "[".repeat(MAX_MCP_PARSE_DEPTH),
            "]".repeat(MAX_MCP_PARSE_DEPTH)
        );
        assert!(reject_yaml_aliases_and_merges(&exact).is_ok());

        let over_depth = MAX_MCP_PARSE_DEPTH + 1;
        let over = format!("{}1{}", "[".repeat(over_depth), "]".repeat(over_depth));
        assert_eq!(
            parse_strict_yaml(&over).err(),
            Some(FLOW_DEPTH_ERROR),
            "depth {over_depth}"
        );
        assert_eq!(mcp_env_secret_count(&over, "mcp.yaml"), 1);
    }
}
