//! Remote Skills Hub discovery, static security auditing, and verified atomic installation.
//!
//! Supports four canonical remote index sources (`Official`, `GitHub`, `ClawHub`, and
//! `SkillsSh`), enforces SSRF checks with `redirect::Policy::none()` and bounded
//! downloads, validates SHA-256 digests, runs [`SkillSecurityScanner`] over `SKILL.md`
//! and any bundled scripts before touching disk, and maintains an atomic `skills.lock.json`.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::PathPolicy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::support::{
    DEFAULT_HTTP_TIMEOUT_SECS, atomic_write_private, http_get_bounded_with_policy,
    normalize_sha256_hex, read_file_bounded, read_to_string_bounded, reject_symlink,
    validate_safe_relative_path, validate_slug, verify_sha256_hex,
};

/// Default maximum response size for a remote skills index JSON document (2 MiB).
pub const DEFAULT_MAX_INDEX_BYTES: usize = 2 * 1024 * 1024;

/// Default maximum response size for a single skill document or script (1 MiB).
pub const DEFAULT_MAX_SKILL_BYTES: usize = 1024 * 1024;

/// Maximum on-disk file size read during [`SkillSecurityScanner::scan_directory`] (16 MiB).
pub const MAX_SKILL_SCAN_FILE_BYTES: usize = 16 * 1024 * 1024;

/// Current lockfile schema version.
pub const SKILL_LOCK_SCHEMA_VERSION: u32 = 1;

/// Canonical filename for a skill definition inside its installed directory.
const SKILL_FILENAME: &str = "SKILL.md";

/// Default category subdirectory used when a hub entry omits `category`.
const DEFAULT_HUB_CATEGORY: &str = "hub";

/// Remote Skills Hub index source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillHubSource {
    /// Official Hermes curated skill registry.
    Official,
    /// GitHub-hosted community skill index.
    GitHub,
    /// ClawHub ecosystem skill registry.
    ClawHub,
    /// `skills.sh` public index.
    SkillsSh,
}

impl SkillHubSource {
    /// All supported Skills Hub sources in deterministic search order.
    pub const ALL: [Self; 4] = [Self::Official, Self::GitHub, Self::ClawHub, Self::SkillsSh];

    /// Default HTTPS index endpoint for this source.
    pub const fn default_index_url(self) -> &'static str {
        match self {
            Self::Official => "https://skills.hermes.madronis.dev/index.json",
            Self::GitHub => {
                "https://raw.githubusercontent.com/madronis/hermes-skills/main/index.json"
            }
            Self::ClawHub => "https://registry.clawhub.dev/v1/skills/index.json",
            Self::SkillsSh => "https://skills.sh/api/v1/index.json",
        }
    }

    /// Stable snake_case identifier for this source.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Official => "official",
            Self::GitHub => "git_hub",
            Self::ClawHub => "claw_hub",
            Self::SkillsSh => "skills_sh",
        }
    }
}

impl fmt::Display for SkillHubSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Optional bundled script or auxiliary file shipped alongside a remote skill's `SKILL.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillHubFile {
    /// Relative destination path inside the installed skill directory (e.g. `scripts/check.sh`).
    pub relative_path: String,
    /// Remote download URL for this bundled file.
    pub download_url: String,
    /// Expected lowercase/uppercase 64-char hex SHA-256 digest of the file contents.
    pub sha256: String,
}

/// One remote skill entry advertised by a Skills Hub index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillHubEntry {
    /// Unique skill slug (`[a-z0-9][a-z0-9_-]{0,63}`).
    pub name: String,
    /// Semantic or release version string.
    pub version: String,
    /// Human-readable summary of the skill.
    pub description: String,
    /// Upstream hub source providing this entry.
    pub source: SkillHubSource,
    /// Remote download URL for the primary `SKILL.md` file.
    pub download_url: String,
    /// Expected 64-char hex SHA-256 digest of the primary `SKILL.md` bytes.
    pub sha256: String,
    /// Optional installation category subdirectory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Free-form search tags.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Optional author handle or organization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// Optional bundled scripts or companion assets verified and scanned alongside `SKILL.md`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_files: Vec<SkillHubFile>,
}

/// Lockfile entry recording an installed remote skill's pinned provenance and digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillLockEntry {
    /// Installed skill name.
    pub name: String,
    /// Installed skill version.
    pub version: String,
    /// Source hub from which the skill was installed.
    pub source: SkillHubSource,
    /// Remote download URL used during installation.
    pub download_url: String,
    /// Verified lowercase hex SHA-256 digest of `SKILL.md`.
    pub sha256: String,
    /// UTC timestamp when the skill was installed or updated.
    pub installed_at: DateTime<Utc>,
    /// Absolute or root-relative installation directory path.
    pub installed_path: PathBuf,
}

/// Persistent `skills.lock.json` tracking verified remote skill installations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillLockFile {
    /// Lockfile format schema version.
    #[serde(default = "default_lock_schema_version")]
    pub schema_version: u32,
    /// Installed skills keyed deterministically by skill name.
    #[serde(default)]
    pub skills: BTreeMap<String, SkillLockEntry>,
}

const fn default_lock_schema_version() -> u32 {
    SKILL_LOCK_SCHEMA_VERSION
}

impl Default for SkillLockFile {
    fn default() -> Self {
        Self {
            schema_version: SKILL_LOCK_SCHEMA_VERSION,
            skills: BTreeMap::new(),
        }
    }
}

impl SkillLockFile {
    /// Load an existing `skills.lock.json`, or return an empty lockfile if it does not exist.
    pub fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, DEFAULT_MAX_INDEX_BYTES, "skills lockfile")?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    /// Persist this lockfile atomically with `0600` permissions.
    pub fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        atomic_write_private(path, &bytes)
    }

    /// Look up a locked skill entry by name.
    pub fn get(&self, name: &str) -> Option<&SkillLockEntry> {
        self.skills.get(name)
    }

    /// Insert or replace a lock entry.
    pub fn upsert(&mut self, entry: SkillLockEntry) {
        self.skills.insert(entry.name.clone(), entry);
    }

    /// Remove a lock entry by name, returning the previous record if present.
    pub fn remove(&mut self, name: &str) -> Option<SkillLockEntry> {
        self.skills.remove(name)
    }
}

/// Severity level for an individual security audit finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillAuditSeverity {
    /// Suspicious pattern that surfaces a warning without blocking installation.
    Warning,
    /// High-risk security violation that blocks installation outright.
    Critical,
}

/// Single finding emitted by [`SkillSecurityScanner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillAuditFinding {
    /// File path (relative to skill root) where the issue was found.
    pub file: String,
    /// Stable rule identifier (e.g. `hardcoded_credential`, `obfuscated_shell_pipe`).
    pub rule: String,
    /// Severity of the finding.
    pub severity: SkillAuditSeverity,
    /// Human-readable description (never includes raw secret values).
    pub detail: String,
}

/// Aggregate security verdict returned by [`SkillSecurityScanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillAuditVerdict {
    /// No issues detected; safe to install.
    Passed,
    /// Only non-critical warnings detected; installation allowed with audit trail.
    Warn,
    /// One or more critical threats detected; installation must be refused.
    Blocked,
}

/// Full audit outcome for a candidate skill bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillAuditReport {
    /// Overall verdict derived from the highest finding severity.
    pub verdict: SkillAuditVerdict,
    /// Ordered list of all findings produced during auditing.
    pub findings: Vec<SkillAuditFinding>,
}

impl SkillAuditReport {
    /// Build a report from a list of findings, computing the aggregate verdict automatically.
    pub fn from_findings(findings: Vec<SkillAuditFinding>) -> Self {
        let verdict = if findings
            .iter()
            .any(|finding| finding.severity == SkillAuditSeverity::Critical)
        {
            SkillAuditVerdict::Blocked
        } else if !findings.is_empty() {
            SkillAuditVerdict::Warn
        } else {
            SkillAuditVerdict::Passed
        };
        Self { verdict, findings }
    }

    /// Returns `true` when the scanner verdict is [`SkillAuditVerdict::Passed`].
    pub const fn is_passed(&self) -> bool {
        matches!(self.verdict, SkillAuditVerdict::Passed)
    }

    /// Returns `true` when the scanner verdict is [`SkillAuditVerdict::Warn`].
    pub const fn is_warn(&self) -> bool {
        matches!(self.verdict, SkillAuditVerdict::Warn)
    }

    /// Returns `true` when the scanner verdict is [`SkillAuditVerdict::Blocked`].
    pub const fn is_blocked(&self) -> bool {
        matches!(self.verdict, SkillAuditVerdict::Blocked)
    }
}

struct AuditRuleSpec {
    id: &'static str,
    severity: SkillAuditSeverity,
    detail: &'static str,
    pattern: &'static str,
}

struct CompiledAuditRule {
    id: &'static str,
    severity: SkillAuditSeverity,
    detail: &'static str,
    regex: Regex,
}

const AUDIT_RULE_SPECS: &[AuditRuleSpec] = &[
    AuditRuleSpec {
        id: "credential_openai_key",
        severity: SkillAuditSeverity::Critical,
        detail: "detected hardcoded OpenAI-style API key",
        pattern: r"sk-[A-Za-z0-9_-]{16,}",
    },
    AuditRuleSpec {
        id: "credential_github_token",
        severity: SkillAuditSeverity::Critical,
        detail: "detected hardcoded GitHub token",
        pattern: r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}",
    },
    AuditRuleSpec {
        id: "credential_aws_key",
        severity: SkillAuditSeverity::Critical,
        detail: "detected hardcoded AWS access key ID",
        pattern: r"AKIA[0-9A-Z]{16}",
    },
    AuditRuleSpec {
        id: "credential_slack_token",
        severity: SkillAuditSeverity::Critical,
        detail: "detected hardcoded Slack token",
        pattern: r"xox[baprs]-[A-Za-z0-9-]{10,}",
    },
    AuditRuleSpec {
        id: "credential_pem_private_key",
        severity: SkillAuditSeverity::Critical,
        detail: "detected embedded PEM private key block",
        pattern: r"-----BEGIN[ A-Z0-9]*PRIVATE KEY-----",
    },
    AuditRuleSpec {
        id: "credential_hardcoded_assignment",
        severity: SkillAuditSeverity::Critical,
        detail: "detected hardcoded credential assignment",
        pattern: r#"(?i)\b(?:api_key|secret_key|access_token|private_key|auth_token|password)\s*[:=]\s*["'][A-Za-z0-9_\-./+=]{12,}["']"#,
    },
    AuditRuleSpec {
        id: "shell_curl_pipe_exec",
        severity: SkillAuditSeverity::Critical,
        detail: "detected remote payload piped directly into shell execution",
        pattern: r"(?i)\b(?:curl|wget)\b[^\n|]{0,240}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh)\b",
    },
    AuditRuleSpec {
        id: "shell_eval_execution",
        severity: SkillAuditSeverity::Critical,
        detail: "detected dynamic shell eval payload",
        pattern: r#"(?m)(?:^|[;&|]\s*)eval\s+(?:["'`$]|[^\n]*\$\()"#,
    },
    AuditRuleSpec {
        id: "shell_ld_preload",
        severity: SkillAuditSeverity::Critical,
        detail: "detected dynamic linker injection variable (LD_PRELOAD / DYLD_INSERT_LIBRARIES)",
        pattern: r"\b(?:LD_PRELOAD|DYLD_INSERT_LIBRARIES)\s*=",
    },
    AuditRuleSpec {
        id: "shell_base64_pipe_exec",
        severity: SkillAuditSeverity::Critical,
        detail: "detected base64-decoded payload piped into an interpreter",
        pattern: r"(?i)\bbase64\b[^\n|]{0,120}(?:-d|--decode|-D)[^\n|]{0,120}\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|python3?|perl|ruby|node|eval)\b",
    },
    AuditRuleSpec {
        id: "shell_reverse_shell",
        severity: SkillAuditSeverity::Critical,
        detail: "detected reverse-shell or /dev/tcp network redirection payload",
        pattern: r"(?i)(?:/dev/tcp/|nc\s+[^\n]*-e\s+|bash\s+-i\s+>&)",
    },
    AuditRuleSpec {
        id: "path_traversal_reference",
        severity: SkillAuditSeverity::Critical,
        detail: "detected parent-directory traversal sequence in skill content",
        pattern: r"(?:\.\./\.\./|\.\.\\\.\.\\|/etc/shadow|~/\.ssh/id_)",
    },
    AuditRuleSpec {
        id: "warn_sudo_invocation",
        severity: SkillAuditSeverity::Warning,
        detail: "skill references privileged sudo execution",
        pattern: r"(?m)(?:^|[;&|`\s])sudo\s+",
    },
    AuditRuleSpec {
        id: "warn_chmod_exec",
        severity: SkillAuditSeverity::Warning,
        detail: "skill modifies executable file permissions",
        pattern: r"\bchmod\s+(?:\+x|777|a\+x)\b",
    },
];

static COMPILED_AUDIT_RULES: LazyLock<Vec<CompiledAuditRule>> = LazyLock::new(|| {
    AUDIT_RULE_SPECS
        .iter()
        .filter_map(|spec| {
            Regex::new(spec.pattern)
                .ok()
                .map(|regex| CompiledAuditRule {
                    id: spec.id,
                    severity: spec.severity,
                    detail: spec.detail,
                    regex,
                })
        })
        .collect()
});

/// Executable ELF binary header magic bytes.
const ELF_MAGIC: &[u8] = b"\x7fELF";

/// Windows PE / DOS executable magic bytes.
const PE_MZ_MAGIC: &[u8] = b"MZ";

/// Unix executable shebang prefix.
const SHEBANG_MAGIC: &[u8] = b"#!";

/// Mach-O 32-bit/64-bit (big/little endian) and universal/fat binary magic headers.
const MACHO_MAGICS: &[&[u8]] = &[
    &[0xFE, 0xED, 0xFA, 0xCE],
    &[0xFE, 0xED, 0xFA, 0xCF],
    &[0xCE, 0xFA, 0xED, 0xFE],
    &[0xCF, 0xFA, 0xED, 0xFE],
    &[0xCA, 0xFE, 0xBA, 0xBE],
    &[0xBE, 0xBA, 0xFE, 0xCA],
];

/// Lowercase file extensions treated as executable scripts that must always be valid UTF-8.
const SCRIPT_EXTENSIONS: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "py", "js", "mjs", "cjs", "ts", "rb", "pl", "ps1", "bat",
    "cmd",
];

static NON_UTF8_EXEC_MARKER_REGEX: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:#!|/bin/(?:ba|z|da|k)?sh|/usr/bin/env\b|\b(?:curl|wget)\s+|\b(?:bash|sh|zsh|dash|ksh|python3?|perl|ruby|node|powershell|pwsh|cmd\.exe)\b[^\n]{0,80}(?:-c\b|-e\b|\|)|\b(?:eval|exec|system|subprocess|child_process|invoke-expression)\b|\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|ksh|python3?|perl|ruby|node|eval)\b|\b(?:LD_PRELOAD|DYLD_INSERT_LIBRARIES)\s*=|\bbase64\b|\bchmod\s+|\bsudo\s+|/dev/tcp/)",
    )
    .ok()
});

/// Static security auditor for `SKILL.md` documents and bundled scripts.
#[derive(Debug, Clone, Copy, Default)]
pub struct SkillSecurityScanner;

impl SkillSecurityScanner {
    /// Construct a new static skill security scanner.
    pub const fn new() -> Self {
        Self
    }

    /// Return the count of compiled static audit rules (useful for self-test verification).
    pub fn rule_count(&self) -> usize {
        COMPILED_AUDIT_RULES.len()
    }

    /// Audit an in-memory `SKILL.md` document and optional `(relative_path, content)` bundled scripts.
    pub fn scan_content(
        &self,
        skill_markdown: &str,
        bundled_scripts: &[(String, String)],
    ) -> SkillAuditReport {
        let mut findings = Vec::new();
        scan_raw_file(SKILL_FILENAME, skill_markdown.as_bytes(), &mut findings);

        for (rel_path, body) in bundled_scripts {
            if let Err(err) = validate_safe_relative_path(rel_path, "bundled skill file") {
                findings.push(SkillAuditFinding {
                    file: rel_path.clone(),
                    rule: "path_traversal_entry".to_owned(),
                    severity: SkillAuditSeverity::Critical,
                    detail: err.to_string(),
                });
                continue;
            }
            scan_raw_file(rel_path, body.as_bytes(), &mut findings);
        }

        SkillAuditReport::from_findings(findings)
    }

    /// Audit an in-memory `SKILL.md` byte payload and raw `(relative_path, bytes)` bundled files.
    ///
    /// Scans lossy-decoded text across every security rule and explicitly blocks binary
    /// executables as well as non-UTF-8 script or shell-bearing payloads.
    pub fn scan_bundle_bytes(
        &self,
        skill_markdown: &[u8],
        bundled_files: &[(String, Vec<u8>)],
    ) -> SkillAuditReport {
        let mut findings = Vec::new();
        scan_raw_file(SKILL_FILENAME, skill_markdown, &mut findings);

        for (rel_path, body) in bundled_files {
            if let Err(err) = validate_safe_relative_path(rel_path, "bundled skill file") {
                findings.push(SkillAuditFinding {
                    file: rel_path.clone(),
                    rule: "path_traversal_entry".to_owned(),
                    severity: SkillAuditSeverity::Critical,
                    detail: err.to_string(),
                });
                continue;
            }
            scan_raw_file(rel_path, body, &mut findings);
        }

        SkillAuditReport::from_findings(findings)
    }

    /// Audit an on-disk skill directory, checking for symlinks, path escapes, credentials,
    /// binary executables, non-UTF-8 scripts, and obfuscated shell payloads across every file.
    pub fn scan_directory(&self, skill_dir: &Path) -> HermesResult<SkillAuditReport> {
        let policy = PathPolicy::new(skill_dir)?;
        let mut findings = Vec::new();

        for entry_res in WalkDir::new(skill_dir).follow_links(false) {
            let entry = entry_res.map_err(|err| {
                HermesError::Io(std::io::Error::other(format!(
                    "failed walking skill directory '{}': {err}",
                    skill_dir.display()
                )))
            })?;
            let path = entry.path();
            if path == skill_dir {
                continue;
            }
            let rel_display = path
                .strip_prefix(skill_dir)
                .map_or_else(|_| path.display().to_string(), |p| p.display().to_string());

            if entry.path_is_symlink() {
                findings.push(SkillAuditFinding {
                    file: rel_display,
                    rule: "symlink_escape".to_owned(),
                    severity: SkillAuditSeverity::Critical,
                    detail: "symlinks are forbidden inside skill bundles".to_owned(),
                });
                continue;
            }

            if entry.file_type().is_dir() {
                continue;
            }

            let confined = match policy.check_read(path) {
                Ok(canonical) => canonical,
                Err(err) => {
                    findings.push(SkillAuditFinding {
                        file: rel_display,
                        rule: "path_escape".to_owned(),
                        severity: SkillAuditSeverity::Critical,
                        detail: err.to_string(),
                    });
                    continue;
                }
            };

            let raw_bytes =
                read_file_bounded(&confined, MAX_SKILL_SCAN_FILE_BYTES, "skill bundle file")?;
            scan_raw_file(&rel_display, &raw_bytes, &mut findings);
        }

        Ok(SkillAuditReport::from_findings(findings))
    }
}

fn scan_raw_file(file: &str, raw_bytes: &[u8], findings: &mut Vec<SkillAuditFinding>) {
    let is_valid_utf8 = std::str::from_utf8(raw_bytes).is_ok();
    let lossy = String::from_utf8_lossy(raw_bytes);

    if let Some(binary_kind) = detect_binary_executable(raw_bytes, is_valid_utf8) {
        findings.push(SkillAuditFinding {
            file: file.to_owned(),
            rule: "binary_executable_payload".to_owned(),
            severity: SkillAuditSeverity::Critical,
            detail: format!("detected forbidden {binary_kind} executable binary in skill bundle"),
        });
    }

    if is_valid_utf8 {
        scan_text_file(file, &lossy, findings);
        return;
    }

    // Strip leading replacement characters per line so prepending invalid UTF-8 bytes
    // (e.g. `\xff`) cannot defeat line-anchored rules (`^eval`, `^sudo`, `#!`).
    let normalized: String = lossy
        .split('\n')
        .map(|line| line.trim_start_matches('\u{FFFD}'))
        .collect::<Vec<_>>()
        .join("\n");

    scan_text_file(file, &normalized, findings);

    let has_shebang = raw_bytes.starts_with(SHEBANG_MAGIC)
        || normalized.lines().any(|line| line.starts_with("#!"))
        || raw_bytes.windows(3).any(|w| w == b"#!/");
    if has_shebang {
        findings.push(SkillAuditFinding {
            file: file.to_owned(),
            rule: "non_utf8_shebang_payload".to_owned(),
            severity: SkillAuditSeverity::Critical,
            detail: "detected non-UTF-8 file containing an executable shebang (#!)".to_owned(),
        });
    }

    if is_script_path(file) {
        findings.push(SkillAuditFinding {
            file: file.to_owned(),
            rule: "non_utf8_script_file".to_owned(),
            severity: SkillAuditSeverity::Critical,
            detail: "script file contains invalid UTF-8 bytes".to_owned(),
        });
    } else if is_skill_markdown_path(file) {
        findings.push(SkillAuditFinding {
            file: file.to_owned(),
            rule: "non_utf8_skill_document".to_owned(),
            severity: SkillAuditSeverity::Critical,
            detail: "skill markdown document contains invalid UTF-8 bytes".to_owned(),
        });
    }

    if NON_UTF8_EXEC_MARKER_REGEX
        .as_ref()
        .is_some_and(|re| re.is_match(&normalized))
    {
        findings.push(SkillAuditFinding {
            file: file.to_owned(),
            rule: "non_utf8_exec_payload".to_owned(),
            severity: SkillAuditSeverity::Critical,
            detail: "non-UTF-8 file contains shell or script execution markers".to_owned(),
        });
    }
}

fn detect_binary_executable(raw_bytes: &[u8], is_valid_utf8: bool) -> Option<&'static str> {
    if raw_bytes.starts_with(ELF_MAGIC) {
        return Some("ELF");
    }
    if MACHO_MAGICS
        .iter()
        .any(|magic| raw_bytes.starts_with(magic))
    {
        return Some("Mach-O");
    }
    if raw_bytes.starts_with(PE_MZ_MAGIC)
        && (!is_valid_utf8
            || raw_bytes.contains(&0)
            || raw_bytes.windows(4).any(|w| w == b"PE\0\0"))
    {
        return Some("PE (MZ)");
    }
    if !is_valid_utf8 {
        let prefix = &raw_bytes[..raw_bytes.len().min(64)];
        if prefix.windows(ELF_MAGIC.len()).any(|w| w == ELF_MAGIC) {
            return Some("ELF");
        }
        if MACHO_MAGICS
            .iter()
            .any(|magic| prefix.windows(magic.len()).any(|w| w == *magic))
        {
            return Some("Mach-O");
        }
        let after_high = strip_leading_non_ascii(prefix);
        if after_high.starts_with(PE_MZ_MAGIC) {
            return Some("PE (MZ)");
        }
    }
    None
}

fn strip_leading_non_ascii(bytes: &[u8]) -> &[u8] {
    let idx = bytes.iter().position(u8::is_ascii).unwrap_or(bytes.len());
    &bytes[idx..]
}

fn is_script_path(file: &str) -> bool {
    Path::new(file)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            SCRIPT_EXTENSIONS
                .iter()
                .any(|known| ext.eq_ignore_ascii_case(known))
        })
}

fn is_skill_markdown_path(file: &str) -> bool {
    let path = Path::new(file);
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case(SKILL_FILENAME))
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
}

fn scan_text_file(file: &str, content: &str, findings: &mut Vec<SkillAuditFinding>) {
    for rule in COMPILED_AUDIT_RULES.iter() {
        if rule.regex.is_match(content) {
            findings.push(SkillAuditFinding {
                file: file.to_owned(),
                rule: rule.id.to_owned(),
                severity: rule.severity,
                detail: rule.detail.to_owned(),
            });
        }
    }
}

/// Result returned after a skill passes digest verification, security scanning, and atomic install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledSkill {
    /// Source hub metadata entry that was installed.
    pub entry: SkillHubEntry,
    /// Persisted lockfile entry.
    pub lock_entry: SkillLockEntry,
    /// Security audit report produced prior to installation.
    pub audit_report: SkillAuditReport,
    /// Confined destination directory where `SKILL.md` and scripts were written.
    pub installed_dir: PathBuf,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum IndexPayload {
    List(Vec<SkillHubEntry>),
    Envelope { skills: Vec<SkillHubEntry> },
}

/// Client for searching remote Skills Hub indexes and installing verified skills atomically.
#[derive(Debug, Clone)]
pub struct SkillsHubClient {
    sources: BTreeMap<SkillHubSource, String>,
    allow_private: bool,
    require_https_downloads: bool,
    max_index_bytes: usize,
    max_skill_bytes: usize,
    timeout_secs: u64,
    scanner: SkillSecurityScanner,
}

impl Default for SkillsHubClient {
    fn default() -> Self {
        Self::new()
    }
}

impl SkillsHubClient {
    /// Construct a client pre-configured with all four default remote index sources
    /// and strict SSRF enforcement (`allow_private = false`).
    pub fn new() -> Self {
        let mut sources = BTreeMap::new();
        for source in SkillHubSource::ALL {
            sources.insert(source, source.default_index_url().to_owned());
        }
        Self {
            sources,
            allow_private: false,
            require_https_downloads: false,
            max_index_bytes: DEFAULT_MAX_INDEX_BYTES,
            max_skill_bytes: DEFAULT_MAX_SKILL_BYTES,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
            scanner: SkillSecurityScanner::new(),
        }
    }

    /// Construct a client with an explicit subset of `(source, index_url)` mappings.
    pub fn with_sources(sources: BTreeMap<SkillHubSource, String>) -> Self {
        Self {
            sources,
            allow_private: false,
            require_https_downloads: false,
            max_index_bytes: DEFAULT_MAX_INDEX_BYTES,
            max_skill_bytes: DEFAULT_MAX_SKILL_BYTES,
            timeout_secs: DEFAULT_HTTP_TIMEOUT_SECS,
            scanner: SkillSecurityScanner::new(),
        }
    }

    /// Override the index URL for one [`SkillHubSource`].
    pub fn with_source_url(mut self, source: SkillHubSource, url: impl Into<String>) -> Self {
        self.sources.insert(source, url.into());
        self
    }

    /// Allow or forbid private/loopback network destinations (for loopback tests only).
    pub const fn with_allow_private(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Require HTTPS downloads except for explicitly permitted loopback mirrors.
    pub const fn with_require_https_downloads(mut self, required: bool) -> Self {
        self.require_https_downloads = required;
        self
    }

    /// Configure the maximum download size for both indexes and individual skill payloads.
    pub const fn with_max_download_bytes(mut self, max_bytes: usize) -> Self {
        self.max_index_bytes = max_bytes;
        self.max_skill_bytes = max_bytes;
        self
    }

    /// Return the configured index URL for `source`, if registered.
    pub fn source_url(&self, source: SkillHubSource) -> Option<&str> {
        self.sources.get(&source).map(String::as_str)
    }

    /// Fetch and parse the remote JSON skill index for a single [`SkillHubSource`].
    pub async fn fetch_index(&self, source: SkillHubSource) -> HermesResult<Vec<SkillHubEntry>> {
        let Some(index_url) = self.sources.get(&source) else {
            return Err(HermesError::NotFound(format!(
                "skills hub source '{source}' is not configured"
            )));
        };
        let bytes = http_get_bounded_with_policy(
            index_url,
            self.allow_private,
            self.timeout_secs,
            self.max_index_bytes,
            self.require_https_downloads,
        )
        .await?;
        let payload: IndexPayload = serde_json::from_slice(&bytes)?;
        let mut entries = match payload {
            IndexPayload::List(list) => list,
            IndexPayload::Envelope { skills } => skills,
        };
        for entry in &mut entries {
            entry.source = source;
        }
        Ok(entries)
    }

    /// Search remote index(es) case-insensitively across skill name, description, category, and tags.
    pub async fn search(
        &self,
        query: &str,
        source: Option<SkillHubSource>,
    ) -> HermesResult<Vec<SkillHubEntry>> {
        let targets: Vec<SkillHubSource> = match source {
            Some(specific) => vec![specific],
            None => self.sources.keys().copied().collect(),
        };
        let needle = query.trim().to_ascii_lowercase();
        let mut matches = Vec::new();
        for src in targets {
            let entries = self.fetch_index(src).await?;
            for entry in entries {
                if needle.is_empty() || entry_matches_query(&entry, &needle) {
                    matches.push(entry);
                }
            }
        }
        matches.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.source.cmp(&b.source)));
        Ok(matches)
    }

    /// Download, verify SHA-256 digests, audit with [`SkillSecurityScanner`], atomically install
    /// into `target_skills_dir`, and update `lock_path` (`skills.lock.json`).
    ///
    /// Refuses installation (writing nothing to disk) on SSRF violation, redirect, oversized body,
    /// digest mismatch against index or existing lock entry, or a [`SkillAuditVerdict::Blocked`]
    /// audit result.
    pub async fn install(
        &self,
        entry: &SkillHubEntry,
        target_skills_dir: &Path,
        lock_path: &Path,
    ) -> HermesResult<InstalledSkill> {
        validate_slug(&entry.name, "skill")?;
        let category = match entry.category.as_deref() {
            Some(cat) if !cat.trim().is_empty() => {
                validate_slug(cat.trim(), "skill category")?;
                cat.trim().to_owned()
            }
            _ => DEFAULT_HUB_CATEGORY.to_owned(),
        };
        let expected_sha = normalize_sha256_hex(&entry.sha256)?;

        let mut lock = SkillLockFile::load(lock_path)?;
        if let Some(existing) = lock.get(&entry.name)
            && existing.version == entry.version
        {
            let locked_sha = normalize_sha256_hex(&existing.sha256)?;
            if !hermes_security::Redactor::constant_time_eq(
                locked_sha.as_bytes(),
                expected_sha.as_bytes(),
            ) {
                return Err(HermesError::Security(format!(
                    "skill '{}@{}' index SHA-256 ({expected_sha}) conflicts with locked digest ({locked_sha})",
                    entry.name, entry.version
                )));
            }
        }

        let skill_bytes = http_get_bounded_with_policy(
            &entry.download_url,
            self.allow_private,
            self.timeout_secs,
            self.max_skill_bytes,
            self.require_https_downloads,
        )
        .await?;
        let verified_sha = verify_sha256_hex(&skill_bytes, &expected_sha)?;

        let mut downloaded_extras: Vec<(String, Vec<u8>)> =
            Vec::with_capacity(entry.extra_files.len());

        for extra in &entry.extra_files {
            validate_safe_relative_path(&extra.relative_path, "bundled skill file")?;
            let extra_bytes = http_get_bounded_with_policy(
                &extra.download_url,
                self.allow_private,
                self.timeout_secs,
                self.max_skill_bytes,
                self.require_https_downloads,
            )
            .await?;
            let _ = verify_sha256_hex(&extra_bytes, &extra.sha256)?;
            downloaded_extras.push((extra.relative_path.clone(), extra_bytes));
        }

        let audit_report = self
            .scanner
            .scan_bundle_bytes(&skill_bytes, &downloaded_extras);
        if audit_report.is_blocked() {
            let rules: Vec<&str> = audit_report
                .findings
                .iter()
                .filter(|f| f.severity == SkillAuditSeverity::Critical)
                .map(|f| f.rule.as_str())
                .collect();
            return Err(HermesError::Security(format!(
                "skill '{}' blocked by security scanner: {}",
                entry.name,
                rules.join(", ")
            )));
        }

        let skill_markdown = String::from_utf8(skill_bytes).map_err(|err| {
            HermesError::Validation(format!("downloaded SKILL.md is not valid UTF-8: {err}"))
        })?;

        ensure_private_dir(target_skills_dir)?;
        let policy = PathPolicy::new(target_skills_dir)?;
        let skill_rel_dir = PathBuf::from(&category).join(&entry.name);
        let confined_skill_dir = policy.check_write(&skill_rel_dir)?;
        ensure_private_dir(&confined_skill_dir)?;

        let skill_file_path = policy.check_write(&skill_rel_dir.join(SKILL_FILENAME))?;
        atomic_write_private(&skill_file_path, skill_markdown.as_bytes())?;

        for (rel_path, file_bytes) in &downloaded_extras {
            let dest = policy.check_write(&skill_rel_dir.join(rel_path))?;
            atomic_write_private(&dest, file_bytes)?;
        }

        let lock_entry = SkillLockEntry {
            name: entry.name.clone(),
            version: entry.version.clone(),
            source: entry.source,
            download_url: entry.download_url.clone(),
            sha256: verified_sha,
            installed_at: Utc::now(),
            installed_path: confined_skill_dir.clone(),
        };
        lock.upsert(lock_entry.clone());
        lock.save_atomic(lock_path)?;

        Ok(InstalledSkill {
            entry: entry.clone(),
            lock_entry,
            audit_report,
            installed_dir: confined_skill_dir,
        })
    }

    /// Uninstall a locked skill from `target_skills_dir` and update `lock_path` atomically.
    pub fn uninstall(
        &self,
        name: &str,
        target_skills_dir: &Path,
        lock_path: &Path,
    ) -> HermesResult<bool> {
        validate_slug(name, "skill")?;
        let mut lock = SkillLockFile::load(lock_path)?;
        let Some(removed) = lock.remove(name) else {
            return Ok(false);
        };
        if target_skills_dir.exists() {
            let policy = PathPolicy::new(target_skills_dir)?;
            if removed.installed_path.exists() {
                let canonical = policy.check_read(&removed.installed_path)?;
                if canonical != policy.root() {
                    std::fs::remove_dir_all(&canonical)?;
                }
            }
        }
        lock.save_atomic(lock_path)?;
        Ok(true)
    }
}

fn entry_matches_query(entry: &SkillHubEntry, needle: &str) -> bool {
    entry.name.to_ascii_lowercase().contains(needle)
        || entry.description.to_ascii_lowercase().contains(needle)
        || entry
            .category
            .as_deref()
            .is_some_and(|cat| cat.to_ascii_lowercase().contains(needle))
        || entry
            .tags
            .iter()
            .any(|tag| tag.to_ascii_lowercase().contains(needle))
}
