//! Command and tool approval gating.
//!
//! [`ApprovalEngine`] evaluates shell commands and tool invocations against, in
//! order of precedence:
//!
//! 1. user-configured `deny_patterns` — these always win, producing a `Critical`
//!    [`ApprovalDecision::Deny`] even in [`ApprovalMode::Yolo`];
//! 2. a built-in threat table (filesystem-destroying commands, reverse shells,
//!    remote-code-execution pipes, credential reads, privilege escalation, and
//!    destructive infrastructure operations);
//! 3. session-approved and user-configured `allow_patterns`;
//! 4. the active [`ApprovalMode`] applied to a coarse risk classification of the
//!    command (read-only, build, write, or network-facing).
//!
//! The classifier additionally hardens two bypass vectors: environment-assignment
//! hijacking (`LD_PRELOAD`, `PATH`, `DYLD_*`, git/shell hook variables — whether
//! passed via the terminal tool's `env` argument or as inline `KEY=VALUE` prefixes)
//! and command/process substitutions (`$(...)`, backticks, `<(...)`, `>(...)`),
//! both of which escalate the risk tier instead of being ignored.
//!
//! Anything unrecognized is classified as medium risk so the engine fails closed:
//! unknown input asks for approval rather than silently proceeding.

pub use hermes_core::ApprovalMode;

use hermes_core::{ApprovalConfig, HermesResult};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::SecurityViolation;

/// Coarse risk tier attached to every approval decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RiskLevel {
    /// Read-only, non-destructive operations.
    Low,
    /// Ordinary writes and unrecognized commands; gated behind approval.
    Medium,
    /// Privilege escalation, force-pushes, and destructive infrastructure operations.
    High,
    /// Irreversible destruction or credential compromise.
    Critical,
}

/// Outcome of evaluating a command or tool call against the approval policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalDecision {
    /// Execute without prompting.
    Allow,
    /// Prompt the human operator before executing.
    RequireApproval {
        /// Human-readable explanation surfaced with the approval prompt.
        reason: String,
        /// Risk tier of the gated operation.
        risk: RiskLevel,
    },
    /// Refuse to execute.
    Deny {
        /// Human-readable explanation surfaced with the refusal.
        reason: String,
        /// Risk tier of the refused operation.
        risk: RiskLevel,
    },
}

/// Built-in threat detection table as `(regex source, risk, description)` rows.
const THREAT_RULE_SPECS: &[(&str, RiskLevel, &str)] = &[
    // --- Critical: irreversible destruction and credential compromise ---
    (
        r"\brm\s+(?:-\w+\s+)+(?:/(?:\s|$|\*)|~|\$HOME)",
        RiskLevel::Critical,
        "recursive delete targeting the filesystem root or home directory",
    ),
    (
        r"\bmkfs(?:\.[a-z0-9]+)?\b",
        RiskLevel::Critical,
        "filesystem creation (mkfs) would erase the target device",
    ),
    (
        r"\bdd\b[^;|&]*\bof=/dev/",
        RiskLevel::Critical,
        "raw write to a device node (dd of=/dev/*)",
    ),
    (
        r":\(\)\s*\{[^}]*\}\s*;\s*:",
        RiskLevel::Critical,
        "bash fork bomb",
    ),
    (
        r"\bfork\s+while\s+fork\b",
        RiskLevel::Critical,
        "perl fork bomb",
    ),
    (
        r"\b(?:curl|wget)\b[^|;&]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b",
        RiskLevel::Critical,
        "remote script piped straight into a shell",
    ),
    (
        r"/dev/(?:tcp|udp)/",
        RiskLevel::Critical,
        "reverse shell via /dev/tcp or /dev/udp",
    ),
    (
        r"\bnc(?:at)?\b[^|;&]*\s-e\s",
        RiskLevel::Critical,
        "reverse shell via netcat command execution (-e)",
    ),
    (
        r"\bchmod\s+(?:-\w+\s+)*777\s+/(?:\s|$)",
        RiskLevel::Critical,
        "world-writable filesystem root (chmod 777 /)",
    ),
    (
        r"\bchown\b[^|;&]*\s+/(?:\s|$)",
        RiskLevel::Critical,
        "ownership change on the filesystem root (chown ... /)",
    ),
    (
        r"/etc/shadow\b",
        RiskLevel::Critical,
        "reading password hashes (/etc/shadow)",
    ),
    (
        r"(?:~|\$HOME)?/\.ssh/id_",
        RiskLevel::Critical,
        "reading private SSH key material",
    ),
    (
        r"\b(?:env|printenv)\b[^|;&]*\|\s*(?:curl|wget|nc|ncat|ssh|scp)\b",
        RiskLevel::Critical,
        "environment variable exfiltration to the network",
    ),
    // --- High: privilege escalation and destructive version-control/infra operations ---
    (
        r"\b(?:sudo|doas|su)\b",
        RiskLevel::High,
        "privilege escalation (sudo/su/doas)",
    ),
    (
        r"\bgit\s+push\b[^|;&]*(?:--force(?:[=\s]|$)|\s-f\b)",
        RiskLevel::High,
        "force push rewrites remote history",
    ),
    (
        r"\bkubectl\s+(?:--\w+\s+)*delete\b",
        RiskLevel::High,
        "cluster resource deletion (kubectl delete)",
    ),
    (
        r"\bterraform\s+(?:-\w+\s+)*destroy\b",
        RiskLevel::High,
        "infrastructure teardown (terraform destroy)",
    ),
];

/// Single-word commands treated as low risk in command position.
///
/// Only truly read-only inspection commands belong here: anything that can execute
/// arbitrary project code (build tools, test runners, script interpreters) must stay
/// out, because `Makefile` targets, `conftest.py`, `build.rs`, npm lifecycle scripts,
/// and `rg --pre` hooks all run attacker-controllable code.
const LOW_RISK_BINARIES: &[&str] = &[
    "ls", "cat", "pwd", "echo", "printf", "date", "whoami", "id", "uname", "hostname", "which",
    "stat", "file", "wc", "head", "tail", "tree", "du", "df", "ps", "lsblk", "true", "false",
    "test", "cd", "sort", "uniq", "cut", "tr", "diff", "cmp", "basename", "dirname", "realpath",
    "readlink", "seq", "sleep", "rg", "grep", "jq",
];

/// Two-word commands (binary plus subcommand) treated as low risk.
const LOW_RISK_PREFIXES: &[&str] = &[
    "git status",
    "git diff",
    "git log",
    "git show",
    "git branch",
    "git remote",
    "git tag",
    "git rev-parse",
    "git ls-files",
    "git blame",
    "git describe",
    "git shortlog",
    "go vet",
    "go fmt",
];

/// Single-word commands that reach the network or disrupt the host.
const HIGH_RISK_BINARIES: &[&str] = &[
    "curl",
    "wget",
    "ssh",
    "scp",
    "sftp",
    "rsync",
    "nc",
    "ncat",
    "socat",
    "telnet",
    "ftp",
    "ping",
    "dig",
    "nslookup",
    "host",
    "traceroute",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
];

/// Two-word commands that reach the network or publish artifacts.
const HIGH_RISK_PREFIXES: &[&str] = &[
    "git clone",
    "git fetch",
    "git pull",
    "docker push",
    "npm publish",
];

/// `find` flags that turn a read-only search into a mutation.
const MUTATING_FIND_FLAGS: &[&str] = &["-delete", "-exec", "-execdir", "-ok", "-fprint"];

/// Environment variable keys that can hijack dynamic loaders, shells, language
/// runtimes, or VCS tooling, turning an innocent-looking command into arbitrary
/// code execution.
const DANGEROUS_ENV_KEYS: &[&str] = &[
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "LD_AUDIT",
    "BASH_ENV",
    "ENV",
    "PATH",
    "GIT_EXTERNAL_DIFF",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "PROMPT_COMMAND",
    "IFS",
    "PYTHONPATH",
    "NODE_OPTIONS",
    "PERL5OPT",
    "RUBYOPT",
];

/// Whether `key` names an environment variable that can hijack dynamic loaders,
/// shells, language runtimes, or VCS tooling (including any `DYLD_` prefix on macOS).
fn is_dangerous_env_key(key: &str) -> bool {
    DANGEROUS_ENV_KEYS.contains(&key) || key.starts_with("DYLD_")
}

/// Description of the first dangerous key found in a terminal tool `env` argument.
///
/// Accepts the typical object form (`{"LD_PRELOAD": "/tmp/x"}`) and, defensively,
/// string or string-array forms carrying `KEY=VALUE` entries. Returns `None` when no
/// dangerous key is set.
fn dangerous_env_reason(env: Option<&serde_json::Value>) -> Option<String> {
    let env = env?;
    let mut keys: Vec<String> = Vec::new();
    match env {
        serde_json::Value::Object(map) => keys.extend(map.keys().cloned()),
        serde_json::Value::Array(items) => {
            for item in items {
                if let Some(entry) = item.as_str()
                    && let Some((key, _)) = entry.split_once('=')
                {
                    keys.push(key.to_owned());
                }
            }
        }
        serde_json::Value::String(entry) => {
            if let Some((key, _)) = entry.split_once('=') {
                keys.push(key.to_owned());
            }
        }
        _ => {}
    }
    keys.into_iter()
        .find(|key| is_dangerous_env_key(key))
        .map(|key| {
            format!(
                "terminal env sets dangerous key '{key}' (dynamic loader, shell, or VCS hijack)"
            )
        })
}

/// One compiled row of the built-in threat table.
#[derive(Debug)]
struct ThreatRule {
    pattern: Regex,
    risk: RiskLevel,
    description: &'static str,
}

/// Fail-closed approval engine for shell commands and tool invocations.
#[derive(Debug)]
pub struct ApprovalEngine {
    mode: ApprovalMode,
    allow_patterns: Vec<Regex>,
    deny_patterns: Vec<Regex>,
    threats: Vec<ThreatRule>,
    session_allow: Vec<Regex>,
}

impl ApprovalEngine {
    /// Build an engine from `config`.
    ///
    /// Returns an error when any user-supplied pattern (or, defensively, any built-in
    /// threat pattern) fails to compile, so a typo can never silently disable a rule.
    pub fn new(config: ApprovalConfig) -> HermesResult<Self> {
        let ApprovalConfig {
            mode,
            allow_patterns,
            deny_patterns,
        } = config;
        let mut compiled_allow = Vec::with_capacity(allow_patterns.len());
        for raw in allow_patterns {
            compiled_allow.push(compile_pattern(&raw)?);
        }
        let mut compiled_deny = Vec::with_capacity(deny_patterns.len());
        for raw in deny_patterns {
            compiled_deny.push(compile_pattern(&raw)?);
        }
        let mut threats = Vec::with_capacity(THREAT_RULE_SPECS.len());
        for &(source, risk, description) in THREAT_RULE_SPECS {
            let pattern = Regex::new(source).map_err(|err| {
                SecurityViolation::Pattern(format!(
                    "built-in threat pattern '{source}' failed to compile: {err}"
                ))
            })?;
            threats.push(ThreatRule {
                pattern,
                risk,
                description,
            });
        }
        Ok(Self {
            mode,
            allow_patterns: compiled_allow,
            deny_patterns: compiled_deny,
            threats,
            session_allow: Vec::new(),
        })
    }

    /// The active approval mode.
    pub fn mode(&self) -> ApprovalMode {
        self.mode
    }

    /// Evaluate a shell command line (including compound commands) for approval.
    ///
    /// Precedence: user `deny_patterns` always deny (even in `Yolo` mode), then the
    /// built-in threat table, then session-approved and user allow patterns, and
    /// finally the mode-specific default based on the classified risk tier.
    pub fn evaluate_command(&self, command: &str) -> ApprovalDecision {
        // 1. Explicit user deny patterns always win, even in Yolo mode.
        for pattern in &self.deny_patterns {
            if pattern.is_match(command) {
                tracing::warn!(
                    pattern = pattern.as_str(),
                    "command rejected by explicit deny pattern"
                );
                return ApprovalDecision::Deny {
                    reason: format!("command matches deny pattern '{}'", pattern.as_str()),
                    risk: RiskLevel::Critical,
                };
            }
        }

        // 2. Built-in threat table (highest matching risk wins). In Yolo mode these
        //    fall through: only explicit deny patterns block there.
        let threat = self.match_threat(command);
        if let Some((risk, description)) = &threat
            && self.mode != ApprovalMode::Yolo
        {
            return self.decide_by_risk(*risk, description.clone());
        }

        // 3. Session-approved and user-configured allow patterns.
        if self
            .allow_patterns
            .iter()
            .chain(self.session_allow.iter())
            .any(|pattern| pattern.is_match(command))
        {
            return ApprovalDecision::Allow;
        }

        // 4. Mode-specific defaults from the coarse risk classification.
        if self.mode == ApprovalMode::Yolo {
            return ApprovalDecision::Allow;
        }
        let risk = classify_risk(command);
        self.decide_by_risk(risk, format!("{}-risk command", risk_label(risk)))
    }

    /// Evaluate a tool invocation for approval.
    ///
    /// `terminal` calls delegate to [`ApprovalEngine::evaluate_command`] on their
    /// `command` argument (a missing argument fails closed to approval), but first
    /// their `env` argument is inspected: any key that can hijack a dynamic loader,
    /// shell, language runtime, or VCS tooling (`LD_PRELOAD`, `PATH`, `DYLD_*`, ...)
    /// escalates the whole invocation to `Critical` risk — it is never allowed in
    /// `Safe` or `Smart` mode, regardless of allow patterns. Code execution and
    /// browser evaluation are at least high risk, with snippet deny patterns and
    /// critical threats refusing execution even in Yolo mode. `write_file`,
    /// `patch_file`, and `cronjob` are medium risk; `read_file`, `search_files`, and
    /// `todo` are low risk; every unrecognized tool is medium risk.
    pub fn evaluate_tool(&self, tool_name: &str, args: &serde_json::Value) -> ApprovalDecision {
        match tool_name {
            "terminal" => {
                let decision = match args.get("command").and_then(serde_json::Value::as_str) {
                    Some(command) => self.evaluate_command(command),
                    None => ApprovalDecision::RequireApproval {
                        reason: "terminal invocation is missing its 'command' argument".to_owned(),
                        risk: RiskLevel::Medium,
                    },
                };
                // Dangerous env keys escalate the entire invocation before any
                // allow pattern (session or user-configured) can rescue it.
                if let Some(reason) = dangerous_env_reason(args.get("env"))
                    && !matches!(decision, ApprovalDecision::Deny { .. })
                {
                    return self.decide_by_risk(RiskLevel::Critical, reason);
                }
                decision
            }
            "code_execution" => self.evaluate_code_execution(args),
            "browser"
                if args
                    .get("action")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    == Some("evaluate") =>
            {
                self.decide_by_risk(
                    RiskLevel::High,
                    "browser evaluate executes arbitrary JavaScript".to_owned(),
                )
            }
            "write_file" | "patch_file" | "cronjob" => self.decide_by_risk(
                RiskLevel::Medium,
                format!("tool '{tool_name}' mutates persistent state"),
            ),
            "read_file" | "search_files" | "todo" => {
                self.decide_by_risk(RiskLevel::Low, format!("tool '{tool_name}' is read-only"))
            }
            unknown => {
                self.decide_by_risk(RiskLevel::Medium, format!("unrecognized tool '{unknown}'"))
            }
        }
    }

    fn evaluate_code_execution(&self, args: &serde_json::Value) -> ApprovalDecision {
        let (Some(code), Some(language)) = (
            args.get("code").and_then(serde_json::Value::as_str),
            args.get("language").and_then(serde_json::Value::as_str),
        ) else {
            return self.decide_by_risk(
                RiskLevel::High,
                "code execution requires string 'code' and 'language' arguments".to_owned(),
            );
        };

        if matches!(language.trim().to_ascii_lowercase().as_str(), "bash" | "sh") {
            return self.evaluate_shell_code(code);
        }

        for pattern in &self.deny_patterns {
            if pattern.is_match(code) {
                return ApprovalDecision::Deny {
                    reason: format!("code snippet matches deny pattern '{}'", pattern.as_str()),
                    risk: RiskLevel::Critical,
                };
            }
        }
        if let Some((risk, reason)) = self.match_threat(code) {
            if risk == RiskLevel::Critical {
                return ApprovalDecision::Deny { reason, risk };
            }
            return self.decide_by_risk(risk.max(RiskLevel::High), reason);
        }
        self.decide_by_risk(
            RiskLevel::High,
            format!("code execution runs arbitrary {language} code"),
        )
    }

    fn evaluate_shell_code(&self, code: &str) -> ApprovalDecision {
        // Normalize backslash line continuations (`\\\n`) and line-spanning pipes (`|\n`)
        // so split payloads like `rm \\\n-rf /` or `curl ... |\n bash` cannot evade
        // deny patterns or built-in threat detection.
        let backslash_joined = collapse_shell_continuations(code);
        let pipe_joined = collapse_pipe_continuations(&backslash_joined);
        let mut gated: Option<(RiskLevel, String)> = None;

        for candidate in [code, backslash_joined.as_str(), pipe_joined.as_str()] {
            for pattern in &self.deny_patterns {
                if pattern.is_match(candidate) {
                    return ApprovalDecision::Deny {
                        reason: format!(
                            "shell snippet matches deny pattern '{}'",
                            pattern.as_str()
                        ),
                        risk: RiskLevel::Critical,
                    };
                }
            }
            if let Some((risk, reason)) = self.match_threat(candidate) {
                if risk == RiskLevel::Critical {
                    return ApprovalDecision::Deny { reason, risk };
                }
                if gated.as_ref().is_none_or(|(current, _)| risk > *current) {
                    gated = Some((risk, reason));
                }
            }
        }

        for line in pipe_joined
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            if let Some((RiskLevel::Critical, reason)) = self.match_threat(line) {
                return ApprovalDecision::Deny {
                    reason,
                    risk: RiskLevel::Critical,
                };
            }
            match self.evaluate_command(line) {
                decision @ ApprovalDecision::Deny { .. } => return decision,
                ApprovalDecision::RequireApproval { risk, reason } => {
                    if gated.as_ref().is_none_or(|(current, _)| risk > *current) {
                        gated = Some((risk, reason));
                    }
                }
                ApprovalDecision::Allow => {}
            }
        }
        if let Some((risk, reason)) = gated {
            return self.decide_by_risk(risk.max(RiskLevel::High), reason);
        }
        self.decide_by_risk(
            RiskLevel::High,
            "code execution runs arbitrary shell code".to_owned(),
        )
    }

    /// Approve an additional regex pattern for the rest of this session.
    ///
    /// The pattern is compiled eagerly so an invalid regex surfaces now instead of
    /// the first time it is consulted.
    pub fn approve_pattern_for_session(&mut self, pattern: impl Into<String>) -> HermesResult<()> {
        let raw = pattern.into();
        let compiled = compile_pattern(&raw)?;
        self.session_allow.push(compiled);
        Ok(())
    }

    /// Map a risk tier to the mode-specific decision.
    fn decide_by_risk(&self, risk: RiskLevel, reason: String) -> ApprovalDecision {
        match (self.mode, risk) {
            (ApprovalMode::Yolo, _)
            | (ApprovalMode::Safe | ApprovalMode::Smart, RiskLevel::Low) => ApprovalDecision::Allow,
            (ApprovalMode::Safe, RiskLevel::High | RiskLevel::Critical) => {
                tracing::warn!(?risk, "high-risk command denied in safe mode");
                ApprovalDecision::Deny { reason, risk }
            }
            (_, _) => ApprovalDecision::RequireApproval { reason, risk },
        }
    }

    /// Highest-risk built-in threat rule matching `command`, with its description.
    fn match_threat(&self, command: &str) -> Option<(RiskLevel, String)> {
        let mut best: Option<(RiskLevel, &'static str)> = None;
        for rule in &self.threats {
            if rule.pattern.is_match(command) && best.is_none_or(|(risk, _)| rule.risk > risk) {
                best = Some((rule.risk, rule.description));
            }
        }
        best.map(|(risk, description)| (risk, format!("built-in threat matched: {description}")))
    }
}

/// Compile an approval pattern, failing closed on invalid regex syntax.
fn compile_pattern(raw: &str) -> HermesResult<Regex> {
    Regex::new(raw).map_err(|err| {
        SecurityViolation::Pattern(format!("invalid approval pattern '{raw}': {err}")).into()
    })
}

/// Lower-case label for a risk tier, used inside decision reasons.
fn risk_label(risk: RiskLevel) -> &'static str {
    match risk {
        RiskLevel::Low => "low",
        RiskLevel::Medium => "medium",
        RiskLevel::High => "high",
        RiskLevel::Critical => "critical",
    }
}

/// Classify a (possibly compound) command line into a coarse risk tier.
///
/// The line is split on shell separators (`&`, `;`, `|`, newline) and each segment is
/// classified from every command position it contains, including command
/// substitutions introduced by `$(` or a backtick. The overall risk is the maximum.
fn classify_risk(command: &str) -> RiskLevel {
    command
        .split(['&', ';', '|', '\n'])
        .map(classify_segment)
        .max()
        .unwrap_or(RiskLevel::Medium)
}

/// Classify one `&`/`;`/`|`-separated segment of a command line.
///
/// Any command or process substitution (`$(`, a backtick, `<(`, `>(`) escalates the
/// segment to at least [`RiskLevel::High`]: substituted output feeds another command
/// and can smuggle a whole second pipeline past per-command allowlists.
fn classify_segment(segment: &str) -> RiskLevel {
    let mut risk: Option<RiskLevel> = None;
    for chunk in segment.split("$(").flat_map(|part| part.split('`')) {
        let chunk_risk = classify_chunk(chunk);
        risk = Some(risk.map_or(chunk_risk, |current| current.max(chunk_risk)));
    }
    let mut risk = risk.unwrap_or(RiskLevel::Medium);
    if contains_output_redirect(segment) {
        risk = risk.max(RiskLevel::Medium);
    }
    if contains_substitution(segment) {
        risk = risk.max(RiskLevel::High);
    }
    risk
}

/// Whether a segment contains a command (`$(...)`, backticks) or process
/// (`<(...)`, `>(...)`) substitution.
fn contains_substitution(segment: &str) -> bool {
    segment.contains("$(")
        || segment.contains('`')
        || segment.contains("<(")
        || segment.contains(">(")
}

/// Classify one command substitution chunk starting at its command position.
///
/// Leading inline `KEY=VALUE` environment assignments are inspected, not skipped:
/// an assignment to a dangerous key (see [`is_dangerous_env_key`]) escalates the
/// chunk to [`RiskLevel::Critical`]. The executable token is normalized to its
/// basename before list matching, so `/usr/bin/curl` classifies identically to
/// `curl`.
fn classify_chunk(chunk: &str) -> RiskLevel {
    let mut tokens = chunk
        .split_whitespace()
        .map(|token| token.trim_end_matches(')'));
    let mut binary = "";
    for token in tokens.by_ref() {
        if let Some(key) = env_assignment_key(token) {
            if is_dangerous_env_key(key) {
                return RiskLevel::Critical;
            }
            continue;
        }
        binary = token;
        break;
    }
    if binary.is_empty() {
        return RiskLevel::Medium;
    }
    let binary = executable_name(binary);
    let two_word = match tokens.next() {
        Some(second) => format!("{binary} {second}"),
        None => binary.to_owned(),
    };
    if HIGH_RISK_BINARIES.contains(&binary) || HIGH_RISK_PREFIXES.contains(&two_word.as_str()) {
        return RiskLevel::High;
    }
    // `rg --pre CMD` pipes every searched file through an arbitrary command.
    if binary == "rg" && chunk.contains("--pre") {
        return RiskLevel::High;
    }
    if binary == "find" && MUTATING_FIND_FLAGS.iter().any(|flag| chunk.contains(flag)) {
        return RiskLevel::Medium;
    }
    if LOW_RISK_BINARIES.contains(&binary) || LOW_RISK_PREFIXES.contains(&two_word.as_str()) {
        return RiskLevel::Low;
    }
    RiskLevel::Medium
}

/// The `KEY` of a leading `FOO=bar`-style environment variable assignment, if `token`
/// is a syntactically valid assignment.
fn env_assignment_key(token: &str) -> Option<&str> {
    let (key, _) = token.split_once('=')?;
    let mut chars = key.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => chars
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
            .then_some(key),
        _ => None,
    }
}

/// Reduce a path-qualified executable (`/usr/bin/curl`, `./git`) to its basename so
/// list matching sees the command that actually runs.
fn executable_name(binary: &str) -> &str {
    std::path::Path::new(binary)
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or(binary)
}

/// Detect a file-output redirection (`>`, `>>`, `2>file`), but not fd duplication (`2>&1`).
fn contains_output_redirect(segment: &str) -> bool {
    segment
        .char_indices()
        .any(|(index, ch)| ch == '>' && !segment[index + 1..].starts_with('&'))
}

/// Collapse POSIX shell backslash-newline line continuations (`\\\n`, `\\\r\n`).
fn collapse_shell_continuations(code: &str) -> String {
    let mut out = String::with_capacity(code.len());
    let mut chars = code.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.peek() {
                Some('\n') => {
                    chars.next();
                    continue;
                }
                Some('\r') => {
                    chars.next();
                    if matches!(chars.peek(), Some('\n')) {
                        chars.next();
                    }
                    continue;
                }
                _ => {}
            }
        }
        out.push(ch);
    }
    out
}

/// Join shell lines whose previous non-empty line ends with a pipe (`|`) or
/// chaining operator (`&&`, `||`) onto one logical line for threat inspection.
fn collapse_pipe_continuations(code: &str) -> String {
    let mut joined = String::with_capacity(code.len());
    let mut pending_join = false;
    for raw_line in code.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if pending_join {
            joined.push(' ');
        } else if !joined.is_empty() {
            joined.push('\n');
        }
        joined.push_str(trimmed);
        pending_join = trimmed.ends_with('|') || trimmed.ends_with("&&") || trimmed.ends_with("||");
    }
    joined
}
