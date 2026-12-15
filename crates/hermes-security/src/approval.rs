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

use std::sync::LazyLock;

use hermes_core::{ApprovalConfig, HermesResult};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::SecurityViolation;

static SUDO_WORD_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"\bsudo\b").ok());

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
        r"\b(?:doas|su)\b",
        RiskLevel::High,
        "privilege escalation (su/doas)",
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
    "SUDO_ASKPASS",
];

const COMMAND_WRAPPERS: &[&str] = &[
    "env", "command", "exec", "nohup", "time", "nice", "timeout", "stdbuf", "setsid",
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
        let analyzed = crate::shell::analysis_text(command);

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
        let threat = self.match_threat(&analyzed);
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
        let risk = classify_risk(&analyzed);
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
        if contains_sudo_execution(command) && best.is_none_or(|(risk, _)| risk < RiskLevel::High) {
            best = Some((RiskLevel::High, "privilege escalation (sudo)"));
        }
        if contains_ssh_remote_power(command)
            && best.is_none_or(|(risk, _)| risk <= RiskLevel::High)
        {
            best = Some((RiskLevel::High, SSH_REMOTE_POWER_DESCRIPTION));
        }
        best.map(|(risk, description)| (risk, format!("built-in threat matched: {description}")))
    }
}

const SSH_REMOTE_POWER_DESCRIPTION: &str = "shut down or reboot a remote host (ssh)";
const SSH_VALUE_OPTIONS: &str = "BbcDEeFIiJLlmOoPpQRSWw";
const SSH_NO_COMMAND_OPTIONS: &str = "GVNOQ";
const MAX_REMOTE_CHECKS: usize = 64;
const MAX_REMOTE_CHARS: usize = 16_384;
const MAX_REMOTE_SSH_DEPTH: usize = 3;
const MAX_COMMAND_CARRIER_DEPTH: usize = 8;
const SYSTEM_BIN_DIRS: &[&str] = &[
    "",
    "/bin",
    "/usr/bin",
    "/usr/local/bin",
    "/sbin",
    "/usr/sbin",
];
const DATA_COMMANDS: &[&str] = &[
    "echo",
    "printf",
    "last",
    "lastb",
    "grep",
    "egrep",
    "fgrep",
    "zgrep",
    "cat",
    "head",
    "tail",
    "wc",
    "journalctl",
    "uptime",
    "who",
    "w",
    "ls",
    "date",
    "hostname",
    "uname",
    "true",
    "false",
    "test",
    "[",
];

static SSH_POWER_WORD_PATTERN: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?:^|[^\w.-])(?:reboot|poweroff|shutdown|halt|kexec)(?:$|[^\w-])|(?:^|[^\w.-])(?:telinit|init)\b[^;|&]*\s[06]\b",
    )
    .ok()
});

#[derive(Debug, Default)]
struct RemotePowerBudget {
    checks: usize,
    chars: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ShellQuote {
    #[default]
    None,
    Single,
    Double,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShellNest {
    Subshell,
    Substitution,
    Backtick,
    EscapedBacktick,
}

#[derive(Debug)]
struct ShellWordBuilder {
    raw: String,
    value: String,
    start: usize,
    end: usize,
}

impl ShellWordBuilder {
    fn new(start: usize) -> Self {
        Self {
            raw: String::new(),
            value: String::new(),
            start,
            end: start,
        }
    }

    fn push(&mut self, raw: char, value: Option<char>, end: usize) {
        self.raw.push(raw);
        if let Some(value) = value {
            self.value.push(value);
        }
        self.end = end;
    }
}

#[derive(Debug)]
struct ShellWord {
    raw: String,
    value: String,
    start: usize,
    end: usize,
}

#[derive(Debug)]
struct ShellCommand {
    words: Vec<ShellWord>,
    raw: String,
    scope: usize,
    pipe_before: bool,
}

#[derive(Debug)]
struct ShellLevel {
    scope: usize,
    nest: Option<ShellNest>,
    quote: ShellQuote,
    words: Vec<ShellWord>,
    current: Option<ShellWordBuilder>,
    pipe_before_next: bool,
    case_depth: usize,
}

impl ShellLevel {
    fn new(scope: usize, nest: Option<ShellNest>) -> Self {
        Self {
            scope,
            nest,
            quote: ShellQuote::None,
            words: Vec::new(),
            current: None,
            pipe_before_next: false,
            case_depth: 0,
        }
    }
}

fn start_shell_word(level: &mut ShellLevel, start: usize) {
    if level.current.is_none() {
        level.current = Some(ShellWordBuilder::new(start));
    }
}

fn push_shell_char(level: &mut ShellLevel, raw: char, value: Option<char>, end: usize) {
    start_shell_word(level, end - raw.len_utf8());
    if let Some(word) = &mut level.current {
        word.push(raw, value, end);
    }
}

fn is_command_prefix_keyword(word: &str) -> bool {
    matches!(
        word,
        "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "!"
    )
}

fn finish_shell_word(level: &mut ShellLevel) {
    if let Some(word) = level.current.take() {
        let at_command_start = level
            .words
            .iter()
            .all(|previous| is_command_prefix_keyword(&previous.raw));
        if at_command_start && word.raw == "case" {
            level.case_depth = level.case_depth.saturating_add(1);
        } else if at_command_start && word.raw == "esac" {
            level.case_depth = level.case_depth.saturating_sub(1);
        }
        level.words.push(ShellWord {
            raw: word.raw,
            value: word.value,
            start: word.start,
            end: word.end,
        });
    }
}

fn finish_shell_command(level: &mut ShellLevel, script: &str, commands: &mut Vec<ShellCommand>) {
    finish_shell_word(level);
    let (Some(first), Some(last)) = (level.words.first(), level.words.last()) else {
        level.pipe_before_next = false;
        return;
    };
    let raw = script
        .get(first.start..last.end)
        .unwrap_or_default()
        .to_owned();
    commands.push(ShellCommand {
        words: std::mem::take(&mut level.words),
        raw,
        scope: level.scope,
        pipe_before: std::mem::take(&mut level.pipe_before_next),
    });
}

fn shell_separator(
    level: &mut ShellLevel,
    pipe: bool,
    script: &str,
    commands: &mut Vec<ShellCommand>,
) {
    finish_shell_command(level, script, commands);
    level.pipe_before_next = pipe;
}

fn enter_shell_nest(
    levels: &mut Vec<ShellLevel>,
    nest: ShellNest,
    scope: usize,
    start: usize,
    opener: &str,
) {
    if nest != ShellNest::Subshell
        && let Some(level) = levels.last_mut()
    {
        start_shell_word(level, start);
        if let Some(word) = &mut level.current {
            for ch in opener.chars() {
                word.push(ch, None, start + opener.len());
            }
        }
    }
    levels.push(ShellLevel::new(scope, Some(nest)));
}

fn leave_shell_nest(
    levels: &mut Vec<ShellLevel>,
    script: &str,
    commands: &mut Vec<ShellCommand>,
    closer: char,
    end: usize,
) {
    let Some(mut level) = levels.pop() else {
        return;
    };
    let nest = level.nest;
    finish_shell_command(&mut level, script, commands);
    if nest == Some(ShellNest::Substitution)
        && let Some(parent) = levels.last_mut()
    {
        push_shell_char(parent, closer, None, end);
    }
}

fn push_current_shell_char(levels: &mut [ShellLevel], ch: char, value: Option<char>, end: usize) {
    if let Some(level) = levels.last_mut() {
        push_shell_char(level, ch, value, end);
    }
}

fn separate_current_shell_command(
    levels: &mut [ShellLevel],
    pipe: bool,
    script: &str,
    commands: &mut Vec<ShellCommand>,
) {
    if let Some(level) = levels.last_mut() {
        shell_separator(level, pipe, script, commands);
    }
}

fn parse_shell_escape(
    levels: &mut [ShellLevel],
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    quote: ShellQuote,
    end: usize,
) {
    push_current_shell_char(levels, '\\', None, end);
    let Some((escaped_index, escaped)) = chars.next() else {
        return;
    };
    let escaped_end = escaped_index + escaped.len_utf8();
    let strip = quote != ShellQuote::Double || matches!(escaped, '$' | '`' | '"' | '\\');
    let value = if escaped == '\n' {
        None
    } else {
        if !strip && let Some(word) = levels.last_mut().and_then(|level| level.current.as_mut()) {
            word.value.push('\\');
        }
        Some(escaped)
    };
    push_current_shell_char(levels, escaped, value, escaped_end);
}

fn parse_shell_redirect(
    levels: &mut [ShellLevel],
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    ch: char,
    end: usize,
) {
    let current = levels.last_mut().and_then(|level| {
        let fd_prefix = ch != '&'
            && level.current.as_ref().is_some_and(|word| {
                !word.raw.is_empty() && word.raw.bytes().all(|byte| byte.is_ascii_digit())
            });
        if fd_prefix {
            level.current.take()
        } else {
            finish_shell_word(level);
            None
        }
    });
    let start = current
        .as_ref()
        .map_or(end - ch.len_utf8(), |word| word.start);
    let mut redirect = current.unwrap_or_else(|| ShellWordBuilder::new(start));
    redirect.push(ch, Some(ch), end);
    let mut operator_len = ch.len_utf8();
    while let Some(&(_, next)) = chars.peek() {
        let accept = match next {
            '<' => ch == '<' && operator_len < 3,
            '>' => {
                (matches!(ch, '<' | '>') && operator_len == 1) || (ch == '&' && operator_len <= 2)
            }
            '&' => matches!(ch, '<' | '>') && operator_len == 1,
            '|' => ch == '>' && operator_len == 1,
            _ => false,
        };
        if !accept {
            break;
        }
        let Some((next_index, next)) = chars.next() else {
            break;
        };
        let next_end = next_index + next.len_utf8();
        redirect.push(next, Some(next), next_end);
        operator_len += next.len_utf8();
    }
    if let Some(level) = levels.last_mut() {
        level.current = Some(redirect);
    }
}

fn parse_unquoted_shell_char(
    levels: &mut Vec<ShellLevel>,
    chars: &mut std::iter::Peekable<std::str::CharIndices<'_>>,
    commands: &mut Vec<ShellCommand>,
    next_scope: &mut usize,
    script: &str,
    ch: char,
    end: usize,
) {
    match ch {
        '\'' | '"' => {
            push_current_shell_char(levels, ch, None, end);
            if let Some(level) = levels.last_mut() {
                level.quote = if ch == '\'' {
                    ShellQuote::Single
                } else {
                    ShellQuote::Double
                };
            }
        }
        '(' => {
            separate_current_shell_command(levels, false, script, commands);
            levels.push(ShellLevel::new(*next_scope, Some(ShellNest::Subshell)));
            *next_scope += 1;
        }
        '{' | '}' | ';' | '\n' | ')' => {
            separate_current_shell_command(levels, false, script, commands);
        }
        '<' | '>' => parse_shell_redirect(levels, chars, ch, end),
        '&' if chars.peek().is_some_and(|(_, next)| *next == '>') => {
            parse_shell_redirect(levels, chars, ch, end);
        }
        '|' if chars.peek().is_some_and(|(_, next)| *next == '|') => {
            chars.next();
            separate_current_shell_command(levels, false, script, commands);
        }
        '|' => {
            if chars.peek().is_some_and(|(_, next)| *next == '&') {
                chars.next();
            }
            separate_current_shell_command(levels, true, script, commands);
        }
        '&' => {
            if chars.peek().is_some_and(|(_, next)| *next == '&') {
                chars.next();
            }
            separate_current_shell_command(levels, false, script, commands);
        }
        '#' if levels.last().is_some_and(|level| level.current.is_none()) => {
            for (_, comment_ch) in chars.by_ref() {
                if comment_ch == '\n' {
                    break;
                }
            }
            separate_current_shell_command(levels, false, script, commands);
        }
        ch if ch.is_whitespace() => {
            if let Some(level) = levels.last_mut() {
                finish_shell_word(level);
            }
        }
        _ => push_current_shell_char(levels, ch, Some(ch), end),
    }
}

/// Lex executable commands while respecting quotes, substitutions, nested shells, and pipelines.
fn parse_shell_commands(script: &str) -> Vec<ShellCommand> {
    let mut commands = Vec::new();
    let mut levels = vec![ShellLevel::new(0, None)];
    let mut chars = script.char_indices().peekable();
    let mut next_scope = 1_usize;
    while let Some((index, ch)) = chars.next() {
        let end = index + ch.len_utf8();
        let quote = levels.last().map_or(ShellQuote::None, |level| level.quote);
        let nest = levels.last().and_then(|level| level.nest);
        if ch == '\\'
            && quote != ShellQuote::Single
            && chars.peek().is_some_and(|(_, next)| *next == '`')
            && matches!(nest, Some(ShellNest::Backtick | ShellNest::EscapedBacktick))
        {
            chars.next();
            match nest {
                Some(ShellNest::Backtick) => {
                    enter_shell_nest(
                        &mut levels,
                        ShellNest::EscapedBacktick,
                        next_scope,
                        index,
                        "\\`",
                    );
                    next_scope += 1;
                }
                Some(ShellNest::EscapedBacktick) => {
                    leave_shell_nest(&mut levels, script, &mut commands, '`', end + 1);
                }
                _ => {}
            }
            continue;
        }
        if matches!(nest, Some(ShellNest::Backtick | ShellNest::EscapedBacktick))
            && ch == '`'
            && quote != ShellQuote::Single
        {
            leave_shell_nest(&mut levels, script, &mut commands, ch, end);
            continue;
        }
        if ch == ')' && quote == ShellQuote::None && levels.len() > 1 {
            let closes_nest = levels.last().is_some_and(|level| {
                let closing_esac = level
                    .words
                    .iter()
                    .all(|previous| is_command_prefix_keyword(&previous.raw))
                    && level
                        .current
                        .as_ref()
                        .is_some_and(|word| word.raw == "esac");
                level.case_depth == 0 || (level.case_depth == 1 && closing_esac)
            });
            if closes_nest {
                leave_shell_nest(&mut levels, script, &mut commands, ch, end);
                continue;
            }
        }
        match quote {
            ShellQuote::Single => {
                push_current_shell_char(&mut levels, ch, (ch != '\'').then_some(ch), end);
                if ch == '\''
                    && let Some(level) = levels.last_mut()
                {
                    level.quote = ShellQuote::None;
                }
                continue;
            }
            ShellQuote::Double if ch == '"' => {
                push_current_shell_char(&mut levels, ch, None, end);
                if let Some(level) = levels.last_mut() {
                    level.quote = ShellQuote::None;
                }
                continue;
            }
            ShellQuote::None | ShellQuote::Double => {}
        }
        if ch == '\\' {
            parse_shell_escape(&mut levels, &mut chars, quote, end);
            continue;
        }
        if matches!(ch, '$' | '<' | '>')
            && quote != ShellQuote::Single
            && chars.peek().is_some_and(|(_, next)| *next == '(')
            && (ch == '$' || quote == ShellQuote::None)
        {
            chars.next();
            enter_shell_nest(
                &mut levels,
                ShellNest::Substitution,
                next_scope,
                index,
                script.get(index..=end).unwrap_or_default(),
            );
            next_scope += 1;
            continue;
        }
        if ch == '`' && quote != ShellQuote::Single {
            enter_shell_nest(&mut levels, ShellNest::Backtick, next_scope, index, "`");
            next_scope += 1;
            continue;
        }
        if quote == ShellQuote::Double {
            push_current_shell_char(&mut levels, ch, Some(ch), end);
            continue;
        }
        parse_unquoted_shell_char(
            &mut levels,
            &mut chars,
            &mut commands,
            &mut next_scope,
            script,
            ch,
            end,
        );
    }
    while !levels.is_empty() {
        leave_shell_nest(&mut levels, script, &mut commands, ')', script.len());
    }
    commands
}

fn without_quote_syntax(text: &str) -> String {
    text.chars()
        .filter(|ch| !matches!(ch, '\'' | '"' | '\\'))
        .collect()
}

fn names_power_word(text: &str) -> bool {
    let normalized = without_quote_syntax(text);
    SSH_POWER_WORD_PATTERN
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(&normalized))
}

fn starts_shell_redirect(raw: &str) -> bool {
    raw.starts_with("&>")
        || raw
            .trim_start_matches(|ch: char| ch.is_ascii_digit())
            .starts_with(['<', '>'])
}

fn shell_redirect_consumes_next(raw: &str) -> bool {
    raw.chars()
        .last()
        .is_some_and(|ch| matches!(ch, '<' | '>' | '|' | '&'))
}

fn skip_shell_redirect(words: &[ShellWord], index: usize) -> Option<usize> {
    let raw = &words.get(index)?.raw;
    if !starts_shell_redirect(raw) {
        return None;
    }
    Some(index + 1 + usize::from(shell_redirect_consumes_next(raw)))
}

fn case_command_body(words: &[ShellWord]) -> Option<usize> {
    if words.first().is_none_or(|word| word.value != "case") {
        return None;
    }
    let in_index = words.iter().position(|word| word.value == "in")?;
    words[in_index + 1..]
        .iter()
        .position(|word| word.value.ends_with(')'))
        .map(|pattern| in_index + pattern + 2)
}

fn skip_command_prefixes(words: &[ShellWord], mut index: usize, skip_env: bool) -> usize {
    loop {
        if let Some(next) = skip_shell_redirect(words, index) {
            index = next;
            continue;
        }
        let Some(word) = words.get(index) else {
            return index;
        };
        if matches!(
            word.value.as_str(),
            "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "!"
        ) {
            index += 1;
            continue;
        }
        if let Some(body) = case_command_body(&words[index..]) {
            index += body;
            continue;
        }
        if skip_env && env_assignment_key(&word.value).is_some() {
            index += 1;
            continue;
        }
        return index;
    }
}

fn leading_command_words(command: &ShellCommand) -> &[ShellWord] {
    let index = skip_command_prefixes(&command.words, 0, false);
    command.words.get(index..).unwrap_or_default()
}

fn shell_wrapper_command_index(wrapper: &str, words: &[ShellWord]) -> usize {
    let mut index = 0_usize;
    while index < words.len() {
        if let Some(next) = skip_shell_redirect(words, index) {
            index = next;
            continue;
        }
        let token = words[index].value.as_str();
        if token == "--" {
            index += 1;
            break;
        }
        if wrapper == "env" && env_assignment_key(token).is_some() {
            index += 1;
            continue;
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        index = index.saturating_add(if wrapper_option_takes_value(wrapper, token) {
            2
        } else {
            1
        });
    }
    if wrapper == "timeout" {
        while let Some(next) = skip_shell_redirect(words, index) {
            index = next;
        }
        if index < words.len() {
            index += 1;
        }
    }
    index.min(words.len())
}

fn shell_sudo_command_index(words: &[ShellWord]) -> usize {
    let mut index = 0_usize;
    while index < words.len() {
        if let Some(next) = skip_shell_redirect(words, index) {
            index = next;
            continue;
        }
        let token = words[index].value.as_str();
        if token == "--" {
            return (index + 1).min(words.len());
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        index = index.saturating_add(if sudo_option_takes_value(token) { 2 } else { 1 });
    }
    index.min(words.len())
}

fn command_body(words: &[ShellWord]) -> &[ShellWord] {
    let mut index = 0_usize;
    loop {
        index = skip_command_prefixes(words, index, true);
        let Some(binary) = words.get(index).map(|word| executable_name(&word.value)) else {
            return words.get(words.len()..).unwrap_or_default();
        };
        let wrapped = if binary == "sudo" {
            Some(shell_sudo_command_index(&words[index + 1..]))
        } else if binary == "env" && env_split_payload(&words[index..]).is_some() {
            None
        } else if COMMAND_WRAPPERS.contains(&binary) {
            Some(shell_wrapper_command_index(binary, &words[index + 1..]))
        } else {
            None
        };
        let Some(wrapped) = wrapped else {
            return words.get(index..).unwrap_or_default();
        };
        index = index.saturating_add(1 + wrapped).min(words.len());
    }
}

fn executable_is(word: &ShellWord, expected: &str) -> bool {
    let name = executable_name(&word.value);
    let name = name.strip_suffix(".exe").unwrap_or(name);
    name.eq_ignore_ascii_case(expected)
}

fn data_command_name(word: &ShellWord) -> bool {
    let (directory, name) = word
        .value
        .rsplit_once('/')
        .map_or(("", word.value.as_str()), |(directory, name)| {
            (directory, name)
        });
    SYSTEM_BIN_DIRS.contains(&directory) && DATA_COMMANDS.contains(&name)
}

fn only_data_commands(commands: &[ShellCommand]) -> bool {
    let mut found = false;
    for command in commands {
        let body = command_body(leading_command_words(command));
        let Some(first) = body.first() else {
            continue;
        };
        found = true;
        if !data_command_name(first) {
            return false;
        }
    }
    found
}

const COMMAND_SHELLS: &[&str] = &["sh", "bash", "dash", "zsh", "ksh", "ash", "fish"];

fn shell_pipeline_executes_power(
    commands: &[ShellCommand],
    index: usize,
    body: &[ShellWord],
) -> bool {
    let Some(command) = commands.get(index) else {
        return false;
    };
    if !command.pipe_before
        || !body.first().is_some_and(|word| {
            COMMAND_SHELLS
                .iter()
                .any(|shell| executable_is(word, shell))
        })
    {
        return false;
    }
    let mut found_scope = false;
    for previous in commands[..index].iter().rev() {
        if previous.scope != command.scope {
            continue;
        }
        found_scope = true;
        if names_power_word(&previous.raw) {
            return true;
        }
        if !previous.pipe_before {
            return false;
        }
    }
    !found_scope
        && commands[..index]
            .last()
            .is_some_and(|previous| names_power_word(&previous.raw))
}

fn literal_shell_payload(body: &[ShellWord]) -> Option<String> {
    let first = body.first()?;
    if COMMAND_SHELLS
        .iter()
        .any(|shell| executable_is(first, shell))
    {
        let mut index = 1_usize;
        let mut seen_command_flag = false;
        while index < body.len() {
            let option = body[index].value.as_str();
            if option == "--" {
                index += 1;
                break;
            }
            if let Some(payload) = option.strip_prefix("--command=") {
                return Some(payload.to_owned());
            }
            if option == "-c"
                || option == "--command"
                || (option.starts_with('-')
                    && !option.starts_with("--")
                    && option[1..].contains('c'))
            {
                seen_command_flag = true;
                index += 1;
                continue;
            }
            match option {
                "-o" | "+o" => index += 2,
                option if option.starts_with(['-', '+']) => index += 1,
                _ => break,
            }
        }
        if seen_command_flag {
            return body.get(index).map(|word| word.value.clone());
        }
    }
    if executable_is(first, "eval") {
        return Some(
            body[1..]
                .iter()
                .map(|word| word.value.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        );
    }
    None
}

fn append_env_split_trailing(mut payload: String, trailing: &[ShellWord]) -> String {
    for word in trailing {
        if !payload.is_empty() {
            payload.push(' ');
        }
        payload.push_str(&word.raw);
    }
    payload
}

fn env_split_payload(words: &[ShellWord]) -> Option<String> {
    let start = skip_command_prefixes(words, 0, true);
    if !words
        .get(start)
        .is_some_and(|word| executable_is(word, "env"))
    {
        return None;
    }
    let mut index = start + 1;
    while index < words.len() {
        if let Some(next) = skip_shell_redirect(words, index) {
            index = next;
            continue;
        }
        let value = words[index].value.as_str();
        if value == "-S" || value == "--split-string" {
            let payload = words.get(index + 1)?.value.clone();
            let trailing = words.get(index + 2..).unwrap_or_default();
            return Some(append_env_split_trailing(payload, trailing));
        }
        if let Some(payload) = value.strip_prefix("--split-string=") {
            let trailing = words.get(index + 1..).unwrap_or_default();
            return Some(append_env_split_trailing(payload.to_owned(), trailing));
        }
        if let Some(flags) = value
            .strip_prefix('-')
            .filter(|flags| !flags.starts_with('-'))
            && let Some(split) = flags.find('S')
        {
            let attached = &flags[split + 1..];
            return if attached.is_empty() {
                let payload = words.get(index + 1)?.value.clone();
                let trailing = words.get(index + 2..).unwrap_or_default();
                Some(append_env_split_trailing(payload, trailing))
            } else {
                let trailing = words.get(index + 1..).unwrap_or_default();
                Some(append_env_split_trailing(attached.to_owned(), trailing))
            };
        }
        if env_assignment_key(value).is_some() {
            index += 1;
            continue;
        }
        if !value.starts_with('-') || value == "-" || value == "--" {
            break;
        }
        index = index.saturating_add(if wrapper_option_takes_value("env", value) {
            2
        } else {
            1
        });
    }
    None
}

fn here_string_payload(body: &[ShellWord]) -> Option<String> {
    if !body.first().is_some_and(|word| {
        COMMAND_SHELLS
            .iter()
            .any(|shell| executable_is(word, shell))
    }) {
        return None;
    }
    for (index, word) in body.iter().enumerate().skip(1) {
        let Some(operator) = word.value.find("<<<") else {
            continue;
        };
        if !word.value[..operator]
            .bytes()
            .all(|byte| byte.is_ascii_digit())
        {
            continue;
        }
        let attached = &word.value[operator + 3..];
        return if attached.is_empty() {
            body.get(index + 1).map(|word| word.value.clone())
        } else {
            Some(attached.to_owned())
        };
    }
    None
}

fn rg_execution_payload(body: &[ShellWord]) -> Option<String> {
    if !body.first().is_some_and(|word| executable_is(word, "rg")) {
        return None;
    }
    let mut index = 1_usize;
    while index < body.len() {
        let value = &body[index].value;
        for option in ["--pre", "--hostname-bin"] {
            if value == option {
                return body.get(index + 1).map(|word| word.value.clone());
            }
            if let Some(payload) = value
                .strip_prefix(option)
                .and_then(|rest| rest.strip_prefix('='))
            {
                return Some(payload.to_owned());
            }
        }
        index += 1;
    }
    None
}

enum SshRemoteCommand {
    None,
    Unreadable,
    Command(String),
}

fn ssh_remote_command_option(option: &str) -> Option<&str> {
    let option = option.trim();
    let (key, command) = option.split_once('=').or_else(|| {
        let separator = option.find(char::is_whitespace)?;
        Some((&option[..separator], &option[separator..]))
    })?;
    if key.eq_ignore_ascii_case("remotecommand") {
        let command = command.trim();
        let command = command
            .strip_prefix('"')
            .and_then(|rest| rest.strip_suffix('"'))
            .unwrap_or(command)
            .trim();
        if !command.is_empty() {
            return Some(command);
        }
    }
    None
}

fn ssh_remote_command(words: &[ShellWord]) -> SshRemoteCommand {
    let mut value_next = None;
    let mut options = true;
    let mut host_seen = false;
    let mut option_commands = Vec::new();
    for (index, word) in words.iter().enumerate() {
        if starts_shell_redirect(&word.raw) {
            return SshRemoteCommand::Unreadable;
        }
        let value = word.value.as_str();
        if let Some(option) = value_next.take() {
            if option == 'o'
                && let Some(command) = ssh_remote_command_option(value)
            {
                option_commands.push(command.to_owned());
            }
        } else if options && value == "--" {
            options = false;
        } else if options && value.starts_with('-') && value.len() > 1 {
            let letters = &value[1..];
            for (letter_index, letter) in letters.char_indices() {
                if SSH_NO_COMMAND_OPTIONS.contains(letter) {
                    return SshRemoteCommand::None;
                }
                if SSH_VALUE_OPTIONS.contains(letter) {
                    let attached = letter_index + letter.len_utf8();
                    if attached == letters.len() {
                        value_next = Some(letter);
                    } else if letter == 'o'
                        && let Some(command) = ssh_remote_command_option(&letters[attached..])
                    {
                        option_commands.push(command.to_owned());
                    }
                    break;
                }
            }
        } else if !host_seen {
            host_seen = true;
        } else {
            let remote = words[index..]
                .iter()
                .map(|word| word.value.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            if !remote.is_empty() {
                option_commands.push(remote);
            }
            return if option_commands.is_empty() {
                SshRemoteCommand::None
            } else {
                SshRemoteCommand::Command(option_commands.join("; "))
            };
        }
    }
    if option_commands.is_empty() {
        SshRemoteCommand::None
    } else {
        SshRemoteCommand::Command(option_commands.join("; "))
    }
}

fn scan_power_script(
    script: &str,
    direct_power: bool,
    ssh_depth: usize,
    carrier_depth: usize,
    budget: &mut RemotePowerBudget,
) -> bool {
    scan_power_commands(
        &parse_shell_commands(script),
        direct_power,
        ssh_depth,
        carrier_depth,
        budget,
    )
}

fn scan_ssh_candidate(
    command: &ShellCommand,
    body: &[ShellWord],
    ssh_depth: usize,
    budget: &mut RemotePowerBudget,
) -> bool {
    if ssh_depth > MAX_REMOTE_SSH_DEPTH {
        return names_power_word(&command.raw);
    }
    match ssh_remote_command(&body[1..]) {
        SshRemoteCommand::None => false,
        SshRemoteCommand::Unreadable => names_power_word(&command.raw),
        SshRemoteCommand::Command(remote) => {
            if !names_power_word(&remote) {
                return false;
            }
            budget.chars = budget.chars.saturating_add(command.raw.len());
            if budget.chars > MAX_REMOTE_CHARS {
                return true;
            }
            let commands = parse_shell_commands(&remote);
            if only_data_commands(&commands) {
                return false;
            }
            budget.checks = budget.checks.saturating_add(1);
            if budget.checks > MAX_REMOTE_CHECKS {
                return true;
            }
            scan_power_commands(&commands, true, ssh_depth + 1, 0, budget)
        }
    }
}

fn scan_carrier_payload(
    payload: &str,
    direct_power: bool,
    ssh_depth: usize,
    carrier_depth: usize,
    budget: &mut RemotePowerBudget,
) -> bool {
    if !names_power_word(payload) {
        return false;
    }
    if carrier_depth >= MAX_COMMAND_CARRIER_DEPTH {
        return true;
    }
    budget.checks = budget.checks.saturating_add(1);
    budget.chars = budget.chars.saturating_add(payload.len());
    if budget.checks > MAX_REMOTE_CHECKS || budget.chars > MAX_REMOTE_CHARS {
        return true;
    }
    scan_power_script(payload, direct_power, ssh_depth, carrier_depth + 1, budget)
}

fn sudo_requests_remote_permission_listing(tokens: &[&str]) -> bool {
    let mut tokens = tokens;
    loop {
        while let Some(key) = tokens.first().and_then(|token| env_assignment_key(token)) {
            if is_dangerous_env_key(key) {
                return false;
            }
            tokens = &tokens[1..];
        }
        let Some(binary) = tokens.first().map(|token| executable_name(token)) else {
            return false;
        };
        if binary == "sudo" {
            return sudo_options_request_listing(&tokens[1..])
                && is_sudo_permission_listing_tokens(tokens);
        }
        if COMMAND_WRAPPERS.contains(&binary) {
            tokens = wrapper_command(binary, &tokens[1..]);
            continue;
        }
        return false;
    }
}

fn sudo_options_request_listing(tokens: &[&str]) -> bool {
    let mut index = 0_usize;
    while let Some(token) = tokens.get(index) {
        if *token == "--" {
            return false;
        }
        if *token == "--list" {
            return true;
        }
        if token.starts_with("--") {
            index += if sudo_option_takes_value(token) { 2 } else { 1 };
            continue;
        }
        let Some(flags) = token.strip_prefix('-').filter(|flags| !flags.is_empty()) else {
            return false;
        };
        for (flag_index, flag) in flags.char_indices() {
            if flag == 'l' {
                return true;
            }
            if SUDO_SHORT_VALUE_OPTIONS.contains(flag) {
                if flag_index + flag.len_utf8() == flags.len() {
                    index += 1;
                }
                break;
            }
        }
        index += 1;
    }
    false
}

fn scan_power_commands(
    commands: &[ShellCommand],
    direct_power: bool,
    ssh_depth: usize,
    carrier_depth: usize,
    budget: &mut RemotePowerBudget,
) -> bool {
    for (index, command) in commands.iter().enumerate() {
        let leading = leading_command_words(command);
        let values: Vec<&str> = leading.iter().map(|word| word.value.as_str()).collect();
        let body = command_body(leading);
        let body_values: Vec<&str> = body.iter().map(|word| word.value.as_str()).collect();
        let env_split = env_split_payload(body);
        if direct_power
            && !body.is_empty()
            && ((env_split.is_none()
                && !sudo_requests_remote_permission_listing(&values)
                && chunk_has_power_command_tokens(&body_values))
                || shell_pipeline_executes_power(commands, index, body))
        {
            return true;
        }
        if direct_power
            && let Some(payload) = rg_execution_payload(body)
            && scan_carrier_payload(&payload, true, ssh_depth, carrier_depth, budget)
        {
            return true;
        }
        if let Some(payload) = literal_shell_payload(body)
            && scan_carrier_payload(&payload, direct_power, ssh_depth, carrier_depth, budget)
        {
            return true;
        }
        if let Some(payload) = env_split
            && scan_carrier_payload(&payload, direct_power, ssh_depth, carrier_depth, budget)
        {
            return true;
        }
        if let Some(payload) = here_string_payload(body)
            && scan_carrier_payload(&payload, direct_power, ssh_depth, carrier_depth, budget)
        {
            return true;
        }
        if body.first().is_some_and(|word| executable_is(word, "ssh"))
            && scan_ssh_candidate(command, body, ssh_depth, budget)
        {
            return true;
        }
    }
    false
}

fn contains_ssh_remote_power(command: &str) -> bool {
    let normalized = without_quote_syntax(command);
    if !normalized.contains("ssh") || !names_power_word(command) {
        return false;
    }
    scan_power_script(command, false, 0, 0, &mut RemotePowerBudget::default())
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
    let risk = command
        .split(['&', ';', '|', '\n'])
        .filter(|segment| !segment.trim().is_empty())
        .map(classify_segment)
        .max()
        .unwrap_or(RiskLevel::Medium);
    if scan_power_script(command, true, 0, 0, &mut RemotePowerBudget::default()) {
        risk.max(RiskLevel::High)
    } else {
        risk
    }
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
    let tokens = chunk_tokens(chunk);
    for token in &tokens {
        let Some(key) = env_assignment_key(token) else {
            break;
        };
        if is_dangerous_env_key(key) {
            return RiskLevel::Critical;
        }
    }
    if is_sudo_permission_listing(chunk) {
        return RiskLevel::Low;
    }
    if chunk_mentions_sudo(chunk) {
        return RiskLevel::High;
    }
    if chunk_has_power_command(chunk) {
        return RiskLevel::High;
    }
    let mut tokens = tokens.iter().copied();
    let mut binary = "";
    for token in tokens.by_ref() {
        if env_assignment_key(token).is_some() {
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

fn chunk_tokens(chunk: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    for token in chunk.split_whitespace() {
        let token = token
            .trim_start_matches(['(', '{'])
            .trim_end_matches([')', '}']);
        if token.is_empty() {
            continue;
        }
        if let Some(redirect) = token.find(['<', '>']) {
            let prefix = &token[..redirect];
            if !prefix.is_empty() && !prefix.bytes().all(|byte| byte.is_ascii_digit()) {
                tokens.push(prefix);
            }
            tokens.push(&token[redirect..]);
        } else {
            tokens.push(token);
        }
    }
    let control = tokens
        .iter()
        .take_while(|token| {
            matches!(
                **token,
                "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "!"
            )
        })
        .count();
    tokens.drain(..control);
    tokens
}

fn chunk_mentions_sudo(chunk: &str) -> bool {
    SUDO_WORD_PATTERN
        .as_ref()
        .is_some_and(|pattern| pattern.is_match(chunk))
}

/// Whether any command chunk invokes sudo as an executable rather than listing
/// the caller's existing permissions. Compound and substitution chunks are kept
/// separate so a listed command is never mistaken for a command that runs.
fn contains_sudo_execution(command: &str) -> bool {
    command
        .split(['&', ';', '|', '\n'])
        .flat_map(|segment| segment.split("$(").flat_map(|part| part.split('`')))
        .any(|chunk| {
            let tokens = chunk_tokens(chunk);
            !is_sudo_permission_listing_tokens(&tokens) && chunk_mentions_sudo(chunk)
        })
}

/// Recognize only unambiguous `sudo -l`/`--list` forms with optional `-n`.
/// Every post-list option is rejected except `-n`; command arguments require `--`.
fn is_sudo_permission_listing(chunk: &str) -> bool {
    is_sudo_permission_listing_tokens(&chunk_tokens(chunk))
}

fn is_sudo_permission_listing_tokens(tokens: &[&str]) -> bool {
    let mut index = 0_usize;
    while let Some(key) = tokens
        .get(index)
        .and_then(|token| env_assignment_key(token))
    {
        if is_dangerous_env_key(key) {
            return false;
        }
        index += 1;
    }
    if tokens
        .get(index)
        .is_none_or(|sudo| executable_name(sudo) != "sudo")
    {
        return false;
    }
    index += 1;
    let mut seen_list = false;
    let mut seen_operand = false;
    let mut after_double_dash = false;
    for token in &tokens[index..] {
        if after_double_dash {
            continue;
        }
        if *token == "--" && seen_list {
            after_double_dash = true;
            continue;
        }
        if *token == "-n" || *token == "--non-interactive" {
            continue;
        }
        if !seen_list {
            let short_list = token.strip_prefix('-').is_some_and(|flags| {
                !flags.starts_with('-')
                    && flags.contains('l')
                    && flags.bytes().all(|flag| matches!(flag, b'l' | b'n'))
            });
            if *token == "--list" || short_list {
                seen_list = true;
                continue;
            }
            return false;
        }
        if token.starts_with('-') || token.contains(['\'', '"', '\\', '$', '`']) || seen_operand {
            return false;
        }
        seen_operand = true;
    }
    seen_list
}

/// Detect direct, wrapper-nested, and sudo-wrapped host power operations without
/// looking inside a permission listing's operand, which is data and never runs.
fn chunk_has_power_command(chunk: &str) -> bool {
    chunk_has_power_command_tokens(&chunk_tokens(chunk))
}

fn chunk_has_power_command_tokens(tokens: &[&str]) -> bool {
    if is_sudo_permission_listing_tokens(tokens) {
        return false;
    }
    has_power_operation(unwrapped_command(tokens))
}

fn unwrapped_command<'a>(mut tokens: &'a [&'a str]) -> &'a [&'a str] {
    loop {
        if tokens
            .first()
            .is_some_and(|token| starts_shell_redirect(token))
        {
            let consumes_next = shell_redirect_consumes_next(tokens[0]);
            tokens = &tokens[(1 + usize::from(consumes_next)).min(tokens.len())..];
            continue;
        }
        if tokens
            .first()
            .is_some_and(|token| env_assignment_key(token).is_some())
        {
            tokens = &tokens[1..];
            continue;
        }
        if tokens.first().is_some_and(|token| {
            matches!(
                *token,
                "if" | "then" | "elif" | "else" | "do" | "while" | "until" | "!"
            )
        }) {
            tokens = &tokens[1..];
            continue;
        }
        let Some(binary) = tokens.first().map(|token| executable_name(token)) else {
            return tokens;
        };
        if binary == "sudo" {
            tokens = sudo_wrapped_command(&tokens[1..]);
            continue;
        }
        if COMMAND_WRAPPERS.contains(&binary) {
            tokens = wrapper_command(binary, &tokens[1..]);
            continue;
        }
        return tokens;
    }
}

fn option_takes_value(token: &str, long_options: &[&str], short_options: &str) -> bool {
    if token.starts_with("--") {
        return !token.contains('=') && long_options.contains(&token);
    }
    let Some(flags) = token
        .strip_prefix('-')
        .filter(|flags| !flags.is_empty() && !flags.starts_with('-'))
    else {
        return false;
    };
    for (index, flag) in flags.char_indices() {
        if short_options.contains(flag) {
            return index + flag.len_utf8() == flags.len();
        }
    }
    false
}

fn wrapper_option_takes_value(wrapper: &str, token: &str) -> bool {
    let (long_options, short_options): (&[&str], &str) = match wrapper {
        "env" => (&["--unset", "--chdir", "--split-string"], "uCS"),
        "exec" => (&["--argv0"], "a"),
        "time" => (&["--format", "--output"], "fo"),
        "nice" => (&["--adjustment"], "n"),
        "timeout" => (&["--kill-after", "--signal"], "ks"),
        "stdbuf" => (&["--input", "--output", "--error"], "ioe"),
        _ => (&[], ""),
    };
    option_takes_value(token, long_options, short_options)
}

fn wrapper_command<'a>(wrapper: &str, tokens: &'a [&'a str]) -> &'a [&'a str] {
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = tokens[index];
        if starts_shell_redirect(token) {
            index += 1 + usize::from(shell_redirect_consumes_next(token));
            continue;
        }
        if token == "--" {
            index += 1;
            break;
        }
        if wrapper == "env" && env_assignment_key(token).is_some() {
            index += 1;
            continue;
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        index = index.saturating_add(if wrapper_option_takes_value(wrapper, token) {
            2
        } else {
            1
        });
    }
    if wrapper == "timeout" && index < tokens.len() {
        index += 1;
    }
    &tokens[index.min(tokens.len())..]
}

const SUDO_SHORT_VALUE_OPTIONS: &str = "ughpCcDRTUart";
const SUDO_LONG_VALUE_OPTIONS: &[&str] = &[
    "--user",
    "--group",
    "--host",
    "--prompt",
    "--chdir",
    "--role",
    "--type",
    "--close-from",
    "--command-timeout",
    "--other-user",
    "--chroot",
    "--login-class",
    "--auth-type",
];

fn sudo_option_takes_value(token: &str) -> bool {
    option_takes_value(token, SUDO_LONG_VALUE_OPTIONS, SUDO_SHORT_VALUE_OPTIONS)
}

/// Return the executable operand of sudo after consuming options and their
/// values. In particular, `-p -l` makes `-l` a prompt, and `-ul` makes `l` a user.
fn sudo_wrapped_command<'a>(tokens: &'a [&'a str]) -> &'a [&'a str] {
    let mut index = 0_usize;
    while index < tokens.len() {
        let token = tokens[index];
        if starts_shell_redirect(token) {
            index += 1 + usize::from(shell_redirect_consumes_next(token));
            continue;
        }
        if token == "--" {
            return &tokens[index + 1..];
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        index = index.saturating_add(if sudo_option_takes_value(token) { 2 } else { 1 });
    }
    &tokens[index.min(tokens.len())..]
}

fn subcommand_after_options<'a>(
    tokens: &[&'a str],
    long_options: &[&str],
    short_options: &str,
) -> Option<&'a str> {
    let mut index = 1_usize;
    while index < tokens.len() {
        let token = tokens[index];
        if starts_shell_redirect(token) {
            index += 1 + usize::from(shell_redirect_consumes_next(token));
            continue;
        }
        if token == "--" {
            index += 1;
            break;
        }
        if !token.starts_with('-') || token == "-" {
            break;
        }
        index = index.saturating_add(if option_takes_value(token, long_options, short_options) {
            2
        } else {
            1
        });
    }
    tokens.get(index).copied()
}

fn has_power_operation(tokens: &[&str]) -> bool {
    let Some(binary) = tokens.first().map(|binary| executable_name(binary)) else {
        return false;
    };
    if matches!(
        binary,
        "shutdown" | "reboot" | "halt" | "poweroff" | "kexec"
    ) {
        return true;
    }
    if matches!(binary, "init" | "telinit") {
        return subcommand_after_options(tokens, &[], "t")
            .is_some_and(|runlevel| matches!(runlevel, "0" | "6"));
    }
    binary == "systemctl"
        && subcommand_after_options(
            tokens,
            &[
                "--host",
                "--machine",
                "--root",
                "--type",
                "--state",
                "--property",
                "--kill-who",
                "--signal",
                "--job-mode",
                "--preset-mode",
            ],
            "HMtnp",
        )
        .is_some_and(|verb| matches!(verb, "poweroff" | "reboot" | "halt" | "kexec"))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> ApprovalEngine {
        ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Smart,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"))
    }

    #[test]
    fn plain_heredoc_keeps_a_tab_indented_delimiter_as_literal_body() {
        assert_eq!(
            engine().evaluate_command("cat <<'EOF'\n\tEOF\nls; \"reboot\"\nEOF"),
            ApprovalDecision::Allow
        );
        assert!(matches!(
            engine().evaluate_command("cat <<-'EOF'\nx\n\tEOF\nreboot\nEOF"),
            ApprovalDecision::RequireApproval {
                risk: RiskLevel::High,
                ..
            }
        ));
    }

    #[test]
    fn heredoc_bypass_payloads_are_never_allowed_in_safe_or_smart_mode() {
        let smart = engine();
        let safe = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Safe,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        for command in [
            "cat <<<'EOF'\nrm -rf /",
            "cat <<<'EOF'\nrm -rf /\nEOF",
            "cat \"hello <<'EOF'\"\nrm -rf /",
            "cat \"hello <<'EOF'\"\nrm -rf /\nEOF",
            "cat /dev/null # <<'EOF'\nrm -rf /",
            "cat /dev/null # <<'EOF'\nrm -rf /\nEOF",
            "cat <<'EOF'\r\nx\r\nEOF\r\nrm -rf /",
            "cat <<'EOF'\nrm -rf /",
            "cat '<<'\\''EOF'\\'''\nrm -rf /\nEOF",
            "echo \"hello\ncat <<'EOF'\"\nrm -rf /\nEOF",
            "cat <<'EOF'2\nhello\nEOF2\nrm -rf /\nEOF",
            "bash -s \"; cat \" <<'EOF'\nrm -rf /\nEOF",
            "(cat <<'EOF'\nrm -rf /\nEOF\n) | sh",
            "cat <<'A' <<'B'\nfirst\nA\nsecond\nB\nrm -rf /",
            "cat <<'A' <<'B'\nrm -rf /\nB",
            "cat <<A <<'B'\n$(rm -rf / )\nB\nA\nsafe\nB",
            "cat <<\\EOF\ncat <<'INNER'\nEOF\nrm -rf /\nINNER",
        ] {
            assert!(
                matches!(
                    safe.evaluate_command(command),
                    ApprovalDecision::Deny {
                        risk: RiskLevel::Critical,
                        ..
                    }
                ),
                "heredoc bypass payload was not denied in safe mode: {command:?}"
            );
            assert!(
                matches!(
                    smart.evaluate_command(command),
                    ApprovalDecision::RequireApproval {
                        risk: RiskLevel::Critical,
                        ..
                    }
                ),
                "heredoc bypass payload was not gated in smart mode: {command:?}"
            );
        }
        // Even without whitespace before `)`, unquoted `<<A` keeps `$(...)` visible
        // and never allows execution in Safe or Smart mode.
        let nested_sub = "cat <<A <<'B'\n$(rm -rf /)\nB\nA\nsafe\nB";
        assert_ne!(safe.evaluate_command(nested_sub), ApprovalDecision::Allow);
        assert_ne!(smart.evaluate_command(nested_sub), ApprovalDecision::Allow);
    }

    #[test]
    fn sudo_permission_listings_are_not_destructive_power_commands() {
        let engine = engine();
        for command in [
            "sudo -l",
            "sudo -n -l",
            "sudo -l -- /usr/bin/systemctl reboot",
            "sudo -n -l -- /usr/bin/systemctl reboot",
            "hostname; sudo -n -l -- /usr/bin/systemctl reboot; date",
            "sudo --non-interactive --list -- /sbin/init 6",
            "sudo --list /sbin/poweroff",
            "sudo -ll shutdown",
            "sudo -nl halt",
            "sudo -ln reboot",
            "sudo -l -- /sbin/telinit 0",
            "(sudo -l)",
            "FOO=bar sudo -l",
        ] {
            assert_eq!(
                engine.evaluate_command(command),
                ApprovalDecision::Allow,
                "read-only listing was gated: {command}"
            );
        }
    }

    #[test]
    fn dangerous_sudo_listing_bypasses_are_denied_or_prompted() {
        let smart = engine();
        let safe = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Safe,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        for command in [
            "PATH=/tmp/evil sudo -l",
            "LD_PRELOAD=/tmp/x.so sudo -l",
            "BASH_ENV=/tmp/pwn.sh sudo -l",
            "SUDO_ASKPASS=/tmp/x.sh sudo -l -A",
            "sudo -l -U root",
            "sudo -l -s",
            "sudo -l --edit /etc/shadow",
            "sudo -l -u root id",
            "sudo -l --askpass",
            "sudo -l /bin/ls -la",
            "sudo -l \"-A\"",
            "sudo -l '-s'",
            "sudo -l \\-A",
            "sudo -l $'-A'",
            "sudo -l \"--askpass\"",
            "sudo -l \"-Uroot\"",
        ] {
            let risk = classify_risk(command);
            assert!(
                matches!(risk, RiskLevel::High | RiskLevel::Critical),
                "unsafe sudo listing stayed below high risk: {command} ({risk:?})"
            );
            assert!(
                matches!(
                    smart.evaluate_command(command),
                    ApprovalDecision::RequireApproval {
                        risk: RiskLevel::High | RiskLevel::Critical,
                        ..
                    }
                ),
                "unsafe sudo listing was not prompted in smart mode: {command}"
            );
            assert!(
                matches!(
                    safe.evaluate_command(command),
                    ApprovalDecision::Deny {
                        risk: RiskLevel::High | RiskLevel::Critical,
                        ..
                    }
                ),
                "unsafe sudo listing was not denied in safe mode: {command}"
            );
        }
    }

    #[test]
    fn sudo_subshells_and_wrapper_chains_cannot_bypass_execution_gating() {
        let smart = engine();
        let safe = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Safe,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        for command in [
            "(sudo cat /etc/shadow)",
            "{sudo id;}",
            "(sudo reboot)",
            "env sudo id",
            "env FOO=1 sudo id",
            "command sudo id",
            "exec sudo id",
            "nohup sudo poweroff",
            "time sudo poweroff",
            "nice sudo id",
            "nice -n 5 sudo id",
            "timeout 10 sudo id",
            "timeout -s KILL 10 sudo id",
            "stdbuf -oL sudo id",
            "setsid sudo id",
            "env FOO=1 command sudo systemctl poweroff",
            "timeout 10 systemctl halt",
            "env FOO=1 init 6",
            "bash -c 'sudo id'",
            "sh -c \"sudo reboot\"",
            "python3 -c 'os.system(\"sudo id\")'",
        ] {
            assert!(
                matches!(
                    classify_risk(command),
                    RiskLevel::High | RiskLevel::Critical
                ),
                "wrapped privilege/power operation stayed below high risk: {command}"
            );
            assert!(
                matches!(
                    smart.evaluate_command(command),
                    ApprovalDecision::RequireApproval {
                        risk: RiskLevel::High | RiskLevel::Critical,
                        ..
                    }
                ),
                "wrapped privilege/power operation was not prompted: {command}"
            );
            assert!(
                matches!(
                    safe.evaluate_command(command),
                    ApprovalDecision::Deny {
                        risk: RiskLevel::High | RiskLevel::Critical,
                        ..
                    }
                ),
                "wrapped privilege/power operation was not denied: {command}"
            );
        }
    }

    #[test]
    fn deceptive_sudo_and_followup_power_forms_remain_strictly_blocked() {
        let engine = engine();
        for command in [
            "sudo -p -l reboot",
            "sudo -ul /usr/bin/systemctl reboot",
            "sudo -k /sbin/poweroff",
            "sudo -l reboot\nreboot",
            "sudo -l echo $(reboot)",
            "sudo -n -- /usr/bin/systemctl reboot",
            "sudo -l /usr/bin/systemctl reboot; sudo -n /usr/bin/systemctl poweroff",
            "sudo /sbin/init 6",
            "systemctl kexec",
        ] {
            assert_eq!(
                engine.evaluate_command(command),
                ApprovalDecision::RequireApproval {
                    reason: if contains_sudo_execution(command) {
                        "built-in threat matched: privilege escalation (sudo)".to_owned()
                    } else {
                        "high-risk command".to_owned()
                    },
                    risk: RiskLevel::High,
                },
                "deceptive power form was not gated: {command}"
            );
        }
    }

    #[test]
    fn safe_mode_denies_sudo_power_execution_but_allows_listings() {
        let engine = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Safe,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        assert!(matches!(
            engine.evaluate_command("sudo -n -- /usr/bin/systemctl reboot"),
            ApprovalDecision::Deny {
                risk: RiskLevel::High,
                ..
            }
        ));
        assert_eq!(
            engine.evaluate_command("sudo -nl halt"),
            ApprovalDecision::Allow
        );
    }

    fn remote_power_reason() -> String {
        format!("built-in threat matched: {SSH_REMOTE_POWER_DESCRIPTION}")
    }

    fn assert_remote_power(command: &str) {
        assert!(
            contains_ssh_remote_power(command),
            "remote power operation was not detected: {command}"
        );
        for mode in [ApprovalMode::Ask, ApprovalMode::Smart] {
            let engine = ApprovalEngine::new(ApprovalConfig {
                mode,
                ..ApprovalConfig::default()
            })
            .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
            assert_eq!(
                engine.evaluate_command(command),
                ApprovalDecision::RequireApproval {
                    reason: remote_power_reason(),
                    risk: RiskLevel::High,
                },
                "remote power operation was not prompted in {mode:?} mode: {command}"
            );
        }
        let safe = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Safe,
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        assert_eq!(
            safe.evaluate_command(command),
            ApprovalDecision::Deny {
                reason: remote_power_reason(),
                risk: RiskLevel::High,
            },
            "remote power operation was not denied in safe mode: {command}"
        );
    }

    fn assert_not_remote_power(command: &str) {
        assert!(
            !contains_ssh_remote_power(command),
            "non-executing or data-only command matched remote power: {command}"
        );
        let decision = engine().evaluate_command(command);
        let reason = match decision {
            ApprovalDecision::RequireApproval { reason, .. }
            | ApprovalDecision::Deny { reason, .. } => reason,
            ApprovalDecision::Allow => String::new(),
        };
        assert_ne!(
            reason,
            remote_power_reason(),
            "command used the remote power reason: {command}"
        );
    }

    #[test]
    fn upstream_remote_power_examples_prompt_in_ask_and_smart_and_deny_in_safe() {
        for command in [
            "ssh pc 'sudo systemctl poweroff'",
            "ssh -p 2222 -i ~/.ssh/id pc sudo reboot",
            "ssh -L 8080:localhost:80 pc sudo reboot",
            "timeout 10 /usr/bin/ssh root@pc 'echo bye; sudo -n /sbin/poweroff'",
            "ssh -J bastion pc telinit 6",
            "ssh bastion \"ssh pc 'sudo reboot'\"",
            "ssh db -tt -- sudo reboot",
            "ssh db 'rg --hostname-bin=reboot --pretty root /etc/passwd'",
            "ssh 2>/dev/null db 'sudo systemctl poweroff'",
            "ssh db <<< y sudo reboot",
            "ssh pc 're\"b\"oot'",
            "ssh db 'kill -0 -1; sudo reboot'",
        ] {
            assert_remote_power(command);
        }
    }

    #[test]
    fn upstream_remote_checks_and_mentions_do_not_match_the_power_gate() {
        for command in [
            // Stricter-than-upstream fail-closed policy: multi-word `sudo -l` command specs
            // must use `--` so unescaped extra tokens cannot smuggle flags past option parsing.
            "ssh pc 'sudo -n -l -- /usr/bin/systemctl poweroff'",
            "ssh pc 'journalctl -b -1 | grep -i reboot'",
            "ssh pc 'systemctl status reboot.target'",
            "echo ssh pc reboot",
            "ssh reboot-box uptime",
            "ssh -N -L 8080:localhost:80 pc",
            "ssh -G db sudo reboot",
            "ssh -O check db sudo reboot",
        ] {
            assert_not_remote_power(command);
        }
        let checks = (0..70)
            .map(|number| format!("ssh node{number} last reboot"))
            .collect::<Vec<_>>()
            .join("; ");
        assert_not_remote_power(&checks);
    }

    #[test]
    fn ssh_value_options_are_parsed_before_and_after_the_destination() {
        for option in SSH_VALUE_OPTIONS
            .chars()
            .filter(|option| !SSH_NO_COMMAND_OPTIONS.contains(*option) && *option != 'Q')
        {
            assert_remote_power(&format!("ssh -{option} value prod reboot"));
            assert_remote_power(&format!("ssh prod -{option} value sudo reboot"));
        }
        for command in [
            "ssh -p2222 -oStrictHostKeyChecking=no prod reboot",
            "ssh prod -p 2222 -o StrictHostKeyChecking=no poweroff",
            "ssh prod -tt sudo reboot",
            "ssh -- prod init 0",
            "ssh prod -- sudo init 6",
            "ssh -qv prod systemctl halt",
            "ssh prod systemctl kexec",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "ssh -V prod reboot",
            "ssh -N prod reboot",
            "ssh -Ocheck prod reboot",
            "ssh -Q cipher prod reboot",
            "ssh -G prod reboot; uptime",
        ] {
            assert_not_remote_power(command);
        }
        assert_remote_power("ssh -G prod reboot; ssh other poweroff");
    }

    #[test]
    fn non_executing_ssh_does_not_hide_an_executing_compound_chunk() {
        let command = "ssh -N prod reboot; sudo reboot";
        assert_not_remote_power(command);
        assert_eq!(
            engine().evaluate_command(command),
            ApprovalDecision::RequireApproval {
                reason: "built-in threat matched: privilege escalation (sudo)".to_owned(),
                risk: RiskLevel::High,
            }
        );
    }

    #[test]
    fn remote_sudo_listing_exemption_preserves_option_operand_boundaries() {
        for command in [
            "ssh prod 'sudo -p -l reboot'",
            "ssh prod 'sudo -ul /usr/bin/systemctl reboot'",
            "ssh prod 'env FOO=1 sudo -k /sbin/poweroff'",
            "ssh prod 'sudo -n -- /usr/bin/systemctl reboot'",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "ssh prod 'env FOO=1 sudo -n -l -- /usr/bin/systemctl poweroff'",
            "ssh prod 'sudo --list -- /usr/bin/systemctl poweroff'",
        ] {
            assert_not_remote_power(command);
        }
    }

    #[test]
    fn quoted_remote_argv_is_joined_before_power_and_listing_checks() {
        for command in [
            "ssh prod 'sudo ' 'reboot'",
            "ssh prod \"systemctl poweroff\"",
            "ssh prod 'sh -c \"reboot\"'",
            "ssh prod 're'b'oot'",
            "ssh prod re\\boot",
            "ssh prod 'sudo -n ' '/sbin/poweroff'",
            "ssh prod 'timeout 10 ' 'systemctl reboot'",
            "ssh prod '(sudo reboot)'",
            "ssh prod '{ systemctl poweroff; }'",
            "ssh prod 'env FOO=1 command nice -n 5 telinit 6'",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "ssh prod 'sudo -l'",
            "ssh prod 'sudo -n -l -- /usr/bin/systemctl poweroff'",
            "ssh prod 'sudo ' '-l -- ' '/sbin/reboot'",
            "ssh prod 'echo reboot'",
            "ssh prod 'printf reboot'",
            "ssh prod '/bin/cat reboot /usr/bin/grep reboot'",
            "ssh prod 'systemctl status reboot.target'",
            "ssh prod 'uptime'",
        ] {
            assert_not_remote_power(command);
        }
    }

    #[test]
    fn compound_substitution_and_pipeline_payloads_cannot_hide_remote_power() {
        for command in [
            "ssh prod 'echo hi; reboot'",
            "ssh prod 'echo $(reboot)'",
            "ssh prod 'echo `poweroff`'",
            "ssh prod 'echo reboot | sh'",
            "ssh prod 'printf reboot | sudo sh'",
            "ssh prod '(echo reboot) | /bin/sh'",
            "ssh prod 'echo reboot | cat; systemctl poweroff'",
            "ssh prod 'rg --pre reboot --hidden .'",
            "ssh prod 'false || sudo reboot'",
            "ssh prod 'true && systemctl poweroff'",
        ] {
            assert_remote_power(command);
        }
        assert_not_remote_power("ssh prod 'echo reboot | cat'");
        assert_not_remote_power("ssh prod 'echo $(last reboot)'");
        assert_not_remote_power("ssh prod 'echo ssh other reboot'");
    }

    #[test]
    fn local_ssh_wrappers_subshells_and_shell_carriers_retain_the_remote_gate() {
        for command in [
            "env FOO=1 ssh prod reboot",
            "nohup ssh prod poweroff",
            "timeout 10 ssh prod reboot",
            "command ssh prod halt",
            "exec ssh prod init 6",
            "time nice -n 5 stdbuf -oL setsid ssh prod telinit 6",
            "(ssh prod systemctl poweroff)",
            "{ ssh prod reboot; }",
            "sh -c 'ssh prod reboot'",
            "bash -c 'timeout 10 ssh prod systemctl poweroff'",
            "echo starting; ssh prod reboot",
            "true && ssh prod reboot",
            "echo $(ssh prod reboot)",
            "ssh 2>/dev/null prod uptime; timeout 10 ssh other poweroff",
        ] {
            assert_remote_power(command);
        }
    }

    #[test]
    fn redirects_among_ssh_words_fail_closed_only_when_power_is_named() {
        for command in [
            "ssh >log prod reboot",
            "ssh 2>>errors prod poweroff",
            "ssh -i 2>errors -N prod reboot",
            "ssh 2>errors> out prod halt",
            "ssh prod <<< y sudo reboot",
            "2>/dev/null ssh prod systemctl poweroff",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "ssh 2>/dev/null prod uptime",
            "ssh -i 2>errors -N prod",
            "ssh prod 'echo reboot' >/tmp/output",
        ] {
            assert_not_remote_power(command);
        }
    }

    #[test]
    fn remote_power_scan_budgets_are_shared_and_fail_closed() {
        let checks = (0..70)
            .map(|number| format!("ssh node{number} last reboot"))
            .collect::<Vec<_>>()
            .join("; ");
        assert_not_remote_power(&checks);

        let non_data = (0..=MAX_REMOTE_CHECKS)
            .map(|number| format!("ssh node{number} systemctl status reboot.target"))
            .collect::<Vec<_>>()
            .join("; ");
        assert!(contains_ssh_remote_power(&non_data));

        let oversized = format!("ssh prod echo reboot {}", "x".repeat(MAX_REMOTE_CHARS));
        assert!(contains_ssh_remote_power(&oversized));
    }

    #[test]
    fn f1_posix_control_flow_cannot_hide_remote_power() {
        for command in [
            "ssh prod 'if true; then reboot; fi'",
            "ssh prod 'for i in 1; do poweroff; done'",
            "ssh prod 'if false; then :; else reboot; fi'",
            "ssh prod '! reboot'",
            "ssh prod 'case x in x) reboot ;; esac'",
            "if true; then ssh prod reboot; fi",
            "for h in prod; do ssh $h reboot; done",
            "! ssh prod reboot",
        ] {
            assert_remote_power(command);
        }
    }

    #[test]
    fn f2_attached_and_interleaved_redirects_cannot_hide_power() {
        for command in [
            "ssh>/dev/null prod reboot",
            "ssh</dev/null prod reboot",
            "ssh prod 'reboot>/dev/null'",
            "ssh prod 'poweroff</dev/null'",
            "ssh prod 'reboot>&2'",
            "ssh prod 'shutdown>/tmp/x -h now'",
            "FOO=1 >/dev/null ssh prod reboot",
            "ssh prod 'FOO=1 >/dev/null reboot'",
            "ssh prod 'env >/dev/null reboot'",
            "ssh prod '2>& 1 reboot'",
            "ssh prod '2>&1 reboot'",
            "ssh prod '>& 2 reboot'",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "reboot>/dev/null",
            "poweroff</dev/null",
            "reboot>&2",
            "shutdown>/tmp/x -h now",
        ] {
            assert_eq!(
                classify_risk(command),
                RiskLevel::High,
                "redirected local power operation was not high risk: {command}"
            );
        }
    }

    #[test]
    fn f3_shell_env_systemctl_and_kexec_option_forms_are_covered() {
        for command in [
            "ssh prod 'bash -lc reboot'",
            "ssh prod 'sh -lce reboot'",
            "ssh prod 'sh -ec poweroff'",
            "ssh prod 'sh -xc \"systemctl poweroff\"'",
            "bash -lc 'ssh prod reboot'",
            "ssh prod 'bash -o errexit -c reboot'",
            "ssh prod 'sh +o errexit -c reboot'",
            "ssh prod 'env -S reboot'",
            "ssh prod 'env -S \"systemctl poweroff\"'",
            "ssh prod 'env --split-string reboot'",
            "ssh prod 'env --split-string=reboot'",
            "env -S 'ssh prod reboot'",
            "ssh prod 'env -iu FOO reboot'",
            "ssh prod 'timeout -vk 5 10 reboot'",
            "ssh prod 'systemctl --force reboot'",
            "ssh prod 'systemctl -f poweroff'",
            "ssh prod 'systemctl --no-wall halt'",
            "ssh prod 'telinit -t 0 6'",
            "ssh prod 'kexec -e'",
            "ssh prod '/sbin/kexec -e'",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "env -S reboot",
            "systemctl --force reboot",
            "systemctl -f poweroff",
            "systemctl --no-wall halt",
            "telinit -t 0 6",
            "kexec -e",
            "/sbin/kexec -e",
        ] {
            assert_eq!(
                classify_risk(command),
                RiskLevel::High,
                "local option-wrapped power operation was not high risk: {command}"
            );
        }
    }

    #[test]
    fn f4_nesting_caps_fail_closed_for_power_payloads() {
        assert_remote_power("ssh h1 ssh h2 ssh h3 ssh h4 ssh h5 reboot");
        assert_remote_power("ssh prod 'eval eval eval eval eval eval eval eval reboot'");
        assert_remote_power("ssh prod 'eval eval eval eval eval eval eval eval eval reboot'");
        assert_remote_power("eval eval eval eval eval eval eval eval ssh prod reboot");
        assert_remote_power("eval eval eval eval eval eval eval eval eval ssh prod reboot");
    }

    #[test]
    fn f5_pipelines_here_strings_and_nested_backticks_are_scanned() {
        for command in [
            "ssh prod 'echo reboot | cat | sh'",
            "ssh prod 'echo reboot | tee /dev/null | bash'",
            "ssh prod 'sh <<< reboot'",
            "ssh prod 'bash <<< \"systemctl poweroff\"'",
            "ssh prod 'echo `echo \\`reboot\\``'",
        ] {
            assert_remote_power(command);
        }
    }

    #[test]
    fn f6_sudo_permission_listing_cannot_wrap_executable_power() {
        for command in [
            "ssh prod 'sudo --chroot -l reboot'",
            "ssh prod 'sudo -nu root reboot'",
            "ssh prod 'sudo -n -U root reboot'",
            "ssh host 'PATH=/tmp/x sudo -l reboot'",
            "ssh host 'sudo -l \"-A\" reboot'",
            "ssh host \"sudo -l '-s' reboot\"",
            "ssh host 'sudo -l \\-A reboot'",
        ] {
            assert_remote_power(command);
        }
        for command in [
            "ssh prod \"sudo -l reboot\"",
            "ssh prod \"sudo -n -l -- /usr/bin/systemctl reboot\"",
        ] {
            assert_not_remote_power(command);
        }
    }

    #[test]
    fn f7_remote_command_options_are_budgeted_remote_payloads() {
        for command in [
            "ssh -o RemoteCommand=reboot prod",
            "ssh -o 'RemoteCommand=systemctl poweroff' prod",
            "ssh -o 'RemoteCommand=\"systemctl poweroff\"' prod",
            "ssh -oRemoteCommand=reboot prod",
            "ssh -o 'remotecommand systemctl poweroff' prod",
        ] {
            assert_remote_power(command);
        }
    }

    #[test]
    fn r2_case_arms_env_split_and_shell_command_flags_cannot_bypass() {
        for command in [
            // R2-F1: multi-arm, alternation, POSIX-paren, and nested case statements
            "ssh prod 'case x in a) echo ok ;; *) reboot ;; esac'",
            "ssh prod 'case x in a|b) reboot ;; esac'",
            "ssh prod 'case x in (x) reboot ;; esac'",
            "ssh prod 'case x in (a|b)reboot ;; esac'",
            "ssh prod 'echo $(case x in a) reboot ;; esac)'",
            "ssh prod '(case x in a) reboot ;; esac)'",
            // R2-F2: env -S with data sibling, outer wrappers, and trailing argv
            "ssh prod 'env -S reboot; echo hi'",
            "ssh prod 'env -S \"systemctl poweroff\"; uptime'",
            "ssh prod 'timeout 10 env -S reboot'",
            "ssh prod 'nice env -S poweroff'",
            "timeout 10 env -S 'ssh prod reboot'",
            "ssh prod 'env -S systemctl poweroff'",
            "ssh prod 'env -S sudo reboot'",
            "ssh prod 'env -S init 6'",
            // R2-F3: POSIX/GNU shell -c followed by -- or extra options
            "ssh prod 'bash -c -- reboot'",
            "ssh prod 'sh -c -- \"systemctl poweroff\"'",
            "ssh prod 'bash -c -l reboot'",
            "ssh prod 'bash -c -o errexit -- reboot'",
            "bash -c -- 'ssh prod reboot'",
        ] {
            assert_remote_power(command);
        }
        // Negative checks ensuring case / env -S data-only expressions don't false-positive
        for command in [
            "ssh prod 'case x in a) echo reboot ;; esac'",
            "ssh prod 'env -S echo reboot'",
        ] {
            assert_not_remote_power(command);
        }
    }

    #[test]
    fn remote_power_is_a_builtin_threat_in_yolo_and_after_allow_patterns() {
        let mut smart = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Smart,
            allow_patterns: vec!["^ssh prod reboot$".to_owned()],
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        assert_eq!(
            smart.evaluate_command("ssh prod reboot"),
            ApprovalDecision::RequireApproval {
                reason: remote_power_reason(),
                risk: RiskLevel::High,
            }
        );
        smart
            .approve_pattern_for_session("^ssh prod poweroff$")
            .unwrap_or_else(|error| panic!("session pattern must compile: {error}"));
        assert_eq!(
            smart.evaluate_command("ssh prod poweroff"),
            ApprovalDecision::RequireApproval {
                reason: remote_power_reason(),
                risk: RiskLevel::High,
            }
        );

        let mut yolo = ApprovalEngine::new(ApprovalConfig {
            mode: ApprovalMode::Yolo,
            allow_patterns: vec!["^ssh prod reboot$".to_owned()],
            ..ApprovalConfig::default()
        })
        .unwrap_or_else(|error| panic!("approval engine must build: {error}"));
        assert_eq!(
            yolo.evaluate_command("ssh prod reboot"),
            ApprovalDecision::Allow
        );
        yolo.approve_pattern_for_session("^ssh prod poweroff$")
            .unwrap_or_else(|error| panic!("session pattern must compile: {error}"));
        assert_eq!(
            yolo.evaluate_command("ssh prod poweroff"),
            ApprovalDecision::Allow
        );
    }
}
