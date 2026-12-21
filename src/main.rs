//! Unified command-line entry point for the Hermes agent runtime.

#![forbid(unsafe_code)]

mod app;
mod commands;
mod commands_extra;
mod doctor;
mod driver;
mod output;

#[cfg(test)]
mod cli_contract_tests;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{ArgAction, CommandFactory, Parser, Subcommand, ValueEnum};
use hermes_core::{ApprovalMode, HermesError, SecretScope, ThemeName};
use serde_json::json;
use tracing_subscriber::EnvFilter;

/// Hermes command-line arguments.
#[derive(Debug, Parser)]
#[command(
    name = "hermes",
    version,
    about = "Hermes Agent runtime, gateway, and terminal UI",
    propagate_version = true
)]
pub(crate) struct Cli {
    /// Override the Hermes home root.
    #[arg(long, env = "HERMES_HOME", global = true, value_name = "PATH")]
    pub(crate) home: Option<PathBuf>,

    /// Select a profile below the Hermes home root.
    #[arg(
        long,
        env = "HERMES_PROFILE",
        default_value = "default",
        global = true,
        value_name = "NAME"
    )]
    pub(crate) profile: String,

    /// Override the configured language model for this invocation.
    #[arg(long, global = true, value_name = "MODEL")]
    pub(crate) model: Option<String>,

    /// Override the configured provider, or filter `model list` results.
    #[arg(long, global = true, value_name = "PROVIDER")]
    pub(crate) provider: Option<String>,

    /// Override the TUI color theme.
    #[arg(long, global = true, value_parser = parse_theme, value_name = "THEME")]
    pub(crate) theme: Option<ThemeName>,

    /// Disable ANSI colors and chromatic TUI palettes (also respects `NO_COLOR`).
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub(crate) no_color: bool,

    /// Emit structured JSON where the selected command supports it.
    #[arg(long, action = ArgAction::SetTrue, global = true)]
    pub(crate) json: bool,

    /// Run one headless prompt, or provide the prompt for `cron add`.
    #[arg(short = 'p', long, global = true, value_name = "TEXT")]
    pub(crate) prompt: Option<String>,

    /// Override the tool approval policy for this invocation.
    #[arg(long, global = true, value_enum, value_name = "MODE")]
    pub(crate) approval: Option<ApprovalArgument>,

    /// Command to execute instead of the default chat interface.
    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

impl Cli {
    /// Return whether color output is disabled via `--no-color` or a non-empty `NO_COLOR` env var.
    pub(crate) fn effective_no_color(&self) -> bool {
        self.no_color || std::env::var_os("NO_COLOR").is_some_and(|value| !value.is_empty())
    }
}

/// Build a deterministic read-only inventory of declared command paths.
///
/// Keys are parent command paths rooted at `hermes` (for example
/// `hermes auth`); values are the sorted canonical child command names.
/// Option argument metadata is intentionally excluded from the inventory.
#[allow(dead_code)]
pub fn cli_command_tree() -> BTreeMap<String, Vec<String>> {
    fn visit(command: &clap::Command, path: &str, tree: &mut BTreeMap<String, Vec<String>>) {
        let mut children: Vec<String> = command
            .get_subcommands()
            .filter(|subcommand| subcommand.get_name() != "help")
            .map(|subcommand| subcommand.get_name().to_owned())
            .collect();
        children.sort_unstable();
        children.dedup();
        if !children.is_empty() {
            tree.insert(path.to_owned(), children);
        }
        for subcommand in command
            .get_subcommands()
            .filter(|subcommand| subcommand.get_name() != "help")
        {
            let child_path = format!("{path} {}", subcommand.get_name());
            visit(subcommand, &child_path, tree);
        }
    }

    let mut tree = BTreeMap::new();
    visit(&Cli::command(), "hermes", &mut tree);
    tree
}

/// Top-level Hermes commands.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Resume or create an interactive or single-turn chat session.
    Chat(ChatArguments),
    /// Inspect and select language models.
    #[command(subcommand)]
    Model(ModelCommand),
    /// Inspect the native tool registry.
    #[command(subcommand)]
    Tools(ToolsCommand),
    /// Read and atomically mutate profile configuration.
    #[command(subcommand)]
    Config(ConfigCommand),
    /// Inspect configured local profiles without reading secrets.
    #[command(subcommand)]
    Profile(ProfileCommand),
    /// Inspect and revoke durable gateway pairing allowlist entries.
    #[command(subcommand)]
    Pairing(PairingCommand),
    /// Manage persisted chat sessions and backups.
    #[command(subcommand)]
    Sessions(SessionsCommand),
    /// Inspect and roll back shadow-git workspace checkpoints.
    #[command(subcommand)]
    Checkpoints(CheckpointsCommand),
    /// Show a concise, secret-free summary of installed tool interceptors.
    Hooks,
    /// Discover and manage reusable skills.
    #[command(subcommand)]
    Skills(SkillsCommand),
    /// Manage durable profile memory.
    #[command(subcommand)]
    Memory(MemoryCommand),
    /// Manage and preview scheduled jobs.
    #[command(subcommand)]
    Cron(CronCommand),
    /// Run or query the network gateway.
    #[command(subcommand)]
    Gateway(GatewayCommand),
    /// Serve Agent Client Protocol JSON-RPC 2.0 over stdio.
    Acp,
    /// List configured Model Context Protocol servers.
    #[command(subcommand)]
    Mcp(McpCommand),
    /// Manage OAuth 2.0 PKCE authorization and stored provider tokens.
    #[command(subcommand)]
    Auth(AuthCommand),
    /// Manage local capability-guarded plugins.
    #[command(subcommand)]
    Plugins(PluginsCommand),
    /// Manage persistent profile Kanban cards.
    #[command(subcommand)]
    Kanban(KanbanCommand),
    /// Manage isolated Git worktrees.
    #[command(subcommand)]
    Worktree(WorktreeCommand),
    /// Inspect and execute JSONL evaluation suites.
    #[command(subcommand)]
    Eval(EvalCommand),
    /// Check for release updates verified by SHA-256, with downgrade protection
    #[command(subcommand)]
    Update(UpdateCommand),
    /// Inspect voice/media runtime readiness and streaming TTS chunking.
    #[command(subcommand)]
    Voice(VoiceCommand),
    /// Inspect and serve the React 19 web dashboard.
    #[command(subcommand)]
    Web(WebCommand),
    /// Import instructions, memory, skills, and MCP configuration from another agent home.
    Import(ImportArguments),
    /// Check the health of the active profile without exposing secrets.
    Doctor,
    /// Show a concise, secret-free summary of the active profile.
    Status,
    /// Create and verify secret-free profile backup bundles.
    #[command(subcommand)]
    Backup(BackupCommand),
    /// Initialize the profile layout, default configuration, and database.
    Setup,
    /// List, select, and preview TUI themes.
    #[command(subcommand)]
    Theme(ThemeCommand),
    /// Print binary, workspace crate, and toolchain metadata.
    Version,
}

/// Arguments for the `chat` command.
#[derive(Debug, clap::Args)]
pub(crate) struct ChatArguments {
    /// Resume this session ID, creating it when absent.
    #[arg(long, value_name = "ID")]
    pub(crate) session: Option<String>,

    /// Title assigned to a newly created session.
    #[arg(long, value_name = "TITLE")]
    pub(crate) title: Option<String>,

    /// Headless one-shot query alias for the global `--prompt` option.
    #[arg(short = 'q', long, value_name = "TEXT", conflicts_with = "prompt")]
    pub(crate) query: Option<String>,
}

/// Arguments for the `import` command.
///
/// Every flag defaults to the safe choice: the command plans a dry run, blocks
/// secret-bearing files, and never replaces existing targets unless asked.
#[derive(Debug, clap::Args)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct ImportArguments {
    /// External agent home format to read.
    #[arg(long, value_enum, value_name = "SOURCE")]
    pub(crate) from: ImportSourceArg,

    /// Path to the source agent home directory.
    #[arg(value_name = "SOURCE_DIR")]
    pub(crate) source_dir: PathBuf,

    /// Write the import; without this flag the command only prints the plan.
    #[arg(long)]
    pub(crate) apply: bool,

    /// Scrub detected secrets and import scrubbed copies instead of blocking their files.
    #[arg(long)]
    pub(crate) redact_secrets: bool,

    /// Replace target files that already exist.
    #[arg(long)]
    pub(crate) overwrite: bool,

    /// Emit a structured JSON summary.
    ///
    /// The root `--json` flag is global and therefore already selects JSON output
    /// for this subcommand; this field mirrors it for direct construction.
    #[arg(skip)]
    pub(crate) json: bool,
}

/// External agent home formats accepted by `hermes import --from`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ImportSourceArg {
    /// A Hermes profile home.
    Hermes,
    /// A Claude Code home or project directory.
    #[value(name = "claude-code")]
    ClaudeCode,
    /// An OpenAI Codex home or project directory.
    Codex,
    /// A Cursor home or project directory.
    Cursor,
    /// An OpenClaw home.
    #[value(name = "openclaw")]
    OpenClaw,
}

impl ImportSourceArg {
    /// Convert into the ecosystem import source.
    pub(crate) const fn as_ecosystem(self) -> hermes_ecosystem::ImportSource {
        match self {
            Self::Hermes => hermes_ecosystem::ImportSource::HermesHome,
            Self::ClaudeCode => hermes_ecosystem::ImportSource::ClaudeCode,
            Self::Codex => hermes_ecosystem::ImportSource::Codex,
            Self::Cursor => hermes_ecosystem::ImportSource::Cursor,
            Self::OpenClaw => hermes_ecosystem::ImportSource::OpenClaw,
        }
    }
}

/// Model inspection and selection commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ModelCommand {
    /// List catalog models, optionally using global `--provider` as a filter.
    List,
    /// Set the default model in `config.yaml`.
    Set {
        /// Catalog or provider-specific model identifier.
        model: String,
    },
    /// Show metadata for one model.
    Info {
        /// Catalog model identifier.
        model: String,
    },
}

/// Native registry commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ToolsCommand {
    /// List registered native tools and their toolsets.
    List,
}

/// Configuration commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ConfigCommand {
    /// Print the complete redacted configuration.
    Show,
    /// Read one dot-separated configuration path.
    Get {
        /// Dot-separated key path.
        dot_path: String,
    },
    /// Set one dot-separated path and save atomically.
    Set {
        /// Dot-separated key path.
        dot_path: String,
        /// Scalar or JSON value.
        value: String,
    },
    /// Print the active profile's `config.yaml` path.
    Path,
}

/// Local profile inspection commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ProfileCommand {
    /// List known local profiles and mark the active profile.
    List,
    /// Print the active profile name.
    Current,
    /// Show secret-free metadata for the active or named profile.
    Show {
        /// Optional profile name (defaults to the active profile).
        name: Option<String>,
    },
}

/// Durable gateway pairing allowlist commands.
#[derive(Debug, Subcommand)]
pub(crate) enum PairingCommand {
    /// List durable `gateway.allow_from` sender entries (pending codes are in-memory only).
    List {
        /// Filter entries to a single platform name (e.g. `telegram`, `webhook`).
        #[arg(long, value_name = "PLATFORM")]
        platform: Option<String>,
    },
    /// Remove a `platform:sender_id` entry from durable `gateway.allow_from` in `config.yaml`.
    Revoke {
        /// Platform name (e.g. `telegram`, `webhook`).
        platform: String,
        /// Platform-scoped sender identifier.
        sender_id: String,
    },
}

/// Secret-free profile backup bundle commands.
///
/// Backups never include `.env`, private keys, or `state.db`.
#[derive(Debug, Subcommand)]
pub(crate) enum BackupCommand {
    /// Create a SHA-256-verified JSON backup bundle without `.env` or `state.db`.
    Create {
        /// Destination file path written atomically with owner-only permissions.
        #[arg(long, value_name = "PATH")]
        output: PathBuf,
    },
    /// Verify schema, allowlist, sizes, and SHA-256 digests of a backup bundle.
    Verify {
        /// Path to the JSON backup bundle to verify.
        path: PathBuf,
    },
}

/// Persisted session commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SessionsCommand {
    /// List most recently updated sessions.
    List {
        /// Maximum number of sessions to return.
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Search persisted transcripts.
    Search {
        /// Full-text search query.
        query: String,
    },
    /// Show one session and its transcript.
    Show {
        /// Session identifier.
        id: String,
    },
    /// Rename a session.
    Rename {
        /// Session identifier.
        id: String,
        /// New human-readable title.
        title: String,
    },
    /// Delete a session and its transcript.
    Delete {
        /// Session identifier.
        id: String,
    },
    /// Fork a session and its transcript into a new root session.
    Fork {
        /// Source session identifier.
        id: String,
        /// Optional title override for the forked session.
        #[arg(long, value_name = "TITLE")]
        title: Option<String>,
    },
    /// Export a redacted session transcript as JSON or Markdown.
    Export {
        /// Session identifier.
        id: String,
        /// Output serialization format.
        #[arg(long, value_enum, default_value_t = SessionExportFormat::Json)]
        format: SessionExportFormat,
        /// Optional destination file path (writes to stdout when omitted).
        #[arg(long, value_name = "PATH")]
        output: Option<PathBuf>,
    },
    /// Compact a persisted session transcript to reclaim context window space.
    Compress {
        /// Session identifier.
        id: String,
    },
    /// Write a consistent SQLite backup to a destination path.
    Backup {
        /// Destination file path.
        dest: PathBuf,
    },
}

/// Workspace checkpoint commands.
#[derive(Debug, Subcommand)]
pub(crate) enum CheckpointsCommand {
    /// List workspace checkpoints recorded for a session.
    List {
        /// Session identifier.
        session_id: String,
    },
    /// Roll back the current workspace to a prior checkpoint (latest when omitted).
    Rollback {
        /// Session identifier.
        session_id: String,
        /// Optional checkpoint identifier; defaults to the latest checkpoint for the session.
        checkpoint_id: Option<String>,
    },
}

/// Skill lifecycle commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SkillsCommand {
    /// List discovered skills.
    List,
    /// Search skill names, descriptions, tags, and triggers.
    Search {
        /// Case-insensitive search query.
        query: String,
    },
    /// Show one skill and its full body.
    Show {
        /// Skill name.
        name: String,
    },
    /// Create a user skill.
    Create {
        /// Skill name.
        name: String,
        /// Human-readable description.
        #[arg(long)]
        description: String,
        /// Markdown skill body.
        #[arg(long)]
        body: String,
    },
    /// Remove a user skill.
    Remove {
        /// Skill name.
        name: String,
    },
    /// Search, audit, and install skills from the remote Skills Hub.
    #[command(subcommand)]
    Hub(SkillsHubCommand),
}

/// Remote Skills Hub commands.
#[derive(Debug, Subcommand)]
pub(crate) enum SkillsHubCommand {
    /// Search remote Skills Hub indices.
    Search {
        /// Case-insensitive search query.
        query: String,
        /// Restrict results to one upstream Skills Hub source.
        #[arg(long, value_enum)]
        source: Option<SkillHubSourceArgument>,
        /// Register the index URL for the selected source.
        #[arg(long, value_name = "URL", requires = "source")]
        index_url: Option<String>,
    },
    /// Run the static security scanner over a local skill file or directory.
    Audit {
        /// Path to a `SKILL.md` file or skill directory.
        path: PathBuf,
    },
    /// Download, verify, audit, and atomically install a skill from the Skills Hub.
    Install {
        /// Exact skill slug to install.
        name: String,
        /// Restrict lookup to one upstream Skills Hub source.
        #[arg(long, value_enum)]
        source: Option<SkillHubSourceArgument>,
        /// Register the index URL for the selected source.
        #[arg(long, value_name = "URL", requires = "source")]
        index_url: Option<String>,
        /// Replace an existing skill or reinstall a tracked skill (never overrides a dangerous audit verdict).
        #[arg(long)]
        force: bool,
    },
}

/// CLI selector for remote Skills Hub sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SkillHubSourceArgument {
    /// Official curated Hermes registry.
    Official,
    /// GitHub community registry.
    #[value(name = "github")]
    GitHub,
    /// ClawHub ecosystem registry.
    #[value(name = "clawhub")]
    ClawHub,
    /// SkillsSh public index.
    #[value(name = "skillssh")]
    SkillsSh,
}

impl SkillHubSourceArgument {
    /// Convert into the ecosystem source enum.
    pub(crate) const fn as_ecosystem(self) -> hermes_ecosystem::SkillHubSource {
        match self {
            Self::Official => hermes_ecosystem::SkillHubSource::Official,
            Self::GitHub => hermes_ecosystem::SkillHubSource::GitHub,
            Self::ClawHub => hermes_ecosystem::SkillHubSource::ClawHub,
            Self::SkillsSh => hermes_ecosystem::SkillHubSource::SkillsSh,
        }
    }
}

/// Durable memory commands.
#[derive(Debug, Subcommand)]
pub(crate) enum MemoryCommand {
    /// List memories, optionally filtered by scope.
    List {
        /// Restrict results to one scope.
        #[arg(long, value_enum)]
        scope: Option<MemoryScopeArgument>,
    },
    /// Insert or replace a memory entry.
    Set {
        /// Memory visibility scope.
        #[arg(value_enum)]
        scope: MemoryScopeArgument,
        /// Scope-unique key.
        key: String,
        /// Memory body.
        content: String,
    },
    /// Delete a memory entry.
    Delete {
        /// Memory visibility scope.
        #[arg(value_enum)]
        scope: MemoryScopeArgument,
        /// Scope-unique key.
        key: String,
    },
    /// Search keys, content, and tags.
    Search {
        /// Case-insensitive search query.
        query: String,
    },
}

/// Scheduled job commands.
#[derive(Debug, Subcommand)]
pub(crate) enum CronCommand {
    /// List enabled and paused jobs.
    List,
    /// Create a scheduled job; global `--prompt` supplies its prompt.
    Add {
        /// Human-readable job name.
        name: String,
        /// Five-field expression, macro, or friendly schedule phrase.
        #[arg(long)]
        schedule: String,
    },
    /// Pause a job.
    Pause {
        /// Job identifier.
        id: String,
    },
    /// Resume a paused job.
    Resume {
        /// Job identifier.
        id: String,
    },
    /// Delete a job and its run history.
    Delete {
        /// Job identifier.
        id: String,
    },
    /// Execute a scheduled job immediately and record its run result.
    Run {
        /// Job identifier.
        id: String,
    },
    /// List recent runs for one job.
    Runs {
        /// Job identifier.
        id: String,
    },
    /// Preview upcoming UTC occurrences.
    Preview {
        /// Five-field expression, macro, or friendly schedule phrase.
        expression: String,
        /// Number of occurrences to preview.
        #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u16).range(1..=100))]
        count: u16,
    },
}

/// Network gateway commands.
#[derive(Debug, Subcommand)]
pub(crate) enum GatewayCommand {
    /// Serve HTTP and WebSocket APIs until interrupted.
    Serve {
        /// Override the configured bind address.
        #[arg(long, value_name = "ADDR")]
        bind: Option<String>,
        /// Override the configured TCP port.
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
        port: Option<u16>,
        /// Optional built React 19 dashboard directory to serve as SPA fallback.
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        web_dist_dir: Option<PathBuf>,
    },
    /// Query the configured gateway's `/healthz` endpoint.
    Health,
    /// List supported chat platforms, pairing status, and delivery ledger telemetry.
    Platforms,
}

/// Model Context Protocol commands.
#[derive(Debug, Subcommand)]
pub(crate) enum McpCommand {
    /// List configured servers without exposing arguments or credentials.
    List,
    /// Add or overwrite a configured MCP server entry in `config.yaml`.
    Add(Box<McpAddArguments>),
    /// Remove a configured MCP server entry from `config.yaml`.
    Remove {
        /// Configured MCP server name.
        name: String,
    },
    /// Pin a tool's expected SHA-256 descriptor digest on a configured MCP server.
    Pin {
        /// Configured MCP server name.
        name: String,
        /// Remote tool name to pin.
        tool: String,
        /// 64-character SHA-256 hex digest (optional `sha256:` prefix).
        sha256: String,
    },
    /// Remove a pinned SHA-256 tool digest from a configured MCP server.
    Unpin {
        /// Configured MCP server name.
        name: String,
        /// Remote tool name to unpin.
        tool: String,
    },
}

/// Arguments for the `mcp add` command.
#[derive(Debug, clap::Args)]
#[allow(clippy::struct_excessive_bools)]
pub(crate) struct McpAddArguments {
    /// Unique MCP server name.
    pub(crate) name: String,
    /// Transport protocol (`stdio`, `http`, `https`, or `sse`).
    #[arg(long, default_value = "stdio", value_name = "TRANSPORT")]
    pub(crate) transport: String,
    /// Command binary for `stdio` transport (forbidden for HTTP transports).
    #[arg(long, value_name = "BIN")]
    pub(crate) command: Option<String>,
    /// Repeatable argument for `stdio` transport (forbidden for HTTP transports).
    #[arg(long = "arg", value_name = "ARG", allow_hyphen_values = true)]
    pub(crate) args: Vec<String>,
    /// Endpoint URL for `http`, `https`, or `sse` transport (forbidden for `stdio`).
    #[arg(long, value_name = "URL")]
    pub(crate) url: Option<String>,
    /// Environment key whose scoped secret supplies the bearer token or stdio credential.
    #[arg(long, value_name = "ENV_KEY")]
    pub(crate) bearer_token_env: Option<String>,
    /// Allow trusted private or loopback endpoints (required for loopback `http://`).
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) allow_private: bool,
    /// Require every discovered tool to have a preconfigured SHA-256 pin.
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) require_pinned_tools: bool,
    /// Store the server as disabled (`enabled = false`).
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) disabled: bool,
    /// Replace an existing MCP server with the same name.
    #[arg(long, action = ArgAction::SetTrue)]
    pub(crate) overwrite: bool,
}

/// OAuth 2.0 authentication commands.
#[derive(Debug, Subcommand)]
pub(crate) enum AuthCommand {
    /// Build an SSRF-validated PKCE S256 authorization URL and CSRF state token.
    PkceUrl {
        /// Logical provider name (e.g. `github`, `openai`).
        provider: String,
        /// Provider OAuth authorization endpoint URL.
        #[arg(long, value_name = "URL")]
        authorize_url: String,
        /// Provider OAuth token endpoint URL.
        #[arg(long, value_name = "URL")]
        token_url: String,
        /// Public OAuth client identifier.
        #[arg(long, value_name = "ID")]
        client_id: String,
        /// Optional OAuth redirect URI.
        #[arg(long, value_name = "URL")]
        redirect_uri: Option<String>,
        /// Optional requested OAuth scopes (repeatable).
        #[arg(long = "scope", value_name = "SCOPE")]
        scopes: Vec<String>,
    },
    /// Show persisted OAuth token metadata without exposing secrets.
    Status {
        /// Optional logical provider name to inspect.
        provider: Option<String>,
    },
    /// Remove persisted OAuth tokens for a provider from the active profile.
    Logout {
        /// Logical provider name to clear.
        provider: String,
    },
}

/// Local plugin lifecycle commands.
#[derive(Debug, Subcommand)]
pub(crate) enum PluginsCommand {
    /// List installed plugins tracked in `plugins.lock.json`.
    List,
    /// Install a plugin from a local directory after manifest and SHA-256 verification.
    Install {
        /// Source plugin directory containing `plugin.json` or `plugin.yaml`.
        path: PathBuf,
    },
    /// Re-verify an installed plugin against its manifest and lockfile digest.
    Verify {
        /// Installed plugin slug.
        name: String,
    },
    /// Re-verify and enable an installed plugin.
    Enable {
        /// Installed plugin slug.
        name: String,
    },
    /// Disable an installed plugin in `plugins.lock.json`.
    Disable {
        /// Installed plugin slug.
        name: String,
    },
    /// Remove an installed plugin from disk and `plugins.lock.json`.
    Uninstall {
        /// Installed plugin slug.
        name: String,
    },
}

/// Persistent Kanban board commands.
#[derive(Debug, Subcommand)]
pub(crate) enum KanbanCommand {
    /// List cards on the profile Kanban board.
    List {
        /// Optional column filter (`backlog`, `in_progress`, `review`, `done`).
        #[arg(long, value_name = "COLUMN")]
        column: Option<String>,
    },
    /// Create a new card on the profile Kanban board.
    Create {
        /// Card title.
        title: String,
        /// Detailed card description.
        #[arg(long, default_value = "")]
        description: String,
        /// Initial column (`backlog`, `in_progress`, `review`, `done`).
        #[arg(long, default_value = "backlog")]
        column: String,
        /// Priority tier (`low`, `medium`, `high`, `critical`).
        #[arg(long, default_value = "medium")]
        priority: String,
        /// Optional assignee handle.
        #[arg(long)]
        assignee: Option<String>,
        /// Optional categorization labels (repeatable).
        #[arg(long = "label", value_name = "LABEL")]
        labels: Vec<String>,
    },
    /// Move an existing card to another workflow column.
    Move {
        /// Card UUID.
        id: String,
        /// Target column (`backlog`, `in_progress`, `review`, `done`).
        column: String,
    },
    /// Delete a card by ID.
    Delete {
        /// Card UUID.
        id: String,
    },
}

/// Isolated Git worktree commands.
#[derive(Debug, Subcommand)]
pub(crate) enum WorktreeCommand {
    /// List Git worktrees enriched with Hermes registry metadata.
    List {
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Create an isolated Git worktree on a new branch.
    Create {
        /// Logical worktree identifier.
        name: String,
        /// New branch name (defaults to `name`).
        #[arg(long, value_name = "BRANCH")]
        branch: Option<String>,
        /// Optional starting Git ref (defaults to `HEAD`).
        #[arg(long, value_name = "REF")]
        base: Option<String>,
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Remove an isolated Git worktree.
    Remove {
        /// Worktree identifier to remove.
        name: String,
        /// Pass `--force` to `git worktree remove`.
        #[arg(long, action = ArgAction::SetTrue)]
        force: bool,
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
    /// Prune stale worktree metadata and reconcile the registry.
    Prune {
        /// Optional Git repository root (defaults to the current workspace).
        #[arg(long, value_name = "PATH")]
        repo: Option<PathBuf>,
    },
}

/// Evaluation suite commands.
#[derive(Debug, Subcommand)]
pub(crate) enum EvalCommand {
    /// Load and execute a JSONL evaluation suite.
    Run {
        /// Path to the JSONL evaluation suite.
        suite: PathBuf,
        /// Maximum concurrent evaluation tasks.
        #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(usize))]
        concurrency: usize,
        /// Optional destination path for a JSON report.
        #[arg(long, value_name = "PATH")]
        out_json: Option<PathBuf>,
        /// Optional destination path for a JSONL report.
        #[arg(long, value_name = "PATH")]
        out_jsonl: Option<PathBuf>,
        /// Evaluate deterministically by echoing case prompts instead of calling a remote LLM.
        #[arg(long, action = ArgAction::SetTrue)]
        dry_run: bool,
    },
    /// Parse and inspect cases in a JSONL evaluation suite without executing them.
    Inspect {
        /// Path to the JSONL evaluation suite.
        suite: PathBuf,
    },
}

/// Self-update commands.
#[derive(Debug, Subcommand)]
pub(crate) enum UpdateCommand {
    /// Check a release manifest for available updates under strict SemVer downgrade protection.
    Check {
        /// Remote release manifest URL (SSRF-validated).
        #[arg(long, value_name = "URL")]
        manifest_url: Option<String>,
        /// Optional local release manifest JSON file to evaluate offline.
        #[arg(long, value_name = "PATH")]
        manifest_file: Option<PathBuf>,
        /// Explicitly allow evaluating release versions older than the current binary.
        #[arg(long, action = ArgAction::SetTrue)]
        allow_downgrade: bool,
        /// Trusted 64-character hex Ed25519 public key for release manifest signatures.
        #[arg(long, value_name = "HEX")]
        signing_key: Option<String>,
        /// Require a valid Ed25519 release manifest signature (the default).
        #[arg(long, action = ArgAction::SetTrue, conflicts_with = "allow_unsigned")]
        require_signature: bool,
        /// Explicitly allow unsigned release manifests without a trusted signing key.
        #[arg(long, action = ArgAction::SetTrue)]
        allow_unsigned: bool,
    },
}

/// Voice and speech runtime commands.
#[derive(Debug, Subcommand)]
pub(crate) enum VoiceCommand {
    /// Show voice mode defaults, audio formats, and provider key readiness.
    Status,
    /// Split text into sentence-aware streaming TTS chunks.
    Chunk {
        /// Input text to chunk for speech synthesis.
        text: String,
        /// Maximum characters per chunk.
        #[arg(long, default_value_t = hermes_media::DEFAULT_TTS_CHUNK_CHARS)]
        max_chars: usize,
    },
}

/// Web dashboard commands.
#[derive(Debug, Subcommand)]
pub(crate) enum WebCommand {
    /// Inspect React 19 dashboard build availability and gateway target settings.
    Status {
        /// Optional built dashboard directory override.
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        dist_dir: Option<PathBuf>,
    },
    /// Start `hermes-gateway` serving the React 19 web dashboard.
    Serve {
        /// Override the configured bind address.
        #[arg(long, value_name = "ADDR")]
        bind: Option<String>,
        /// Override the configured TCP port.
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..))]
        port: Option<u16>,
        /// Override the built dashboard directory (defaults to `web/dist` or `/usr/share/hermes/web`).
        #[arg(long, env = "HERMES_WEB_DIST_DIR", value_name = "DIR")]
        dist_dir: Option<PathBuf>,
    },
}

/// TUI theme commands.
#[derive(Debug, Subcommand)]
pub(crate) enum ThemeCommand {
    /// List all supported themes.
    List,
    /// Set the persisted theme.
    Set {
        /// Theme name or alias.
        #[arg(value_parser = parse_theme)]
        theme: ThemeName,
    },
    /// Preview the selected theme's semantic palette roles.
    Preview,
}

/// CLI representation of the core approval mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ApprovalArgument {
    /// Allow read-only operations automatically.
    Safe,
    /// Ask before elevated operations.
    Ask,
    /// Apply the balanced development policy.
    Smart,
    /// Disable interactive approval gating.
    Yolo,
}

impl ApprovalArgument {
    /// Convert into the workspace's persisted approval mode.
    pub(crate) const fn as_core(self) -> ApprovalMode {
        match self {
            Self::Safe => ApprovalMode::Safe,
            Self::Ask => ApprovalMode::Ask,
            Self::Smart => ApprovalMode::Smart,
            Self::Yolo => ApprovalMode::Yolo,
        }
    }
}

/// Output format supported by `hermes sessions export`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum SessionExportFormat {
    /// Structured redacted JSON payload.
    Json,
    /// Human-readable redacted Markdown transcript.
    Markdown,
}

/// CLI representation of a durable memory scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum MemoryScopeArgument {
    /// Agent working guidance.
    Agent,
    /// Durable user facts.
    User,
}

impl MemoryScopeArgument {
    /// Convert into the storage scope.
    pub(crate) const fn as_storage(self) -> hermes_storage::MemoryScope {
        match self {
            Self::Agent => hermes_storage::MemoryScope::Agent,
            Self::User => hermes_storage::MemoryScope::User,
        }
    }
}

/// Parse a supported theme identifier without panicking.
fn parse_theme(raw: &str) -> Result<ThemeName, String> {
    ThemeName::parse(raw)
        .ok_or_else(|| format!("unknown theme '{raw}'; expected dark, light, hc-dark, or hc-light"))
}

/// Install stderr logging before executing a parsed command.
fn init_tracing(no_color: bool) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(!no_color)
        .try_init();
}

/// Print a redacted terminal error in text or JSON form.
fn report_error(cli: &Cli, error: &HermesError) {
    let message = format_error_message(cli, error);
    if cli.json {
        eprintln!("{}", json!({ "error": message }));
    } else {
        eprintln!("hermes: {message}");
    }
}

/// Redact a fatal error's text with the profile's secret scope for display.
fn format_error_message(cli: &Cli, error: &HermesError) -> String {
    let scope = HermesHomeForError::resolve(cli)
        .and_then(|home| {
            let allow_env = home.profile() == hermes_core::DEFAULT_PROFILE;
            SecretScope::load(&home.env_file(), allow_env).ok()
        })
        .unwrap_or_else(SecretScope::in_memory);
    output::redact_display_text(&error.to_string(), &scope)
}

/// Small error-path helper that avoids exposing home-resolution failures.
struct HermesHomeForError;

impl HermesHomeForError {
    fn resolve(cli: &Cli) -> Option<hermes_core::HermesHome> {
        hermes_core::HermesHome::resolve(cli.home.as_deref(), Some(&cli.profile)).ok()
    }
}

/// Run the selected command and translate failures into a process exit code.
#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    init_tracing(cli.effective_no_color());
    tracing::debug!(
        has_subcommand = cli.command.is_some(),
        "dispatching Hermes command"
    );

    // Do NOT hold `stdout.lock()` across async subcommands (`acp` and interactive TUI
    // perform their own stdout I/O via Tokio/Crossterm and would otherwise deadlock).
    let mut output = io::stdout();
    match commands::execute(&cli, &mut output).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            report_error(&cli, &error);
            ExitCode::FAILURE
        }
    }
}
