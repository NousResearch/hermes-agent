//! Command dispatch for interactive chat, headless turns, and management surfaces.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use hermes_agent::{
    AIAgent, AllowAllApprovalHandler, ApprovalHandler, CheckpointInfo, CheckpointManager,
    DEFAULT_MAX_CHECKPOINTS, DenyAllApprovalHandler,
};
use hermes_core::{
    ApprovalMode, DEFAULT_PROFILE, GatewayConfig, HermesConfig, HermesError, HermesHome,
    HermesResult, McpServerConfig, Message, Role, SecretScope, SessionId, SessionMetadata,
    ThemeName, validate_profile_name,
};
use hermes_cron::{CronExpr, CronScheduler, JobExecutor, MissedRunPolicy, parse_schedule_input};
use hermes_gateway::telegram_media::DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES;
use hermes_gateway::{
    A2ARuntimeConfig, DEFAULT_MAX_SLACK_SEEN_ENVELOPES, GatewayApprovalBroker, GatewayState,
    HermesMediaVoiceTranscriber, OutboundMediaGuard, SessionTurnCoordinator, SlackActionHandler,
    SlackApprovalActionHandler, SlackClickerAllowlist, SlackSocketDispatcher, SlackSocketRunner,
    TelegramAdapter, TelegramMediaCache, TelegramPoller, TelegramPollerConfig, TurnControls,
    outbound_media_guard_for,
};
use hermes_media::OpenAiSttProvider;
use hermes_platforms::{SafeProfileExportFile, open_safe_profile_export_files};
use hermes_providers::{ModelCatalog, ModelInfo};
use hermes_security::{OutboundSafetyPolicy, PairingGate, Redactor, SsrfPolicy};
use hermes_skills::SkillFrontmatter;
use hermes_storage::{MemoryEntry, StateStore};
use hermes_tui::Palette;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::app::{
    AgentJobExecutor, AgentRuntime, Environment, build_full_native_registry, canonical_workspace,
    ensure_session, initial_tui_state, resolve_home, resolve_web_dist_dir, selected_theme,
};
use crate::driver::{AgentTuiDriver, InteractiveApprovalHandler};
use crate::output::{
    Printer, is_sensitive_key, redact_display_text, redact_url_userinfo, redact_value,
    redacted_config_value,
};
use crate::{
    BackupCommand, ChatArguments, CheckpointsCommand, Cli, Command, ConfigCommand, CronCommand,
    GatewayCommand, McpAddArguments, McpCommand, MemoryCommand, ModelCommand, PairingCommand,
    ProfileCommand, SessionExportFormat, SessionsCommand, SkillsCommand, ThemeCommand,
    ToolsCommand, commands_extra, doctor,
};

/// Maximum Unicode scalar values accepted for `sessions fork --title`.
const MAX_FORK_TITLE_CHARS: usize = 128;
/// Maximum transcript bytes fetched from SQLite by `sessions export`.
const MAX_SESSION_EXPORT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum messages fetched per `sessions export` query.
const MAX_SESSION_EXPORT_MESSAGES: usize = 10_000;
/// Maximum Unicode scalar values preserved in redacted CLI error messages.
const MAX_CLI_ERROR_CHARS: usize = 256;
/// Maximum byte length accepted for strict CLI identifiers (platforms, senders, MCP names/tools).
const MAX_CLI_IDENTIFIER_BYTES: usize = 128;
/// Maximum profile entries returned by `hermes profile list`.
const MAX_PROFILE_LIST_ENTRIES: usize = 1_000;
/// Maximum raw directory entries scanned by `hermes profile list`.
const MAX_PROFILE_SCAN_ENTRIES: usize = 10_000;
/// Maximum allowlisted pairing entries returned by `hermes pairing list`.
const MAX_PAIRING_LIST_ENTRIES: usize = 1_000;
/// Maximum configured MCP servers permitted when inserting via `hermes mcp add`.
const MAX_MCP_SERVERS: usize = 64;
/// Maximum command binary bytes accepted by `hermes mcp add --command`.
const MAX_MCP_COMMAND_BYTES: usize = 512;
/// Maximum arguments accepted by `hermes mcp add --arg`.
const MAX_MCP_ARGS: usize = 64;
/// Maximum byte length per argument accepted by `hermes mcp add --arg`.
const MAX_MCP_ARG_BYTES: usize = 1_024;
/// Maximum endpoint URL bytes accepted by `hermes mcp add --url`.
const MAX_MCP_URL_BYTES: usize = 2_048;
/// Maximum pinned tool digests per MCP server inserted via `hermes mcp pin`.
const MAX_MCP_SERVER_PINS: usize = 256;
/// Current schema version written and accepted by `hermes backup`.
const BACKUP_SCHEMA_VERSION: u32 = 1;
/// Maximum byte length accepted for each individual file inside a backup bundle (2 MiB).
const MAX_BACKUP_FILE_BYTES: usize = 2 * 1024 * 1024;
/// Maximum byte length accepted for a serialized JSON backup bundle (8 MiB).
const MAX_BACKUP_BUNDLE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum number of entries allowed in `BackupBundle::excluded_files`.
const MAX_BACKUP_EXCLUDED_FILES: usize = 16;
/// Exact, lexicographically sorted profile-root filenames eligible for backup.
///
/// Never includes `.env`, `.env.*`, private keys, `state.db`, `state.db-wal`, `state.db-shm`,
/// or subdirectories (`profiles/`, `trajectories/`, `checkpoints/`, `logs/`, `plugins/`).
/// `config.yaml` is parsed and secret-scanned before bundling, while `.env` is excluded.
const BACKUP_ALLOWED_FILES: &[&str] = &[
    "config.yaml",
    "delivery-ledger.json",
    "kanban.json",
    "skills.lock.json",
];
/// Sensitive or database files explicitly excluded from every backup bundle.
const BACKUP_EXCLUDED_FILES: &[&str] = &[".env", "state.db"];
/// Maximum YAML nesting depth accepted while scanning a backup `config.yaml`.
const MAX_BACKUP_YAML_DEPTH: usize = 64;
/// Maximum YAML values visited while scanning a backup `config.yaml`.
const MAX_BACKUP_YAML_NODES: usize = 100_000;

/// Execute parsed CLI arguments using `output` for all normal command output.
pub(crate) async fn execute(cli: &Cli, output: &mut dyn Write) -> HermesResult<()> {
    let mut printer = Printer::new(output, cli.json);
    match &cli.command {
        None => run_chat(cli, None, &mut printer).await,
        Some(Command::Chat(arguments)) => run_chat(cli, Some(arguments), &mut printer).await,
        Some(Command::Model(command)) => run_model(cli, command, &mut printer),
        Some(Command::Tools(command)) => run_tools(cli, command, &mut printer),
        Some(Command::Config(command)) => run_config(cli, command, &mut printer),
        Some(Command::Profile(command)) => run_profile(cli, command, &mut printer),
        Some(Command::Pairing(command)) => run_pairing(cli, command, &mut printer),
        Some(Command::Sessions(command)) => run_sessions(cli, command, &mut printer).await,
        Some(Command::Checkpoints(command)) => run_checkpoints(cli, command, &mut printer).await,
        Some(Command::Hooks) => run_hooks(cli, &mut printer),
        Some(Command::Skills(command)) => run_skills(cli, command, &mut printer).await,
        Some(Command::Memory(command)) => run_memory(cli, command, &mut printer),
        Some(Command::Cron(command)) => run_cron(cli, command, &mut printer).await,
        Some(Command::Gateway(command)) => run_gateway(cli, command, &mut printer).await,
        Some(Command::Acp) => run_acp(cli).await,
        Some(Command::Mcp(command)) => run_mcp(cli, command, &mut printer),
        Some(Command::Auth(command)) => commands_extra::run_auth(cli, command, &mut printer),
        Some(Command::Plugins(command)) => commands_extra::run_plugins(cli, command, &mut printer),
        Some(Command::Kanban(command)) => commands_extra::run_kanban(cli, command, &mut printer),
        Some(Command::Worktree(command)) => {
            commands_extra::run_worktree(cli, command, &mut printer).await
        }
        Some(Command::Eval(command)) => commands_extra::run_eval(cli, command, &mut printer).await,
        Some(Command::Update(command)) => {
            commands_extra::run_update(cli, command, &mut printer).await
        }
        Some(Command::Voice(command)) => commands_extra::run_voice(cli, command, &mut printer),
        Some(Command::Web(command)) => commands_extra::run_web(cli, command, &mut printer).await,
        Some(Command::Import(arguments)) => {
            commands_extra::handle_import(cli, arguments, &mut printer)
        }
        Some(Command::Doctor) => doctor::execute(cli, &mut printer),
        Some(Command::Status) => run_status(cli, &mut printer),
        Some(Command::Backup(command)) => run_backup(cli, command, &mut printer),
        Some(Command::Setup) => run_setup(cli, &mut printer),
        Some(Command::Theme(command)) => run_theme(cli, command, &mut printer),
        Some(Command::Version) => run_version(&mut printer),
    }
}

async fn run_chat(
    cli: &Cli,
    arguments: Option<&ChatArguments>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    // `clap` does not enforce `conflicts_with` on a subcommand argument when the
    // conflicting `global = true` option is parsed before the subcommand
    // (`hermes -p a chat -q b`), so re-check the combination here.
    if cli.prompt.is_some() && arguments.is_some_and(|args| args.query.is_some()) {
        return Err(HermesError::Validation(
            "cannot combine --prompt with chat -q/--query".to_owned(),
        ));
    }
    let environment = Environment::load(cli)?;
    let (session_id, title) = arguments.map_or((None, None), |arguments| {
        (arguments.session.as_deref(), arguments.title.as_deref())
    });
    let prompt = cli
        .prompt
        .as_deref()
        .or_else(|| arguments.and_then(|args| args.query.as_deref()));

    if let Some(prompt) = prompt {
        if prompt.trim().is_empty() {
            return Err(HermesError::Validation(
                "prompt must not be empty".to_owned(),
            ));
        }
        let runtime = environment.build_agent(cli).await?;
        let workspace_root = runtime.agent.agent_config().workspace_root.clone();
        let session = ensure_session(
            &runtime.agent,
            &runtime.store,
            session_id,
            title,
            "cli",
            &runtime.config,
            &workspace_root,
        )?;
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let outcome = runtime
            .agent
            .run_turn(&session.id, prompt, cancel_rx)
            .await?;
        if printer.json {
            let mut value = json!({
                "session_id": outcome.session_id,
                "response": outcome.final_response,
                "iterations": outcome.iterations,
                "usage": outcome.usage,
                "compressed": outcome.compressed,
            });
            redact_value(&mut value, &environment.secrets, None);
            printer.value(&value)
        } else {
            printer.text(&redact_display_text(
                &outcome.final_response,
                &environment.secrets,
            ))
        }
    } else {
        // Interactive turns broker approval prompts through the shared handler
        // so the TUI modal can answer them while the agent parks on the turn.
        let approval = Arc::new(InteractiveApprovalHandler::new(Arc::clone(
            &environment.secrets,
        )));
        let approval_handler: Arc<dyn hermes_agent::ApprovalHandler> =
            Arc::clone(&approval) as Arc<dyn hermes_agent::ApprovalHandler>;
        let runtime = environment
            .build_agent_with_approval(cli, approval_handler)
            .await?;
        let workspace_root = runtime.agent.agent_config().workspace_root.clone();
        let session = ensure_session(
            &runtime.agent,
            &runtime.store,
            session_id,
            title,
            "cli",
            &runtime.config,
            &workspace_root,
        )?;
        let state = initial_tui_state(
            &environment.home,
            &runtime.config,
            cli.effective_no_color(),
            &session,
            &runtime.store,
            environment.secrets.as_ref(),
        )?;
        let driver = Arc::new(AgentTuiDriver::new(
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.store),
            approval,
            Arc::clone(&environment.secrets),
            session.id,
        ));
        hermes_tui::run_interactive_tui(state, driver).await
    }
}

fn run_model(cli: &Cli, command: &ModelCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let catalog = ModelCatalog::default();
    match command {
        ModelCommand::List => {
            let models: Vec<Value> = catalog
                .list(cli.provider.as_deref())
                .into_iter()
                .map(model_value)
                .collect();
            if printer.json {
                printer.value(&json!({ "count": models.len(), "models": models }))
            } else if models.is_empty() {
                printer.line("No catalog models match the selected provider.")
            } else {
                for model in &catalog.list(cli.provider.as_deref()) {
                    printer.line(&format!(
                        "{:<32} {:<12} {:>9} ctx  {}",
                        model.id, model.provider, model.context_window, model.display_name
                    ))?;
                }
                Ok(())
            }
        }
        ModelCommand::Info { model } => {
            let info = catalog.lookup(model).ok_or_else(|| {
                HermesError::NotFound(format!("model '{model}' is not in the catalog"))
            })?;
            let value = model_value(info);
            if printer.json {
                printer.value(&value)
            } else {
                print_model_info(info, printer)
            }
        }
        ModelCommand::Set { model } => {
            let environment = Environment::load(cli)?;
            let known = catalog.lookup(model);
            let mut config = environment.config.clone();
            if let Some(info) = known {
                config.provider = cli
                    .provider
                    .clone()
                    .unwrap_or_else(|| info.provider.clone());
            } else if let Some(provider) = &cli.provider {
                config.provider.clone_from(provider);
            }
            config.model.clone_from(model);
            environment.save_config(&config)?;
            let value = json!({
                "updated": true,
                "model": config.model,
                "provider": config.provider,
                "catalog_model": known.is_some(),
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Default model set to {} (provider {}).",
                    config.model, config.provider
                ))
            }
        }
    }
}

fn model_value(model: &ModelInfo) -> Value {
    json!({
        "id": model.id,
        "provider": model.provider,
        "display_name": model.display_name,
        "context_window": model.context_window,
        "max_output_tokens": model.max_output_tokens,
        "supports_tools": model.supports_tools,
        "supports_reasoning": model.supports_reasoning,
        "input_cost_per_mtok": model.input_cost_per_mtok,
        "output_cost_per_mtok": model.output_cost_per_mtok,
    })
}

fn print_model_info(model: &ModelInfo, printer: &mut Printer<'_>) -> HermesResult<()> {
    printer.line(&format!("{} — {}", model.id, model.display_name))?;
    printer.line(&format!("Provider: {}", model.provider))?;
    printer.line(&format!("Context window: {} tokens", model.context_window))?;
    printer.line(&format!(
        "Maximum output: {} tokens",
        model.max_output_tokens
    ))?;
    printer.line(&format!(
        "Tools: {}; reasoning: {}",
        model.supports_tools, model.supports_reasoning
    ))?;
    printer.line(&format!(
        "Cost per million tokens: ${:.4} input / ${:.4} output",
        model.input_cost_per_mtok, model.output_cost_per_mtok
    ))
}

struct TempKernelDir {
    path: PathBuf,
}

impl TempKernelDir {
    fn new() -> HermesResult<Self> {
        let base = std::env::temp_dir();
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;

            builder.mode(0o700);
        }
        for _ in 0..16 {
            let path = base.join(format!("hermes-kernel-inspect-{}", SessionId::generate()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(HermesError::Io(error)),
            }
        }
        Err(HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to create a unique kernel inspection directory",
        )))
    }

    fn path(&self) -> &std::path::Path {
        &self.path
    }
}

impl Drop for TempKernelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn run_tools(cli: &Cli, command: &ToolsCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        ToolsCommand::List => {
            let home = resolve_home(cli)?;
            let _temp_kernel_dir: Option<TempKernelDir>;
            let kernel_root = if home.root().exists() {
                _temp_kernel_dir = None;
                home.cache_dir().join("kernel")
            } else {
                let dir = TempKernelDir::new()?;
                let kernel_root = dir.path().to_path_buf();
                _temp_kernel_dir = Some(dir);
                kernel_root
            };
            let kanban_path = home.root().join("kanban.json");
            let secrets = SecretScope::in_memory();
            let registry = build_full_native_registry(&kernel_root, &kanban_path, &secrets, None)?;
            let mut tools = Vec::new();
            let mut toolsets = BTreeSet::new();
            for name in registry.names() {
                let Some(tool) = registry.get(&name) else {
                    continue;
                };
                let toolset = tool.toolset().to_owned();
                toolsets.insert(toolset.clone());
                tools.push(json!({
                    "name": name,
                    "toolset": toolset,
                    "description": tool.description(),
                    "parameters": tool.parameters_schema(),
                }));
            }
            let terminal_backends = [
                "local",
                "docker",
                "ssh",
                "kubernetes",
                "modal",
                "daytona",
                "vercel",
            ];
            if printer.json {
                printer.value(&json!({
                    "count": tools.len(),
                    "tools": tools,
                    "toolsets": toolsets.into_iter().collect::<Vec<_>>(),
                    "terminal_backends": terminal_backends,
                }))
            } else {
                for tool in &tools {
                    printer.line(&format!(
                        "{:<20} [{:<14}] {}",
                        tool["name"].as_str().unwrap_or(""),
                        tool["toolset"].as_str().unwrap_or(""),
                        tool["description"].as_str().unwrap_or("")
                    ))?;
                }
                printer.line(&format!(
                    "{} tools registered; terminal/sandbox backends: {}.",
                    tools.len(),
                    terminal_backends.join(", ")
                ))
            }
        }
    }
}

fn run_config(cli: &Cli, command: &ConfigCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    if matches!(command, ConfigCommand::Path) {
        let home = resolve_home(cli)?;
        return if printer.json {
            printer.value(&json!({ "path": home.config_file() }))
        } else {
            printer.line(&home.config_file().display().to_string())
        };
    }

    let environment = Environment::load(cli)?;
    match command {
        ConfigCommand::Show => {
            let value = redacted_config_value(&environment.config, &environment.secrets)?;
            printer.value(&value)
        }
        ConfigCommand::Get { dot_path } => {
            let mut value = environment.config.get_dot_path(dot_path)?;
            redact_value(&mut value, &environment.secrets, Some(dot_path));
            if printer.json {
                printer.value(&value)
            } else if let Value::String(text) = &value {
                printer.line(text)
            } else {
                printer.value(&value)
            }
        }
        ConfigCommand::Set { dot_path, value } => {
            let mut config = environment.config.clone();
            config.set_dot_path(dot_path, value)?;
            environment.save_config(&config)?;
            if printer.json {
                printer.value(&json!({ "updated": true, "path": dot_path }))
            } else {
                printer.line(&format!("Updated {dot_path}."))
            }
        }
        ConfigCommand::Path => Ok(()),
    }
}

async fn run_sessions(
    cli: &Cli,
    command: &SessionsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let store = environment.store()?;
    match command {
        SessionsCommand::List { limit } => {
            let sessions = store.list_sessions(*limit, 0)?;
            if printer.json {
                let value = serializable_redacted(&sessions, &environment.secrets)?;
                printer.value(&json!({ "count": sessions.len(), "sessions": value }))
            } else if sessions.is_empty() {
                printer.line("No sessions found.")
            } else {
                for session in sessions {
                    printer.line(&format!(
                        "{}  {:<24} {} message(s)  {}",
                        session.id,
                        redact_display_text(&session.title, &environment.secrets),
                        session.message_count,
                        format_time(session.updated_at)
                    ))?;
                }
                Ok(())
            }
        }
        SessionsCommand::Search { query } => {
            let hits = store.search_sessions(query, 50)?;
            if printer.json {
                let value = serializable_redacted(&hits, &environment.secrets)?;
                printer.value(&json!({ "count": hits.len(), "hits": value }))
            } else if hits.is_empty() {
                printer.line("No matching session messages.")
            } else {
                for hit in hits {
                    printer.line(&format!(
                        "{}  {}  {}",
                        hit.session_id,
                        redact_display_text(&hit.session_title, &environment.secrets),
                        redact_display_text(&hit.snippet, &environment.secrets)
                    ))?;
                }
                Ok(())
            }
        }
        SessionsCommand::Show { id } => {
            let id = SessionId(id.clone());
            let session = require_session(&store, &id)?;
            let messages = store.load_messages(&id)?;
            let value = serializable_redacted(
                &json!({ "session": session, "messages": messages }),
                &environment.secrets,
            )?;
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "{} — {}",
                    id,
                    redact_display_text(&session.title, &environment.secrets)
                ))?;
                for message in messages {
                    printer.line(&format!(
                        "{:?}: {}",
                        message.role,
                        redact_display_text(&message.content, &environment.secrets)
                    ))?;
                }
                Ok(())
            }
        }
        SessionsCommand::Rename { id, title } => {
            let id = SessionId(id.clone());
            if !store.rename_session(&id, title)? {
                return Err(HermesError::NotFound(format!("session {id}")));
            }
            mutation_result(printer, "renamed", id.as_str())
        }
        SessionsCommand::Delete { id } => {
            let id = SessionId(id.clone());
            if !store.delete_session(&id)? {
                return Err(HermesError::NotFound(format!("session {id}")));
            }
            mutation_result(printer, "deleted", id.as_str())
        }
        SessionsCommand::Fork { id, title } => {
            run_session_fork(&store, id, title.as_deref(), &environment.secrets, printer)
        }
        SessionsCommand::Export { id, format, output } => run_session_export(
            &store,
            id,
            *format,
            output.as_deref(),
            &environment.secrets,
            printer,
        ),
        SessionsCommand::Compress { id } => {
            let trimmed_id = validate_identifier(id, "session id")?;
            let session_id = SessionId(trimmed_id.to_owned());
            if store.get_session(&session_id)?.is_none() {
                let safe_id = scrub_cli_text(trimmed_id, &environment.secrets, true);
                return Err(HermesError::NotFound(format!("session {safe_id}")));
            }
            drop(store);
            let runtime = environment
                .build_agent_with_approval(cli, Arc::new(DenyAllApprovalHandler))
                .await?;
            run_session_compress(&runtime.agent, &session_id, &environment.secrets, printer).await
        }
        SessionsCommand::Backup { dest } => {
            store.backup_to(dest)?;
            mutation_result(printer, "backed_up", &dest.display().to_string())
        }
    }
}

async fn run_session_compress(
    agent: &AIAgent,
    session_id: &SessionId,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    let outcome = agent
        .compact_session(session_id, cancel_rx)
        .await
        .map_err(|err| redact_cli_error(err, secrets))?;
    render_compression_outcome(
        session_id.as_str(),
        outcome.compressed,
        outcome.before_messages,
        outcome.after_messages,
        secrets,
        printer,
    )
}

fn render_compression_outcome(
    session_id: &str,
    compressed: bool,
    before_messages: usize,
    after_messages: usize,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let safe_id = scrub_cli_text(session_id, secrets, true);
    if printer.json {
        printer.value(&json!({
            "session_id": safe_id,
            "compressed": compressed,
            "before_messages": before_messages,
            "after_messages": after_messages,
        }))
    } else if compressed {
        printer.line(&format!(
            "Compacted session {safe_id}: {before_messages} -> {after_messages} messages."
        ))
    } else {
        printer.line(&format!(
            "Session {safe_id} did not require compaction ({before_messages} messages)."
        ))
    }
}

fn cmp_checkpoint(left: &CheckpointInfo, right: &CheckpointInfo) -> Ordering {
    left.turn
        .cmp(&right.turn)
        .then_with(|| left.created_at_epoch_secs.cmp(&right.created_at_epoch_secs))
        .then_with(|| left.id.cmp(&right.id))
}

async fn run_checkpoints(
    cli: &Cli,
    command: &CheckpointsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        CheckpointsCommand::List { session_id } => {
            let _ = validate_identifier(session_id, "session id")?;
        }
        CheckpointsCommand::Rollback {
            session_id,
            checkpoint_id,
        } => {
            let _ = validate_identifier(session_id, "session id")?;
            if let Some(raw_checkpoint) = checkpoint_id.as_deref() {
                let _ = validate_identifier(raw_checkpoint, "checkpoint id")?;
            }
        }
    }
    let environment = Environment::load(cli)?;
    let _config = environment.effective_config(cli)?;
    let manager = CheckpointManager::new(
        environment.home.root().to_path_buf(),
        DEFAULT_MAX_CHECKPOINTS,
    )
    .map_err(|err| redact_checkpoint_error(err, &environment.secrets))?;
    let workspace =
        canonical_workspace().map_err(|err| redact_checkpoint_error(err, &environment.secrets))?;
    match command {
        CheckpointsCommand::List { session_id } => {
            run_checkpoints_list(
                Some(&manager),
                &workspace,
                session_id,
                &environment.secrets,
                printer,
            )
            .await
        }
        CheckpointsCommand::Rollback {
            session_id,
            checkpoint_id,
        } => {
            run_checkpoints_rollback(
                Some(&manager),
                &workspace,
                session_id,
                checkpoint_id.as_deref(),
                &environment.secrets,
                printer,
            )
            .await
        }
    }
}

async fn run_checkpoints_list(
    checkpoints: Option<&CheckpointManager>,
    workspace: &Path,
    session_id: &str,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_session = validate_identifier(session_id, "session id")?;
    let Some(manager) = checkpoints else {
        return Err(HermesError::Validation(
            "checkpoints are not configured for this profile".to_owned(),
        ));
    };
    let mut entries = manager
        .list(workspace, trimmed_session)
        .await
        .map_err(|err| redact_checkpoint_error(err, secrets))?;
    entries.sort_by(cmp_checkpoint);
    let safe_session = scrub_cli_text(trimmed_session, secrets, true);
    let rows: Vec<Value> = entries
        .iter()
        .map(|entry| {
            json!({
                "id": scrub_cli_text(&entry.id, secrets, true),
                "turn": entry.turn,
                "created_at_epoch_secs": entry.created_at_epoch_secs,
                "summary": scrub_cli_text(&entry.summary, secrets, true),
            })
        })
        .collect();
    if printer.json {
        return printer.value(&json!({
            "session_id": safe_session,
            "checkpoints": rows,
            "count": rows.len(),
        }));
    }
    if entries.is_empty() {
        return printer.line(&format!("No checkpoints found for session {safe_session}."));
    }
    for entry in &entries {
        let safe_id = scrub_cli_text(&entry.id, secrets, true);
        let safe_summary = scrub_cli_text(&entry.summary, secrets, true);
        if safe_summary.is_empty() {
            printer.line(&format!(
                "{safe_id}  turn {}  {}",
                entry.turn, entry.created_at_epoch_secs
            ))?;
        } else {
            printer.line(&format!(
                "{safe_id}  turn {}  {}  {safe_summary}",
                entry.turn, entry.created_at_epoch_secs
            ))?;
        }
    }
    Ok(())
}

async fn run_checkpoints_rollback(
    checkpoints: Option<&CheckpointManager>,
    workspace: &Path,
    session_id: &str,
    checkpoint_id: Option<&str>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_session = validate_identifier(session_id, "session id")?;
    let explicit_id = match checkpoint_id {
        Some(raw) => Some(validate_identifier(raw, "checkpoint id")?),
        None => None,
    };
    let Some(manager) = checkpoints else {
        return Err(HermesError::Validation(
            "checkpoints are not configured for this profile".to_owned(),
        ));
    };
    let safe_session = scrub_cli_text(trimmed_session, secrets, true);
    let target_id = if let Some(explicit) = explicit_id {
        explicit.to_owned()
    } else {
        let latest = manager
            .list(workspace, trimmed_session)
            .await
            .map_err(|err| redact_checkpoint_error(err, secrets))?
            .into_iter()
            .max_by(cmp_checkpoint);
        let Some(latest) = latest else {
            return Err(HermesError::NotFound(format!(
                "no checkpoints found for session {safe_session}"
            )));
        };
        latest.id
    };
    let restored = manager
        .rollback(workspace, trimmed_session, &target_id)
        .await
        .map_err(|err| redact_checkpoint_error(err, secrets))?;
    let safe_id = scrub_cli_text(&restored.id, secrets, true);
    if printer.json {
        printer.value(&json!({
            "session_id": safe_session,
            "checkpoint_id": safe_id,
            "turn": restored.turn,
            "restored": true,
        }))
    } else {
        printer.line(&format!(
            "Rolled back workspace to checkpoint {safe_id} (turn {}).",
            restored.turn
        ))
    }
}

fn run_hooks(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let _config = environment.effective_config(cli)?;
    // `src/app.rs::build_agent_inner` does not currently register custom tool
    // interceptors or attach a `PlanMode` gate, and `HermesConfig` defines no
    // hook entries; keep `hermes hooks` strictly read-only without building an
    // agent so it never spawns MCP servers or requires provider credentials.
    render_hooks_summary(0, false, false, printer)
}

fn render_hooks_summary(
    total: usize,
    has_plan: bool,
    plan_active: bool,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let custom = total.saturating_sub(usize::from(has_plan));
    let plan_gate = if !has_plan {
        "unconfigured"
    } else if plan_active {
        "enabled"
    } else {
        "disabled"
    };
    if printer.json {
        printer.value(&json!({
            "total_interceptors": total,
            "custom_interceptors": custom,
            "plan_gate": plan_gate,
        }))
    } else {
        printer.line(&format!(
            "Tool interceptors: {total} total ({custom} custom) | plan gate: {plan_gate}"
        ))
    }
}

fn run_session_fork(
    store: &StateStore,
    id: &str,
    title: Option<&str>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let source_id = id.trim();
    if source_id.is_empty() {
        return Err(HermesError::Validation(
            "session id must not be empty".to_owned(),
        ));
    }
    let validated_title = validate_fork_title(title)?;
    let forked =
        store.fork_session(&SessionId(source_id.to_owned()), validated_title.as_deref())?;
    let redacted_title = scrub_cli_text(&forked.title, secrets, true);
    if printer.json {
        printer.value(&json!({
            "id": forked.id,
            "title": redacted_title,
            "message_count": forked.message_count,
        }))
    } else {
        printer.line(&format!(
            "Forked session {} — {} ({} message(s))",
            forked.id, redacted_title, forked.message_count
        ))
    }
}

fn run_session_export(
    store: &StateStore,
    id: &str,
    format: SessionExportFormat,
    output: Option<&Path>,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let trimmed_id = id.trim();
    if trimmed_id.is_empty() {
        return Err(HermesError::Validation(
            "session id must not be empty".to_owned(),
        ));
    }
    let session_id = SessionId(trimmed_id.to_owned());
    let session = require_session(store, &session_id)?;
    let page = store.load_messages_page_bounded(
        &session_id,
        None,
        0,
        MAX_SESSION_EXPORT_MESSAGES,
        MAX_SESSION_EXPORT_BYTES,
    )?;
    if page.has_more {
        return Err(HermesError::Validation(
            "session transcript exceeds the export size limit".to_owned(),
        ));
    }
    let rendered = render_session_export(&session, &page.messages, format, secrets)?;
    if rendered.len() > MAX_SESSION_EXPORT_BYTES.saturating_mul(2) {
        return Err(HermesError::Validation(
            "session transcript exceeds the export size limit".to_owned(),
        ));
    }
    if let Some(dest) = output {
        write_private_atomic(dest, rendered.as_bytes())?;
        let format_label = match format {
            SessionExportFormat::Json => "json",
            SessionExportFormat::Markdown => "markdown",
        };
        if printer.json {
            printer.value(&json!({
                "exported": true,
                "id": session_id,
                "format": format_label,
                "output": dest.display().to_string(),
                "message_count": page.messages.len(),
            }))
        } else {
            printer.line(&format!(
                "Exported session {} ({}, {} message(s)) to {}.",
                session_id,
                format_label,
                page.messages.len(),
                dest.display()
            ))
        }
    } else {
        printer.text(&rendered)
    }
}

fn redact_export_value(mut value: Value, secrets: &SecretScope) -> Value {
    redact_value(&mut value, secrets, None);
    {
        let mut stack = vec![&mut value];
        while let Some(current) = stack.pop() {
            match current {
                Value::String(text) => {
                    *text = scrub_cli_text(text, secrets, false);
                }
                Value::Array(items) => {
                    for item in items {
                        stack.push(item);
                    }
                }
                Value::Object(map) => {
                    let previous = std::mem::take(map);
                    let mut rebuilt = serde_json::Map::with_capacity(previous.len());
                    for (key, child) in previous {
                        rebuilt.insert(scrub_cli_text(&key, secrets, true), child);
                    }
                    *map = rebuilt;
                    for child in map.values_mut() {
                        stack.push(child);
                    }
                }
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }
    }
    redact_value(&mut value, secrets, None);
    value
}

fn render_session_export(
    session: &SessionMetadata,
    messages: &[Message],
    format: SessionExportFormat,
    secrets: &SecretScope,
) -> HermesResult<String> {
    match format {
        SessionExportFormat::Json => {
            let payload = json!({
                "session": {
                    "id": session.id,
                    "title": session.title,
                    "platform": session.platform,
                    "model": session.model,
                    "created_at": format_time(session.created_at),
                    "updated_at": format_time(session.updated_at),
                    "message_count": session.message_count,
                },
                "messages": messages,
            });
            let redacted = redact_export_value(payload, secrets);
            let mut rendered = serde_json::to_string_pretty(&redacted)?;
            rendered.push('\n');
            Ok(rendered)
        }
        SessionExportFormat::Markdown => {
            let title = scrub_cli_text(&session.title, secrets, true);
            let mut rendered = format!("# {title}\n\n");
            for message in messages {
                let role = match message.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };
                let content = scrub_cli_text(&message.content, secrets, false);
                let _ = write!(rendered, "**{role}**\n\n{content}\n\n");
                for call in &message.tool_calls {
                    let name = scrub_cli_text(&call.name, secrets, true);
                    let redacted_args = redact_export_value(call.arguments.clone(), secrets);
                    let args_text = serde_json::to_string(&redacted_args)?;
                    let _ = write!(rendered, "_tool call: {name}_ `{args_text}`\n\n");
                }
            }
            Ok(rendered)
        }
    }
}

fn require_session(
    store: &StateStore,
    id: &SessionId,
) -> HermesResult<hermes_core::SessionMetadata> {
    store
        .get_session(id)?
        .ok_or_else(|| HermesError::NotFound(format!("session {id}")))
}

async fn run_skills(
    cli: &Cli,
    command: &SkillsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    if let SkillsCommand::Hub(hub_command) = command {
        return commands_extra::run_skills_hub(cli, hub_command, printer).await;
    }
    let environment = Environment::load(cli)?;
    let skills = environment.skills();
    match command {
        SkillsCommand::List => {
            let records = skills.discover()?;
            print_skill_records(printer, &records, &environment.secrets)
        }
        SkillsCommand::Search { query } => {
            let records = skills.search(query)?;
            print_skill_records(printer, &records, &environment.secrets)
        }
        SkillsCommand::Show { name } => {
            let Some((record, body)) = skills.get(name)? else {
                return Err(HermesError::NotFound(format!("skill '{name}'")));
            };
            if printer.json {
                let value = serializable_redacted(
                    &json!({ "skill": record, "body": body }),
                    &environment.secrets,
                )?;
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "{} — {}",
                    record.name,
                    redact_display_text(&record.description, &environment.secrets)
                ))?;
                printer.text(&redact_display_text(&body, &environment.secrets))
            }
        }
        SkillsCommand::Create {
            name,
            description,
            body,
        } => {
            let frontmatter = SkillFrontmatter {
                name: name.clone(),
                description: description.clone(),
                ..SkillFrontmatter::default()
            };
            let record = skills.create(&frontmatter, body)?;
            let value = serializable_redacted(&record, &environment.secrets)?;
            if printer.json {
                printer.value(&json!({ "created": true, "skill": value }))
            } else {
                printer.line(&format!("Created skill {}.", record.name))
            }
        }
        SkillsCommand::Remove { name } => {
            if !skills.remove(name)? {
                return Err(HermesError::NotFound(format!("skill '{name}'")));
            }
            mutation_result(printer, "removed", name)
        }
        SkillsCommand::Hub(_) => Ok(()),
    }
}

fn print_skill_records(
    printer: &mut Printer<'_>,
    records: &[hermes_skills::SkillRecord],
    secrets: &SecretScope,
) -> HermesResult<()> {
    if printer.json {
        let value = serializable_redacted(records, secrets)?;
        return printer.value(&json!({ "count": records.len(), "skills": value }));
    }
    if records.is_empty() {
        return printer.line("No skills found.");
    }
    for record in records {
        printer.line(&format!(
            "{:<24} {:<12} {}",
            record.name,
            format!("{:?}", record.source),
            redact_display_text(&record.description, secrets)
        ))?;
    }
    Ok(())
}

fn run_memory(cli: &Cli, command: &MemoryCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let store = environment.store()?;
    match command {
        MemoryCommand::List { scope } => {
            let entries = store.list_memory(scope.map(crate::MemoryScopeArgument::as_storage))?;
            print_memories(printer, &entries, &environment.secrets)
        }
        MemoryCommand::Search { query } => {
            let entries = store.search_memory(query, 50)?;
            print_memories(printer, &entries, &environment.secrets)
        }
        MemoryCommand::Set {
            scope,
            key,
            content,
        } => {
            let entry = store.upsert_memory(scope.as_storage(), key, content, &[])?;
            if printer.json {
                let value = serializable_redacted(&entry, &environment.secrets)?;
                printer.value(&json!({ "updated": true, "memory": value }))
            } else {
                printer.line(&format!(
                    "Saved {} memory '{}'.",
                    scope.as_storage().as_str(),
                    key
                ))
            }
        }
        MemoryCommand::Delete { scope, key } => {
            if !store.delete_memory(scope.as_storage(), key)? {
                return Err(HermesError::NotFound(format!(
                    "{} memory '{key}'",
                    scope.as_storage().as_str()
                )));
            }
            mutation_result(printer, "deleted", key)
        }
    }
}

fn print_memories(
    printer: &mut Printer<'_>,
    entries: &[MemoryEntry],
    secrets: &SecretScope,
) -> HermesResult<()> {
    if printer.json {
        let value = serializable_redacted(entries, secrets)?;
        return printer.value(&json!({ "count": entries.len(), "memories": value }));
    }
    if entries.is_empty() {
        return printer.line("No memories found.");
    }
    for entry in entries {
        printer.line(&format!(
            "{}  {:<24} {}",
            entry.scope.as_str(),
            entry.key,
            redact_display_text(&entry.content, secrets)
        ))?;
    }
    Ok(())
}

fn run_cron_preview(expression: &str, count: u16, printer: &mut Printer<'_>) -> HermesResult<()> {
    let schedule = parse_schedule_input(expression)?;
    let expression = CronExpr::parse(&schedule)?;
    let occurrences = expression.preview_next(OffsetDateTime::now_utc(), usize::from(count));
    if printer.json {
        return printer.value(&json!({
            "schedule": schedule,
            "occurrences": occurrences.iter().map(|time| format_time(*time)).collect::<Vec<_>>(),
        }));
    }
    printer.line(&format!("Schedule: {schedule} (UTC)"))?;
    for occurrence in occurrences {
        printer.line(&format_time(occurrence))?;
    }
    Ok(())
}

async fn run_cron(cli: &Cli, command: &CronCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    if let CronCommand::Preview { expression, count } = command {
        return run_cron_preview(expression, *count, printer);
    }

    let store = environment.store()?;
    let scheduler = CronScheduler::new(Arc::clone(&store), 4, MissedRunPolicy::RunOnce)?
        .with_secret_scope((*environment.secrets).clone());
    match command {
        CronCommand::Add { name, schedule } => {
            let prompt = cli.prompt.as_deref().ok_or_else(|| {
                HermesError::Validation("cron add requires --prompt <TEXT>".to_owned())
            })?;
            let normalized = parse_schedule_input(schedule)?;
            let job = scheduler.create_job(name, &normalized, prompt, "cli", None)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&json!({ "created": true, "job": value }))
            } else {
                printer.line(&format!("Created cron job {}: {}", job.id, job.name))
            }
        }
        CronCommand::List => {
            let jobs = scheduler.list_jobs()?;
            if printer.json {
                let value = serializable_redacted(&jobs, &environment.secrets)?;
                printer.value(&json!({ "count": jobs.len(), "jobs": value }))
            } else if jobs.is_empty() {
                printer.line("No cron jobs configured.")
            } else {
                for job in jobs {
                    printer.line(&format!(
                        "{}  {:<20} {:<20} {}",
                        job.id,
                        redact_display_text(&job.name, &environment.secrets),
                        job.schedule,
                        if job.enabled { "enabled" } else { "paused" }
                    ))?;
                }
                Ok(())
            }
        }
        CronCommand::Pause { id } => {
            let job = scheduler.set_enabled(id, false)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!("Paused cron job {id}."))
            }
        }
        CronCommand::Resume { id } => {
            let job = scheduler.set_enabled(id, true)?;
            let value = serializable_redacted(&job, &environment.secrets)?;
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!("Resumed cron job {id}."))
            }
        }
        CronCommand::Delete { id } => {
            if !scheduler.delete_job(id)? {
                return Err(HermesError::NotFound(format!("cron job '{id}'")));
            }
            mutation_result(printer, "deleted", id)
        }
        CronCommand::Run { id } => {
            let trimmed_id = id.trim();
            if trimmed_id.is_empty() {
                return Err(HermesError::Validation(
                    "cron job id must not be empty".to_owned(),
                ));
            }
            if store.get_cron_job(trimmed_id)?.is_none() {
                return Err(HermesError::NotFound(format!("cron job '{trimmed_id}'")));
            }
            drop(scheduler);
            drop(store);
            let (runtime, cron_agent) = environment
                .build_agent_with_cron(cli, Arc::new(DenyAllApprovalHandler))
                .await?;
            let executor: Arc<dyn JobExecutor> =
                Arc::new(AgentJobExecutor::new(&runtime, cron_agent));
            let run_scheduler =
                CronScheduler::new(Arc::clone(&runtime.store), 4, MissedRunPolicy::RunOnce)?
                    .with_secret_scope((*environment.secrets).clone())
                    .with_executor(executor);
            run_cron_job_now(&run_scheduler, trimmed_id, &environment.secrets, printer).await
        }
        CronCommand::Runs { id } => {
            if store.get_cron_job(id)?.is_none() {
                return Err(HermesError::NotFound(format!("cron job '{id}'")));
            }
            let runs = store.list_cron_runs(id, 50)?;
            if printer.json {
                let value = serializable_redacted(&runs, &environment.secrets)?;
                printer.value(&json!({ "count": runs.len(), "runs": value }))
            } else if runs.is_empty() {
                printer.line("No runs recorded for this job.")
            } else {
                for run in runs {
                    printer.line(&format!(
                        "{}  {:<10} {}  {}",
                        run.id,
                        run.status,
                        format_time(run.started_at),
                        redact_display_text(&run.summary, &environment.secrets)
                    ))?;
                }
                Ok(())
            }
        }
        CronCommand::Preview { .. } => Ok(()),
    }
}

async fn run_cron_job_now(
    scheduler: &CronScheduler,
    id: &str,
    secrets: &SecretScope,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let run = scheduler.run_now(id).await?;
    let summary = scrub_cli_text(&run.summary, secrets, false);
    if printer.json {
        let value = serializable_redacted(
            &json!({
                "id": run.id,
                "job_id": run.job_id,
                "status": run.status,
                "started_at": format_time(run.started_at),
                "finished_at": run.finished_at.map(format_time),
                "summary": summary,
            }),
            secrets,
        )?;
        printer.value(&value)
    } else {
        printer.line(&format!(
            "Ran cron job {} (run {}, status: {}): {}",
            scrub_cli_text(&run.job_id, secrets, true),
            run.id,
            scrub_cli_text(&run.status, secrets, true),
            scrub_cli_text(&run.summary, secrets, true),
        ))
    }
}

fn run_status(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    render_status(&environment, cli, printer)
}

fn render_status(
    environment: &Environment,
    cli: &Cli,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let config = environment.effective_config(cli)?;
    let store = environment.store()?;
    let session_count = store.count_sessions()?;
    let cron_jobs = store.list_cron_jobs()?;
    let cron_jobs_total = cron_jobs.len();
    let cron_jobs_enabled = cron_jobs.iter().filter(|job| job.enabled).count();
    let skills_count = environment.skills().discover()?.len();
    let profile = scrub_cli_text(environment.home.profile(), &environment.secrets, true);
    let provider = scrub_cli_text(&config.provider, &environment.secrets, true);
    let model = scrub_cli_text(&config.model, &environment.secrets, true);
    let version = env!("CARGO_PKG_VERSION");
    let memory_enabled = config.memory.enabled;
    if printer.json {
        return printer.value(&json!({
            "version": version,
            "profile": profile,
            "provider": provider,
            "model": model,
            "session_count": session_count,
            "cron_jobs_total": cron_jobs_total,
            "cron_jobs_enabled": cron_jobs_enabled,
            "skills_count": skills_count,
            "memory_enabled": memory_enabled,
        }));
    }
    printer.line(&format!("version: {version}"))?;
    printer.line(&format!("profile: {profile}"))?;
    printer.line(&format!("provider: {provider}"))?;
    printer.line(&format!("model: {model}"))?;
    printer.line(&format!("sessions: {session_count}"))?;
    printer.line(&format!(
        "cron jobs: {cron_jobs_total} ({cron_jobs_enabled} enabled)"
    ))?;
    printer.line(&format!("skills: {skills_count}"))?;
    printer.line(&format!(
        "memory: {}",
        if memory_enabled {
            "enabled"
        } else {
            "disabled"
        }
    ))
}

const fn is_bidi_char(character: char) -> bool {
    matches!(
        character,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn scrub_cli_text(text: &str, secrets: &SecretScope, inline: bool) -> String {
    let initial = redact_display_text(text, secrets);
    let stripped: String = initial
        .chars()
        .filter(|character| {
            let allowed_control = !inline && matches!(character, '\n' | '\t');
            (!character.is_control() || allowed_control) && !is_bidi_char(*character)
        })
        .collect();
    redact_display_text(&stripped, secrets)
}

fn validate_identifier<'a>(raw: &'a str, label: &str) -> HermesResult<&'a str> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(format!(
            "{label} must not contain control or bidi characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} must not be empty"
        )));
    }
    Ok(trimmed)
}

fn validate_strict_identifier<'a>(raw: &'a str, label: &str) -> HermesResult<&'a str> {
    let trimmed = validate_identifier(raw, label)?;
    if trimmed.len() > MAX_CLI_IDENTIFIER_BYTES {
        return Err(HermesError::Validation(format!(
            "{label} must be at most {MAX_CLI_IDENTIFIER_BYTES} bytes"
        )));
    }
    if trimmed
        .chars()
        .any(|character| character.is_whitespace() || matches!(character, '/' | '\\'))
    {
        return Err(HermesError::Validation(format!(
            "{label} must not contain whitespace or path separators"
        )));
    }
    Ok(trimmed)
}

fn validate_cli_profile_name(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "profile name")?;
    validate_profile_name(trimmed).map_err(|_| {
        HermesError::Validation(
            "invalid profile name: expected 1..=64 ASCII [A-Za-z0-9_-] characters".to_owned(),
        )
    })
}

fn validate_active_profile_arg(cli: &Cli) -> HermesResult<String> {
    if cli
        .profile
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "profile name must not contain control or bidi characters".to_owned(),
        ));
    }
    if cli.profile.trim().is_empty() {
        return Ok(DEFAULT_PROFILE.to_owned());
    }
    validate_cli_profile_name(&cli.profile)
}

fn validate_pairing_platform(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "platform")?;
    if !trimmed
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "invalid platform: expected 1..=128 ASCII [A-Za-z0-9_-] characters".to_owned(),
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn validate_pairing_sender(raw: &str) -> HermesResult<&str> {
    validate_strict_identifier(raw, "sender id")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DirProbe {
    Dir,
    Missing,
    Symlink,
    NotDir,
}

fn probe_dir_nofollow(path: &Path) -> HermesResult<DirProbe> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Ok(DirProbe::Symlink),
        Ok(meta) if meta.is_dir() => Ok(DirProbe::Dir),
        Ok(_) => Ok(DirProbe::NotDir),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(DirProbe::Missing),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect directory: {}", error.kind()),
        ))),
    }
}

fn path_is_real_file(path: &Path) -> HermesResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) => Ok(!meta.file_type().is_symlink() && meta.is_file()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect file: {}", error.kind()),
        ))),
    }
}

fn reject_symlink_or_nonregular_file(path: &Path, label: &str) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(HermesError::Security(format!("refusing symlink {label}")))
        }
        Ok(meta) if !meta.is_file() => Err(HermesError::Validation(format!(
            "{label} must be a regular file"
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect {label}: {}", error.kind()),
        ))),
    }
}

fn run_profile(cli: &Cli, command: &ProfileCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    match command {
        ProfileCommand::Current => {
            if printer.json {
                printer.value(&json!({ "profile": active }))
            } else {
                printer.line(&active)
            }
        }
        ProfileCommand::List => {
            let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_profile_list(base_home.root(), &active, MAX_PROFILE_LIST_ENTRIES, printer)
        }
        ProfileCommand::Show { name } => {
            let target = match name.as_deref() {
                Some(raw) => validate_cli_profile_name(raw)?,
                None => active.clone(),
            };
            let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_profile_show(&base_home, &active, &target, printer)
        }
    }
}

fn insert_bounded_name(
    names: &mut BTreeSet<String>,
    candidate: String,
    limit: usize,
    truncated: &mut bool,
) {
    if names.contains(&candidate) {
        return;
    }
    if names.len() < limit {
        names.insert(candidate);
        return;
    }
    *truncated = true;
    if names.last().is_some_and(|largest| candidate < *largest) {
        let _ = names.pop_last();
        names.insert(candidate);
    }
}

fn run_profile_list(
    base_dir: &Path,
    active: &str,
    limit: usize,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let base_is_dir = match probe_dir_nofollow(base_dir)? {
        DirProbe::Dir => true,
        DirProbe::Missing => false,
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profile directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profile root must be a directory".to_owned(),
            ));
        }
    };
    let mut names = BTreeSet::new();
    let mut truncated = false;
    if active == DEFAULT_PROFILE || base_is_dir {
        insert_bounded_name(
            &mut names,
            DEFAULT_PROFILE.to_owned(),
            limit,
            &mut truncated,
        );
    }
    if base_is_dir {
        let profiles_dir = base_dir.join("profiles");
        let profiles_is_dir = match probe_dir_nofollow(&profiles_dir)? {
            DirProbe::Dir => true,
            DirProbe::Missing | DirProbe::NotDir => false,
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profiles directory".to_owned(),
                ));
            }
        };
        if profiles_is_dir {
            let reader = fs::read_dir(&profiles_dir).map_err(|error| {
                HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("read profiles directory: {}", error.kind()),
                ))
            })?;
            for (scanned, entry) in reader.enumerate() {
                if scanned >= MAX_PROFILE_SCAN_ENTRIES {
                    truncated = true;
                    break;
                }
                let Ok(entry) = entry else {
                    continue;
                };
                let raw_name = entry.file_name();
                let Some(name_str) = raw_name.to_str() else {
                    continue;
                };
                if validate_profile_name(name_str).is_err() {
                    continue;
                }
                if probe_dir_nofollow(&entry.path())? != DirProbe::Dir {
                    continue;
                }
                insert_bounded_name(&mut names, name_str.to_owned(), limit, &mut truncated);
            }
        }
    }
    if printer.json {
        let rows: Vec<Value> = names
            .iter()
            .map(|name| json!({ "name": name, "active": name == active }))
            .collect();
        return printer.value(&json!({
            "active": active,
            "count": rows.len(),
            "truncated": truncated,
            "profiles": rows,
        }));
    }
    if names.is_empty() {
        return printer.line("No profiles found.");
    }
    for name in &names {
        if name == active {
            printer.line(&format!("* {name} (active)"))?;
        } else {
            printer.line(&format!("  {name}"))?;
        }
    }
    if truncated {
        printer.line(&format!("Output truncated at {limit} profile(s)."))?;
    }
    Ok(())
}

fn run_profile_show(
    base_home: &HermesHome,
    active: &str,
    target: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let base_root = base_home.root();
    let (target_home, dir_exists) = if target == DEFAULT_PROFILE {
        let exists = match probe_dir_nofollow(base_root)? {
            DirProbe::Dir => true,
            DirProbe::Missing => false,
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profile directory".to_owned(),
                ));
            }
            DirProbe::NotDir => {
                return Err(HermesError::Validation(
                    "profile root must be a directory".to_owned(),
                ));
            }
        };
        (base_home.clone(), exists)
    } else {
        let profiles_dir = base_root.join("profiles");
        let dir_probe = match probe_dir_nofollow(base_root)? {
            DirProbe::Dir => match probe_dir_nofollow(&profiles_dir)? {
                DirProbe::Dir => probe_dir_nofollow(&profiles_dir.join(target))?,
                DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
                DirProbe::Symlink => DirProbe::Symlink,
            },
            DirProbe::Symlink => DirProbe::Symlink,
            DirProbe::Missing | DirProbe::NotDir => DirProbe::Missing,
        };
        match dir_probe {
            DirProbe::Dir => (HermesHome::new(profiles_dir.join(target), target)?, true),
            DirProbe::Symlink => {
                return Err(HermesError::Security(
                    "refusing symlink profile directory".to_owned(),
                ));
            }
            DirProbe::Missing | DirProbe::NotDir => {
                return Err(HermesError::NotFound("profile not found".to_owned()));
            }
        }
    };
    let (config_exists, db_exists) = if dir_exists {
        (
            path_is_real_file(&target_home.config_file())?,
            path_is_real_file(&target_home.db_file())?,
        )
    } else {
        (false, false)
    };
    let is_active = target == active;
    if printer.json {
        return printer.value(&json!({
            "name": target,
            "active": is_active,
            "directory_exists": dir_exists,
            "config_exists": config_exists,
            "db_exists": db_exists,
        }));
    }
    printer.line(&format!("profile: {target}"))?;
    printer.line(&format!("active: {is_active}"))?;
    printer.line(&format!("directory_exists: {dir_exists}"))?;
    printer.line(&format!("config_exists: {config_exists}"))?;
    printer.line(&format!("db_exists: {db_exists}"))
}

fn run_pairing(cli: &Cli, command: &PairingCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    match command {
        PairingCommand::List { platform } => {
            let filter = platform
                .as_deref()
                .map(validate_pairing_platform)
                .transpose()?;
            let environment = Environment::load(cli)
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            let config = environment
                .effective_config(cli)
                .map_err(|err| redact_cli_error(err, &environment.secrets))?;
            run_pairing_list(
                &config,
                &environment.secrets,
                filter.as_deref(),
                MAX_PAIRING_LIST_ENTRIES,
                printer,
            )
        }
        PairingCommand::Revoke {
            platform,
            sender_id,
        } => {
            let platform = validate_pairing_platform(platform)?;
            let sender_id = validate_pairing_sender(sender_id)?;
            let environment = Environment::load(cli)
                .map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
            run_pairing_revoke(&environment, &platform, sender_id, printer)
        }
    }
}

fn run_pairing_list(
    config: &HermesConfig,
    secrets: &SecretScope,
    platform_filter: Option<&str>,
    limit: usize,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut unique: BTreeSet<(String, String)> = BTreeSet::new();
    let mut ignored_bare_count: usize = 0;
    for raw in &config.gateway.allow_from {
        if let Some((platform, sender)) = raw.split_once(':')
            && !platform.is_empty()
            && !sender.is_empty()
        {
            let normalized_platform = platform.to_ascii_lowercase();
            if platform_filter.is_some_and(|want| want != normalized_platform) {
                continue;
            }
            unique.insert((normalized_platform, sender.to_owned()));
        } else {
            ignored_bare_count = ignored_bare_count.saturating_add(1);
        }
    }
    let total_count = unique.len();
    let truncated = total_count > limit;
    let visible: Vec<(String, String)> = unique
        .into_iter()
        .take(limit)
        .map(|(platform, sender)| {
            (
                scrub_cli_text(&platform, secrets, true),
                scrub_cli_text(&sender, secrets, true),
            )
        })
        .collect();
    let pairing_secret_configured = secrets.get("HERMES_PAIRING_SECRET").is_some();
    let allow_admin_from_count = config.gateway.allow_admin_from.len();
    let safe_filter = platform_filter.map(|filter| scrub_cli_text(filter, secrets, true));
    if printer.json {
        let rows: Vec<Value> = visible
            .iter()
            .map(|(platform, sender)| json!({ "platform": platform, "sender_id": sender }))
            .collect();
        return printer.value(&json!({
            "source": "gateway.allow_from",
            "platform_filter": safe_filter,
            "count": rows.len(),
            "total_count": total_count,
            "truncated": truncated,
            "ignored_bare_count": ignored_bare_count,
            "allow_admin_from_count": allow_admin_from_count,
            "pairing_secret_configured": pairing_secret_configured,
            "pending_codes_ephemeral": true,
            "pending_count": 0,
            "entries": rows,
        }));
    }
    if visible.is_empty() {
        if let Some(filter) = safe_filter {
            printer.line(&format!(
                "No allowlisted paired senders configured for platform {filter}."
            ))?;
        } else {
            printer.line("No allowlisted paired senders configured.")?;
        }
    } else {
        for (platform, sender) in &visible {
            printer.line(&format!("{platform}:{sender}"))?;
        }
    }
    if truncated {
        printer.line(&format!(
            "Output truncated at {limit} of {total_count} entries."
        ))?;
    }
    printer.line(&format!(
        "Admin entries: {allow_admin_from_count} | pairing secret configured: {pairing_secret_configured} | ignored bare entries: {ignored_bare_count}"
    ))?;
    printer.line(
        "Note: pending PairingGate codes and runtime-paired sessions are ephemeral in-memory in `hermes gateway serve` and are not persisted.",
    )
}

fn run_pairing_revoke(
    environment: &Environment,
    platform: &str,
    sender_id: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mut config = environment.config.clone();
    let before = config.gateway.allow_from.len();
    config.gateway.allow_from.retain(|entry| {
        let Some((entry_platform, entry_sender)) = entry.split_once(':') else {
            return true;
        };
        !(entry_platform.eq_ignore_ascii_case(platform) && entry_sender == sender_id)
    });
    let removed = before.saturating_sub(config.gateway.allow_from.len());
    if removed == 0 {
        return Err(HermesError::NotFound(
            "allowlisted sender not found".to_owned(),
        ));
    }
    reject_symlink_or_nonregular_file(&environment.home.config_file(), "config file")?;
    environment
        .save_config(&config)
        .map_err(|err| redact_cli_error(err, &environment.secrets))?;
    let safe_platform = scrub_cli_text(platform, &environment.secrets, true);
    let safe_sender = scrub_cli_text(sender_id, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "revoked": true,
            "platform": safe_platform,
            "sender_id": safe_sender,
            "removed_count": removed,
            "note": "Removed from durable gateway.allow_from; any active in-memory PairingGate session clears on gateway restart.",
        }))
    } else {
        printer.line(&format!(
            "Revoked allowlisted sender {safe_platform}:{safe_sender} (removed {removed})."
        ))?;
        printer.line(
            "Note: active in-memory PairingGate sessions in a running gateway clear on restart.",
        )
    }
}

fn scrub_error_text(text: &str, secrets: &SecretScope) -> String {
    scrub_cli_text(text, secrets, true)
        .chars()
        .take(MAX_CLI_ERROR_CHARS)
        .collect()
}

fn redact_cli_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    match error {
        HermesError::Config(msg) => HermesError::Config(scrub_error_text(&msg, secrets)),
        HermesError::Io(err) => HermesError::Io(std::io::Error::new(
            err.kind(),
            scrub_error_text(&err.to_string(), secrets),
        )),
        HermesError::Serialization(msg) => {
            HermesError::Serialization(scrub_error_text(&msg, secrets))
        }
        HermesError::NotFound(msg) => HermesError::NotFound(scrub_error_text(&msg, secrets)),
        HermesError::Security(msg) => HermesError::Security(scrub_error_text(&msg, secrets)),
        HermesError::Provider(msg) => HermesError::Provider(scrub_error_text(&msg, secrets)),
        HermesError::Tool(msg) => HermesError::Tool(scrub_error_text(&msg, secrets)),
        HermesError::Storage(msg) => HermesError::Storage(scrub_error_text(&msg, secrets)),
        HermesError::Conflict(msg) => HermesError::Conflict(scrub_error_text(&msg, secrets)),
        HermesError::Protocol(msg) => HermesError::Protocol(scrub_error_text(&msg, secrets)),
        HermesError::Validation(msg) => HermesError::Validation(scrub_error_text(&msg, secrets)),
        HermesError::Cancelled(msg) => HermesError::Cancelled(scrub_error_text(&msg, secrets)),
        HermesError::Timeout(msg) => HermesError::Timeout(scrub_error_text(&msg, secrets)),
    }
}

fn redact_checkpoint_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    let redacted = redact_cli_error(error, secrets);
    match redacted {
        HermesError::Tool(_) => {
            tracing::warn!(error = %redacted, "checkpoint operation failed");
            HermesError::Tool("Checkpoint operation failed.".to_owned())
        }
        HermesError::Io(ref err) => {
            let kind = err.kind();
            tracing::warn!(error = %redacted, "checkpoint operation failed");
            HermesError::Io(std::io::Error::new(kind, "Checkpoint operation failed."))
        }
        other => other,
    }
}

fn validate_fork_title(title: Option<&str>) -> HermesResult<Option<String>> {
    let Some(raw) = title else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "fork title must not be empty".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "fork title must not contain control or bidi characters".to_owned(),
        ));
    }
    if trimmed.chars().count() > MAX_FORK_TITLE_CHARS {
        return Err(HermesError::Validation(format!(
            "fork title must be at most {MAX_FORK_TITLE_CHARS} characters"
        )));
    }
    Ok(Some(trimmed.to_owned()))
}

struct TempExportGuard {
    path: PathBuf,
    armed: bool,
}

impl TempExportGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempExportGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn reject_symlink_or_nonregular_target(path: &Path) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(
                    "refusing symlink export destination".to_owned(),
                ));
            }
            if !meta.is_file() {
                return Err(HermesError::Validation(
                    "export destination must be a regular file".to_owned(),
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect export destination: {}", error.kind()),
        ))),
    }
}

#[cfg(unix)]
fn trim_trailing_seps(path: &Path) -> (PathBuf, bool) {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let raw = path.as_os_str().as_bytes();
    let mut end = raw.len();
    while end > 0 && raw[end - 1] == b'/' {
        end -= 1;
    }
    if end == raw.len() {
        return (path.to_path_buf(), false);
    }
    if end == 0 {
        return (PathBuf::from("/"), raw.len() > 1);
    }
    (PathBuf::from(OsStr::from_bytes(&raw[..end])), true)
}

#[cfg(not(unix))]
fn trim_trailing_seps(path: &Path) -> (PathBuf, bool) {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim_end_matches(|ch| ch == '/' || ch == std::path::MAIN_SEPARATOR);
    if trimmed.len() == raw.len() {
        return (path.to_path_buf(), false);
    }
    if trimmed.is_empty() && path.is_absolute() {
        return (
            PathBuf::from(std::path::MAIN_SEPARATOR_STR),
            raw.as_ref() != std::path::MAIN_SEPARATOR_STR,
        );
    }
    (PathBuf::from(trimmed), true)
}

#[cfg(unix)]
fn strip_trailing_dot_segment(path: &Path) -> Option<PathBuf> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    path.as_os_str()
        .as_bytes()
        .strip_suffix(b"/.")
        .map(|prefix| PathBuf::from(OsStr::from_bytes(prefix)))
}

#[cfg(not(unix))]
fn strip_trailing_dot_segment(path: &Path) -> Option<PathBuf> {
    let raw = path.to_string_lossy();
    let sep_dot = format!("{}.", std::path::MAIN_SEPARATOR);
    raw.strip_suffix("/.")
        .or_else(|| raw.strip_suffix(&sep_dot))
        .map(PathBuf::from)
}

fn normalize_parent_for_lstat(parent: &Path) -> PathBuf {
    let mut current = parent.to_path_buf();
    loop {
        let (trimmed, changed) = trim_trailing_seps(&current);
        if let Some(stripped) = strip_trailing_dot_segment(&trimmed) {
            current = stripped;
            continue;
        }
        if !changed || trimmed == current {
            current = trimmed;
            break;
        }
        current = trimmed;
    }
    if current.as_os_str().is_empty() {
        if parent.is_absolute() {
            PathBuf::from(std::path::MAIN_SEPARATOR_STR)
        } else {
            PathBuf::from(".")
        }
    } else {
        current
    }
}

fn write_private_atomic(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "export destination path must not be empty".to_owned(),
        ));
    }
    let (trimmed_target, has_trailing_sep) = trim_trailing_seps(path);
    if has_trailing_sep {
        let check_target = normalize_parent_for_lstat(&trimmed_target);
        if let Ok(meta) = fs::symlink_metadata(&check_target)
            && meta.file_type().is_symlink()
        {
            return Err(HermesError::Security(
                "refusing symlink export destination".to_owned(),
            ));
        }
        return Err(HermesError::Validation(
            "export destination must be a regular file".to_owned(),
        ));
    }
    if path.file_name().is_none() {
        return Err(HermesError::Validation(
            "export destination must name a file".to_owned(),
        ));
    }
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let check_parent = normalize_parent_for_lstat(parent);
    let parent_meta = fs::symlink_metadata(&check_parent).map_err(|error| {
        if error.kind() == ErrorKind::NotFound {
            HermesError::NotFound("export parent directory does not exist".to_owned())
        } else {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("inspect export parent directory: {}", error.kind()),
            ))
        }
    })?;
    if parent_meta.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing symlink export parent directory".to_owned(),
        ));
    }
    if !parent_meta.is_dir() {
        return Err(HermesError::Validation(
            "export parent path is not a directory".to_owned(),
        ));
    }
    reject_symlink_or_nonregular_target(path)?;

    let temp_path = parent.join(format!(".hermes-export-{}.tmp", SessionId::generate()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&temp_path).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("create export staging file: {}", error.kind()),
        ))
    })?;
    let mut guard = TempExportGuard::new(temp_path.clone());
    file.write_all(bytes).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("write export staging file: {}", error.kind()),
        ))
    })?;
    file.sync_all().map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("sync export staging file: {}", error.kind()),
        ))
    })?;
    drop(file);
    reject_symlink_or_nonregular_target(path)?;
    fs::rename(&temp_path, path).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("finalize export file: {}", error.kind()),
        ))
    })?;
    guard.disarm();
    Ok(())
}

/// Portable, strictly secret-free profile backup bundle.
///
/// Always excludes `.env` (and `.env.*`), private keys, and `state.db`, and
/// secret-scans every allowlisted entry before writing or accepting it.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupBundle {
    schema_version: u32,
    profile: String,
    created_at: String,
    excludes_secrets: bool,
    excluded_files: Vec<String>,
    files: Vec<BackupFileEntry>,
}

/// One allowlisted UTF-8 profile-root file stored inside a [`BackupBundle`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct BackupFileEntry {
    name: String,
    size_bytes: u64,
    sha256: String,
    content: String,
}

#[derive(Debug, Serialize)]
struct BackupFileSummary<'a> {
    name: &'a str,
    size_bytes: u64,
    sha256: &'a str,
}

fn run_backup(cli: &Cli, command: &BackupCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        BackupCommand::Create { output } => run_backup_create(cli, output, printer),
        BackupCommand::Verify { path } => run_backup_verify(cli, path, printer),
    }
}

fn validate_backup_path(path: &Path, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} path must not be empty"
        )));
    }
    if path
        .to_str()
        .is_some_and(|text| text.chars().any(|ch| ch.is_control() || is_bidi_char(ch)))
    {
        return Err(HermesError::Validation(format!(
            "{label} path must not contain control or bidi characters"
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;

        if path
            .as_os_str()
            .as_bytes()
            .iter()
            .any(|&byte| byte < 0x20 || byte == 0x7f)
        {
            return Err(HermesError::Validation(format!(
                "{label} path must not contain control characters"
            )));
        }
    }
    Ok(())
}

fn check_dir_chain_nofollow(dir: &Path, label: &str) -> HermesResult<DirProbe> {
    use std::path::Component;

    let normalized = normalize_parent_for_lstat(dir);
    let (mut cursor, tail) = hermes_core::paths::split_trusted_os_prefix(&normalized);
    for component in tail.components() {
        match component {
            Component::CurDir | Component::RootDir | Component::Prefix(_) => continue,
            Component::Normal(part) => cursor.push(part),
            Component::ParentDir => cursor.push(".."),
        }
        match probe_dir_nofollow(&cursor)? {
            DirProbe::Dir => {}
            DirProbe::Missing => return Ok(DirProbe::Missing),
            DirProbe::Symlink => {
                return Err(HermesError::Security(format!("refusing symlink {label}")));
            }
            DirProbe::NotDir => {
                return Err(HermesError::Validation(format!(
                    "{label} is not a directory"
                )));
            }
        }
    }
    match probe_dir_nofollow(&cursor)? {
        DirProbe::Dir => Ok(DirProbe::Dir),
        DirProbe::Missing => Ok(DirProbe::Missing),
        DirProbe::Symlink => Err(HermesError::Security(format!("refusing symlink {label}"))),
        DirProbe::NotDir => Err(HermesError::Validation(format!(
            "{label} is not a directory"
        ))),
    }
}

fn validate_backup_file_path(path: &Path, label: &str) -> HermesResult<()> {
    validate_backup_path(path, label)?;
    let (trimmed_target, has_trailing_sep) = trim_trailing_seps(path);
    if has_trailing_sep || strip_trailing_dot_segment(path).is_some() {
        let check_target = normalize_parent_for_lstat(&trimmed_target);
        if let Ok(meta) = fs::symlink_metadata(&check_target)
            && meta.file_type().is_symlink()
        {
            return Err(HermesError::Security(format!("refusing symlink {label}")));
        }
        return Err(HermesError::Validation(format!(
            "{label} must be a regular file"
        )));
    }
    if path.file_name().is_none() {
        return Err(HermesError::Validation(format!("{label} must name a file")));
    }
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let parent_label = format!("{label} parent directory");
    if check_dir_chain_nofollow(parent, &parent_label)? == DirProbe::Missing {
        return Err(HermesError::NotFound(format!(
            "{parent_label} does not exist"
        )));
    }
    Ok(())
}

fn read_backup_bytes(path: &Path, label: &str, max_bytes: usize) -> HermesResult<Option<Vec<u8>>> {
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    match commands_extra::read_regular_bytes_bounded(path, label, limit) {
        Ok(bytes) => Ok(bytes),
        Err(HermesError::Security(_)) => Err(HermesError::Security(format!(
            "refusing symlink or non-regular {label}"
        ))),
        Err(HermesError::Validation(_)) => Err(HermesError::Validation(format!(
            "{label} exceeds maximum size of {max_bytes} bytes"
        ))),
        Err(HermesError::Io(error)) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("read {label}: {}", error.kind()),
        ))),
        Err(other) => Err(redact_cli_error(other, &SecretScope::in_memory())),
    }
}

/// Build the outbound policy used by profile-export callers.
///
/// Profile roots are supplied as homes rather than Hermes credential roots:
/// `backup create` intentionally exports the sanitized `config.yaml`, while
/// still rejecting credential directories, credential-shaped filenames, and
/// symlinked or otherwise unsafe candidates.
fn backup_export_policy(cli: &Cli, profile_root: &Path) -> HermesResult<OutboundSafetyPolicy> {
    let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
        .map_err(|error| redact_cli_error(error, &SecretScope::in_memory()))?;
    let mut homes = vec![base_home.root().to_path_buf(), profile_root.to_path_buf()];
    if let Ok(user_home) = hermes_core::paths::user_home_dir() {
        homes.push(user_home);
    }
    Ok(OutboundSafetyPolicy::new(
        homes,
        std::iter::empty::<PathBuf>(),
    ))
}

/// Open verified profile-export handles and retain each allowlisted entry name.
///
/// Policy-denied candidates fail closed before existence is considered, so a
/// credential-shaped or protected path is rejected even when absent. Existing
/// symlinks and non-regular entries are rejected before the shared
/// `open_safe_profile_export_files` helper performs descriptor-pinned opens,
/// and every returned handle is read by the caller without reopening its path.
/// The helper silently skips entries that fail its own re-validation, so every
/// validated candidate must come back or the whole export fails closed.
fn open_backup_profile_exports(
    candidates: &[(&'static str, PathBuf)],
    policy: &OutboundSafetyPolicy,
) -> HermesResult<Vec<(&'static str, SafeProfileExportFile)>> {
    let mut names_by_canonical = BTreeMap::new();
    for &(name, ref path) in candidates {
        policy
            .check_outbound_path(path)
            .map_err(|_| HermesError::Security(format!("refusing unsafe backup file '{name}'")))?;
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(HermesError::Io(std::io::Error::new(
                    error.kind(),
                    format!("inspect backup file '{name}': {}", error.kind()),
                )));
            }
        };
        if metadata.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing symlink backup file '{name}'"
            )));
        }
        if !metadata.is_file() {
            return Err(HermesError::Security(format!(
                "refusing non-regular backup file '{name}'"
            )));
        }
        let canonical = policy
            .check_outbound_upload(path)
            .map_err(|_| HermesError::Security(format!("refusing unsafe backup file '{name}'")))?;
        names_by_canonical.insert(canonical, name);
    }

    let opened =
        open_safe_profile_export_files(candidates.iter().map(|(_, path)| path.as_path()), policy);
    let mut exports = Vec::with_capacity(opened.len());
    for export in opened {
        let Some(&name) = names_by_canonical.get(&export.canonical_path) else {
            return Err(HermesError::Security(
                "refusing unverified profile export file".to_owned(),
            ));
        };
        exports.push((name, export));
    }

    // `open_safe_profile_export_files` skips candidates it cannot re-validate
    // (I/O failures, file swaps, or non-Unix targets) without reporting why.
    // Refuse a partial bundle when any candidate validated above is missing
    // from the returned handles instead of reporting a successful backup.
    let accounted: BTreeSet<&Path> = exports
        .iter()
        .map(|(_, export)| export.canonical_path.as_path())
        .collect();
    for (canonical, &name) in &names_by_canonical {
        if !accounted.contains(canonical.as_path()) {
            return Err(HermesError::Io(std::io::Error::other(format!(
                "open backup file '{name}': validated export was not returned"
            ))));
        }
    }
    Ok(exports)
}

/// Read a verified profile-export handle with a hard byte limit.
fn read_backup_export_bytes(
    file: std::fs::File,
    name: &str,
    max_bytes: usize,
) -> HermesResult<Vec<u8>> {
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let metadata = file.metadata().map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect backup file '{name}': {}", error.kind()),
        ))
    })?;
    if metadata.len() > limit {
        return Err(HermesError::Validation(format!(
            "backup file '{name}' exceeds maximum size of {max_bytes} bytes"
        )));
    }
    let capacity = usize::try_from(metadata.len().min(64 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("read backup file '{name}': {}", error.kind()),
            ))
        })?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
        return Err(HermesError::Validation(format!(
            "backup file '{name}' exceeds maximum size of {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

fn resolve_backup_root(cli: &Cli, active: &str) -> HermesResult<Option<PathBuf>> {
    if let Some(home) = cli.home.as_deref() {
        validate_backup_path(home, "home")?;
    }
    let base_home = HermesHome::resolve(cli.home.as_deref(), Some(DEFAULT_PROFILE))
        .map_err(|error| redact_cli_error(error, &SecretScope::in_memory()))?;
    if check_dir_chain_nofollow(base_home.root(), "profile home directory")? == DirProbe::Missing {
        return Ok(None);
    }
    if active == DEFAULT_PROFILE {
        return Ok(Some(base_home.root().to_path_buf()));
    }
    let profiles_dir = base_home.root().join("profiles");
    match probe_dir_nofollow(&profiles_dir)? {
        DirProbe::Dir => {}
        DirProbe::Missing => return Ok(None),
        DirProbe::Symlink => {
            return Err(HermesError::Security(
                "refusing symlink profiles directory".to_owned(),
            ));
        }
        DirProbe::NotDir => {
            return Err(HermesError::Validation(
                "profiles path is not a directory".to_owned(),
            ));
        }
    }
    let profile_root = profiles_dir.join(active);
    match probe_dir_nofollow(&profile_root)? {
        DirProbe::Dir => Ok(Some(profile_root)),
        DirProbe::Missing => Ok(None),
        DirProbe::Symlink => Err(HermesError::Security(
            "refusing symlink profile directory".to_owned(),
        )),
        DirProbe::NotDir => Err(HermesError::Validation(
            "profile path is not a directory".to_owned(),
        )),
    }
}

/// Load the active profile's `.env` secrets without mutating or disclosing them.
fn load_backup_secret_scope(cli: &Cli, active: &str) -> HermesResult<SecretScope> {
    let home = HermesHome::resolve(cli.home.as_deref(), Some(active))
        .map_err(|_| HermesError::Security("failed to resolve backup secret scope".to_owned()))?;
    SecretScope::load(&home.env_file(), active == DEFAULT_PROFILE)
        .map_err(|_| HermesError::Security("failed to load backup secret scope".to_owned()))
}

/// Reject an allowlisted backup entry that carries credential material.
fn ensure_backup_entry_secret_free(
    name: &str,
    content: &str,
    secrets: &SecretScope,
) -> HermesResult<()> {
    if name == "config.yaml" {
        ensure_backup_config_secret_free(content, secrets)?;
    }
    ensure_backup_text_secret_free(content, secrets)
}

/// Reject backup text changed by either the profile or URL secret-redaction pass.
fn ensure_backup_text_secret_free(text: &str, secrets: &SecretScope) -> HermesResult<()> {
    if backup_text_carries_secret(text, secrets) {
        return Err(HermesError::Security(
            "backup contains credential-shaped content".to_owned(),
        ));
    }
    Ok(())
}

/// Whether `text` is altered by pattern, profile-value, or URL credential redaction.
fn backup_text_carries_secret(text: &str, secrets: &SecretScope) -> bool {
    Redactor::redact_text(text, Some(secrets)) != text || redact_url_userinfo(text) != text
}

/// Reject YAML aliases and credential-bearing keys, headers, or scalars in `config.yaml`.
fn ensure_backup_config_secret_free(content: &str, secrets: &SecretScope) -> HermesResult<()> {
    hermes_core::reject_yaml_aliases(content).map_err(|_| {
        HermesError::Security("backup config contains forbidden YAML aliases".to_owned())
    })?;
    let value: serde_yaml_ng::Value = serde_yaml_ng::from_str(content)
        .map_err(|_| HermesError::Security("backup config is not valid YAML".to_owned()))?;
    reject_backup_yaml_secrets(&value, secrets)
}

/// Static fail-closed error for a non-empty value inside a sensitive header container.
fn backup_sensitive_header_error() -> HermesError {
    HermesError::Security("backup config contains non-empty sensitive headers".to_owned())
}

/// Whether a YAML key names a container of outbound HTTP request headers.
fn is_sensitive_header_container(key: &str) -> bool {
    matches!(
        key.to_ascii_lowercase().as_str(),
        "extra_headers" | "default_headers" | "headers"
    )
}

/// Push one depth- and node-bounded value onto the iterative config scan stack.
fn push_backup_yaml_node<'a>(
    stack: &mut Vec<(&'a serde_yaml_ng::Value, usize, bool)>,
    scheduled: &mut usize,
    value: &'a serde_yaml_ng::Value,
    depth: usize,
    in_headers: bool,
) -> HermesResult<()> {
    if depth > MAX_BACKUP_YAML_DEPTH {
        return Err(HermesError::Security(
            "backup config exceeds maximum YAML nesting depth".to_owned(),
        ));
    }
    *scheduled = (*scheduled).saturating_add(1);
    if *scheduled > MAX_BACKUP_YAML_NODES {
        return Err(HermesError::Security(
            "backup config exceeds maximum YAML node count".to_owned(),
        ));
    }
    stack.push((value, depth, in_headers));
    Ok(())
}

/// Walk parsed `config.yaml` iteratively and reject credential-bearing YAML.
#[allow(unreachable_patterns, clippy::match_wildcard_for_single_variants)]
fn reject_backup_yaml_secrets(
    value: &serde_yaml_ng::Value,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let mut stack = vec![(value, 0_usize, false)];
    let mut scheduled = 1_usize;
    while let Some((node, depth, in_headers)) = stack.pop() {
        match node {
            serde_yaml_ng::Value::Null => {}
            serde_yaml_ng::Value::Bool(_) | serde_yaml_ng::Value::Number(_) => {
                if in_headers {
                    return Err(backup_sensitive_header_error());
                }
            }
            serde_yaml_ng::Value::String(text) => {
                if in_headers && !text.is_empty() {
                    return Err(backup_sensitive_header_error());
                }
                if backup_text_carries_secret(text, secrets) {
                    return Err(HermesError::Security(
                        "backup config contains credential-shaped content".to_owned(),
                    ));
                }
            }
            serde_yaml_ng::Value::Sequence(items) => {
                for item in items {
                    push_backup_yaml_node(
                        &mut stack,
                        &mut scheduled,
                        item,
                        depth.saturating_add(1),
                        in_headers,
                    )?;
                }
            }
            serde_yaml_ng::Value::Mapping(map) => {
                for (key, child) in map {
                    if let Some(key_text) = key.as_str() {
                        if is_sensitive_key(key_text) {
                            return Err(HermesError::Security(
                                "backup config contains a credential-bearing key".to_owned(),
                            ));
                        }
                        if backup_text_carries_secret(key_text, secrets) {
                            return Err(HermesError::Security(
                                "backup config contains credential-shaped content".to_owned(),
                            ));
                        }
                    } else {
                        push_backup_yaml_node(
                            &mut stack,
                            &mut scheduled,
                            key,
                            depth.saturating_add(1),
                            in_headers,
                        )?;
                    }
                    let header_container = key.as_str().is_some_and(is_sensitive_header_container);
                    push_backup_yaml_node(
                        &mut stack,
                        &mut scheduled,
                        child,
                        depth.saturating_add(1),
                        in_headers || header_container,
                    )?;
                }
            }
            _ => {
                return Err(HermesError::Security(
                    "backup config contains an unsupported YAML value".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn run_backup_create(cli: &Cli, output: &Path, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    validate_backup_file_path(output, "backup output")?;
    reject_symlink_or_nonregular_target(output)?;
    let secrets = load_backup_secret_scope(cli, &active)?;

    let mut entries = Vec::new();
    let mut total_bytes: u64 = 0;
    if let Some(root) = resolve_backup_root(cli, &active)? {
        let policy = backup_export_policy(cli, &root)?;
        let candidates: Vec<(&'static str, PathBuf)> = BACKUP_ALLOWED_FILES
            .iter()
            .map(|&name| (name, root.join(name)))
            .collect();
        for (name, export) in open_backup_profile_exports(&candidates, &policy)? {
            let bytes = read_backup_export_bytes(export.file, name, MAX_BACKUP_FILE_BYTES)?;
            let content = String::from_utf8(bytes).map_err(|_| {
                HermesError::Validation(format!("backup file '{name}' is not valid UTF-8"))
            })?;
            ensure_backup_entry_secret_free(name, &content, &secrets)?;
            let size_bytes = u64::try_from(content.len()).map_err(|_| {
                HermesError::Validation(format!("backup file '{name}' size overflow"))
            })?;
            let sha256 = Redactor::sha256_hex(content.as_bytes());
            total_bytes = total_bytes.saturating_add(size_bytes);
            entries.push(BackupFileEntry {
                name: name.to_owned(),
                size_bytes,
                sha256,
                content,
            });
        }
    }

    let bundle = BackupBundle {
        schema_version: BACKUP_SCHEMA_VERSION,
        profile: active.clone(),
        created_at: format_time(OffsetDateTime::now_utc()),
        excludes_secrets: true,
        excluded_files: BACKUP_EXCLUDED_FILES
            .iter()
            .map(|&item| item.to_owned())
            .collect(),
        files: entries,
    };
    let serialized = serde_json::to_vec(&bundle)
        .map_err(|_| HermesError::Validation("failed to serialize backup bundle".to_owned()))?;
    if serialized.len() > MAX_BACKUP_BUNDLE_BYTES {
        return Err(HermesError::Validation(format!(
            "backup bundle exceeds maximum size of {MAX_BACKUP_BUNDLE_BYTES} bytes"
        )));
    }
    write_private_atomic(output, &serialized)?;

    let summaries: Vec<BackupFileSummary<'_>> = bundle
        .files
        .iter()
        .map(|entry| BackupFileSummary {
            name: &entry.name,
            size_bytes: entry.size_bytes,
            sha256: &entry.sha256,
        })
        .collect();
    if printer.json {
        printer.value(&json!({
            "action": "created",
            "schema_version": BACKUP_SCHEMA_VERSION,
            "profile": active,
            "file_count": summaries.len(),
            "total_bytes": total_bytes,
            "excludes_secrets": true,
            "excluded_files": BACKUP_EXCLUDED_FILES,
            "files": summaries,
        }))
    } else {
        printer.line(&format!(
            "Created backup bundle for profile '{active}' (schema v{BACKUP_SCHEMA_VERSION}, {} file(s), {total_bytes} byte(s); excludes secrets: {}).",
            summaries.len(),
            BACKUP_EXCLUDED_FILES.join(", "),
        ))
    }
}

fn validate_backup_bundle<'a>(
    bundle: &'a BackupBundle,
    secrets: &SecretScope,
) -> HermesResult<(Vec<BackupFileSummary<'a>>, u64)> {
    if bundle.schema_version != BACKUP_SCHEMA_VERSION {
        return Err(HermesError::Validation(
            "unsupported backup bundle schema version".to_owned(),
        ));
    }
    if !bundle.excludes_secrets {
        return Err(HermesError::Validation(
            "backup bundle must declare excludes_secrets: true".to_owned(),
        ));
    }
    if bundle.profile != DEFAULT_PROFILE && validate_profile_name(&bundle.profile).is_err() {
        return Err(HermesError::Validation(
            "invalid backup bundle profile name".to_owned(),
        ));
    }
    if OffsetDateTime::parse(&bundle.created_at, &Rfc3339).is_err() {
        return Err(HermesError::Validation(
            "backup bundle created_at is not valid RFC 3339".to_owned(),
        ));
    }
    if bundle.excluded_files.len() > MAX_BACKUP_EXCLUDED_FILES {
        return Err(HermesError::Validation(
            "backup bundle declares too many excluded files".to_owned(),
        ));
    }
    let canonical_excluded = bundle.excluded_files.len() == BACKUP_EXCLUDED_FILES.len()
        && BACKUP_EXCLUDED_FILES
            .iter()
            .copied()
            .eq(bundle.excluded_files.iter().map(String::as_str));
    if !canonical_excluded {
        return Err(HermesError::Validation(
            "backup bundle excluded_files must contain canonical exclusions".to_owned(),
        ));
    }
    if bundle.files.len() > BACKUP_ALLOWED_FILES.len() {
        return Err(HermesError::Validation(
            "backup bundle contains too many file entries".to_owned(),
        ));
    }

    let mut seen = BTreeSet::new();
    let mut summaries = Vec::with_capacity(bundle.files.len());
    let mut total_bytes: u64 = 0;
    for entry in &bundle.files {
        let name = entry.name.as_str();
        if !BACKUP_ALLOWED_FILES.contains(&name) {
            return Err(HermesError::Validation(
                "backup bundle contains disallowed file entry".to_owned(),
            ));
        }
        if !seen.insert(name) {
            return Err(HermesError::Validation(format!(
                "backup bundle contains duplicate entry '{name}'"
            )));
        }
        if entry.content.len() > MAX_BACKUP_FILE_BYTES {
            return Err(HermesError::Validation(format!(
                "backup entry '{name}' exceeds maximum size of {MAX_BACKUP_FILE_BYTES} bytes"
            )));
        }
        if u64::try_from(entry.content.len()) != Ok(entry.size_bytes) {
            return Err(HermesError::Validation(format!(
                "size mismatch for backup entry '{name}'"
            )));
        }
        ensure_backup_entry_secret_free(name, &entry.content, secrets)?;
        let is_lower_hex = entry.sha256.len() == 64
            && entry
                .sha256
                .bytes()
                .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'));
        if !is_lower_hex {
            return Err(HermesError::Validation(format!(
                "invalid sha256 digest for backup entry '{name}'"
            )));
        }
        let actual = Redactor::sha256_hex(entry.content.as_bytes());
        if !Redactor::constant_time_eq(actual.as_bytes(), entry.sha256.as_bytes()) {
            return Err(HermesError::Validation(format!(
                "checksum mismatch for backup entry '{name}'"
            )));
        }
        total_bytes = total_bytes.saturating_add(entry.size_bytes);
        summaries.push(BackupFileSummary {
            name,
            size_bytes: entry.size_bytes,
            sha256: &entry.sha256,
        });
    }
    Ok((summaries, total_bytes))
}

fn run_backup_verify(cli: &Cli, path: &Path, printer: &mut Printer<'_>) -> HermesResult<()> {
    let active = validate_active_profile_arg(cli)?;
    let secrets = load_backup_secret_scope(cli, &active)?;
    validate_backup_file_path(path, "backup bundle")?;
    let Some(bytes) = read_backup_bytes(path, "backup bundle", MAX_BACKUP_BUNDLE_BYTES)? else {
        return Err(HermesError::NotFound("backup bundle not found".to_owned()));
    };
    let bundle: BackupBundle = serde_json::from_slice(&bytes)
        .map_err(|_| HermesError::Validation("invalid backup bundle JSON".to_owned()))?;
    let (summaries, total_bytes) = validate_backup_bundle(&bundle, &secrets)?;
    if printer.json {
        printer.value(&json!({
            "action": "verified",
            "valid": true,
            "schema_version": bundle.schema_version,
            "profile": bundle.profile,
            "file_count": summaries.len(),
            "total_bytes": total_bytes,
            "excludes_secrets": true,
            "files": summaries,
        }))
    } else {
        printer.line(&format!(
            "Verified backup bundle for profile '{}' (schema v{}, {} file(s), {total_bytes} byte(s), valid).",
            bundle.profile,
            bundle.schema_version,
            summaries.len(),
        ))
    }
}

async fn run_gateway(
    cli: &Cli,
    command: &GatewayCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        GatewayCommand::Health => gateway_health(cli, printer).await,
        GatewayCommand::Platforms => commands_extra::run_gateway_platforms(cli, printer),
        GatewayCommand::Serve {
            bind,
            port,
            web_dist_dir,
        } => {
            let resolved = web_dist_dir.clone().or_else(|| {
                let candidate = resolve_web_dist_dir(None);
                candidate.join("index.html").is_file().then_some(candidate)
            });
            serve_gateway(cli, bind.as_deref(), *port, resolved, printer).await
        }
    }
}

pub(crate) fn build_telegram_poller_config(
    allowed_users: &str,
    allowed_chats: &str,
    chat_restriction_configured: bool,
) -> HermesResult<TelegramPollerConfig> {
    if chat_restriction_configured && allowed_chats.split(',').all(|chat| chat.trim().is_empty()) {
        return Err(HermesError::Config(
            "TELEGRAM_ALLOWED_CHATS must contain at least one numeric Telegram chat ID when configured"
                .to_owned(),
        ));
    }
    TelegramPollerConfig::from_lists(allowed_users, allowed_chats)
}

fn telegram_bool_setting(secrets: &SecretScope, name: &str, default: bool) -> HermesResult<bool> {
    let Some(value) = secrets.get(name) else {
        return Ok(default);
    };
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(true),
        "0" | "false" => Ok(false),
        _ => Err(HermesError::Config(format!(
            "{name} must be one of 1, 0, true, or false"
        ))),
    }
}

pub(crate) fn apply_telegram_poller_env_settings(
    config: TelegramPollerConfig,
    secrets: &SecretScope,
) -> HermesResult<TelegramPollerConfig> {
    let private_only =
        telegram_bool_setting(secrets, "TELEGRAM_PRIVATE_ONLY", config.private_only)?;
    let allow_pairing =
        telegram_bool_setting(secrets, "TELEGRAM_ALLOW_PAIRING", config.allow_pairing)?;
    let reject_forwarded = telegram_bool_setting(
        secrets,
        "TELEGRAM_REJECT_FORWARDED",
        config.reject_forwarded,
    )?;
    let bot_username = secrets
        .get("TELEGRAM_BOT_USERNAME")
        .map(|value| value.as_str().to_owned());
    Ok(config
        .with_private_only(private_only)
        .with_allow_pairing(allow_pairing)
        .with_reject_forwarded(reject_forwarded)
        .with_bot_username(bot_username))
}

pub(crate) fn apply_gateway_env_settings(
    mut config: GatewayConfig,
    secrets: &SecretScope,
) -> GatewayConfig {
    config.whatsapp_phone_number_id = secrets
        .get("WHATSAPP_PHONE_NUMBER_ID")
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
        .or(config.whatsapp_phone_number_id);
    config.msgraph_tenant_id = secrets
        .get("MSGRAPH_TENANT_ID")
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
        .or(config.msgraph_tenant_id);
    config
}

fn gateway_secret_setting(secrets: &SecretScope, name: &str) -> Option<String> {
    secrets
        .get(name)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn gateway_bool_setting(secrets: &SecretScope, name: &str) -> HermesResult<Option<bool>> {
    let Some(value) = secrets.get(name) else {
        return Ok(None);
    };
    match value.as_str().trim().to_ascii_lowercase().as_str() {
        "1" | "true" => Ok(Some(true)),
        "0" | "false" => Ok(Some(false)),
        _ => Err(HermesError::Config(format!(
            "{name} must be one of 1, 0, true, or false"
        ))),
    }
}

pub(crate) fn resolve_gateway_a2a(
    config: &GatewayConfig,
    secrets: &SecretScope,
) -> HermesResult<Option<A2ARuntimeConfig>> {
    let mut a2a = config.a2a.clone();
    if let Some(enabled) = gateway_bool_setting(secrets, "HERMES_A2A_ENABLED")? {
        a2a.enabled = enabled;
    }
    if let Some(public_url) = gateway_secret_setting(secrets, "HERMES_A2A_PUBLIC_URL") {
        a2a.public_url = Some(public_url);
    }
    if let Some(agent_name) = gateway_secret_setting(secrets, "HERMES_A2A_AGENT_NAME") {
        a2a.agent_name = agent_name;
    }
    if let Some(agent_description) = gateway_secret_setting(secrets, "HERMES_A2A_AGENT_DESCRIPTION")
    {
        a2a.agent_description = agent_description;
    }
    let bearer_token = secrets.get("HERMES_A2A_BEARER_TOKEN");
    hermes_gateway::resolve_a2a_runtime_config(
        &a2a,
        bearer_token.as_ref().map(|value| value.as_str()),
    )
}

/// Directory under the profile home that stores cached inbound Telegram media.
const TELEGRAM_MEDIA_CACHE_DIR: &str = "telegram_media";

/// Default OpenAI-compatible speech-to-text endpoint.
const DEFAULT_TELEGRAM_STT_BASE_URL: &str = "https://api.openai.com";

/// Optional override for the OpenAI-compatible speech-to-text base URL.
const TELEGRAM_STT_BASE_URL_ENV: &str = "STT_OPENAI_BASE_URL";

/// Credential entries consulted, in order, for Telegram voice transcription.
const TELEGRAM_STT_API_KEY_ENVS: [&str; 2] = ["VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"];

/// Concrete voice transcriber attached to the production Telegram poller.
type GatewayTelegramVoiceTranscriber = Arc<HermesMediaVoiceTranscriber<OpenAiSttProvider>>;

/// Read a trimmed secret value while preserving an explicit empty override.
fn telegram_stt_setting(secrets: &SecretScope, name: &str) -> Option<String> {
    secrets
        .get_respecting_empty(name)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// Open the profile-scoped, quota-bounded cache for inbound Telegram media.
pub(crate) fn build_gateway_telegram_media_cache(
    environment: &Environment,
) -> HermesResult<Arc<TelegramMediaCache>> {
    let root = environment.home.root().join(TELEGRAM_MEDIA_CACHE_DIR);
    TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES)
        .map(Arc::new)
        .map_err(|error| {
            HermesError::Config(format!(
                "failed to open the Telegram media cache at '{}': {error}",
                root.display()
            ))
        })
}

/// Build the OpenAI-compatible voice transcriber when a credential is configured.
pub(crate) fn build_gateway_telegram_voice_transcriber(
    secrets: &SecretScope,
) -> HermesResult<Option<GatewayTelegramVoiceTranscriber>> {
    let Some(api_key) = TELEGRAM_STT_API_KEY_ENVS
        .into_iter()
        .find_map(|name| telegram_stt_setting(secrets, name))
    else {
        return Ok(None);
    };
    let base_url = telegram_stt_setting(secrets, TELEGRAM_STT_BASE_URL_ENV)
        .unwrap_or_else(|| DEFAULT_TELEGRAM_STT_BASE_URL.to_owned());
    let provider = OpenAiSttProvider::new(api_key, &base_url)?;
    Ok(Some(Arc::new(HermesMediaVoiceTranscriber::new(provider))))
}

/// Build the production Telegram outbound media guard.
///
/// The profile's `Arc<SecretScope>` is mandatory so arbitrary `.env` values are
/// re-checked inside every attachment; the same scope also carries the gateway
/// bearer/webhook values loaded from the profile environment. There is no
/// implicit empty production scope.
pub(crate) fn build_gateway_telegram_outbound_media_guard(
    workspace_root: &Path,
    hermes_home: Option<&HermesHome>,
    secrets: Arc<SecretScope>,
) -> HermesResult<Arc<OutboundMediaGuard>> {
    outbound_media_guard_for(workspace_root, hermes_home, secrets, None).map(Arc::new)
}

/// Construct the outbound-only Telegram poller when a bot token is configured.
async fn build_gateway_telegram_poller(
    environment: &Environment,
    runtime: &AgentRuntime,
    pairing_secret: &[u8],
    pairing: &Arc<Mutex<PairingGate>>,
    approval_broker: &Arc<GatewayApprovalBroker>,
    coordinator: &Arc<SessionTurnCoordinator>,
    controls: &Arc<TurnControls>,
) -> HermesResult<Option<Arc<TelegramPoller>>> {
    let Some(token) = environment.secrets.get("TELEGRAM_BOT_TOKEN") else {
        return Ok(None);
    };
    if token.trim().is_empty() {
        return Ok(None);
    }
    let allowed_users = environment
        .secrets
        .get("TELEGRAM_ALLOWED_USERS")
        .map_or_else(String::new, |value| value.as_str().to_owned());
    let allowed_chats_value = environment.secrets.get("TELEGRAM_ALLOWED_CHATS");
    let chat_restriction_configured = allowed_chats_value.is_some()
        || std::env::var_os("TELEGRAM_ALLOWED_CHATS").is_some()
        || std::env::var_os("TELEGRAM_ALLOWED_CHATS_FILE").is_some();
    let allowed_chats =
        allowed_chats_value.map_or_else(String::new, |value| value.as_str().to_owned());
    let mut poller_config = apply_telegram_poller_env_settings(
        build_telegram_poller_config(&allowed_users, &allowed_chats, chat_restriction_configured)?,
        environment.secrets.as_ref(),
    )?
    .with_offset_path(environment.home.root().join("telegram_offset"))
    .with_config_path(environment.home.config_file())
    .with_media_cache(build_gateway_telegram_media_cache(environment)?);
    poller_config = match build_gateway_telegram_voice_transcriber(environment.secrets.as_ref())? {
        Some(transcriber) => poller_config.with_voice_transcriber(transcriber),
        None => poller_config,
    };
    let outbound_media_guard = build_gateway_telegram_outbound_media_guard(
        &runtime.agent.agent_config().workspace_root,
        Some(&environment.home),
        Arc::clone(&environment.secrets),
    )?;
    poller_config = poller_config.with_outbound_media_guard(Arc::clone(&outbound_media_guard));
    let adapter = Arc::new(
        TelegramAdapter::new(
            token.as_str(),
            build_pairing_gate_from_secret(pairing_secret)?,
        )?
        .with_outbound_media_guard_shared(outbound_media_guard),
    );
    let poller = Arc::new(
        TelegramPoller::new(
            adapter,
            Arc::clone(&runtime.agent),
            Arc::clone(&runtime.store),
            Arc::clone(pairing),
            Arc::clone(approval_broker),
            poller_config,
        )
        .with_turn_controls(Arc::clone(controls))
        .with_coordinator(Arc::clone(coordinator)),
    );
    poller.validate_offset_store().await?;
    Ok(Some(poller))
}

pub(crate) fn build_slack_clicker_allowlist(
    secrets: &SecretScope,
) -> HermesResult<SlackClickerAllowlist> {
    let users = secrets
        .get_respecting_empty("SLACK_ALLOWED_USERS")
        .unwrap_or_default();
    let mut allowlist = SlackClickerAllowlist::new(users.split(','));
    if allowlist.allowed_users.is_empty() {
        return Err(HermesError::Config(
            "SLACK_ALLOWED_USERS must contain at least one Slack user ID when Socket Mode is enabled"
                .to_owned(),
        ));
    }
    if let Some(channels) = secrets.get_respecting_empty("SLACK_ALLOWED_CHANNELS") {
        allowlist = allowlist.with_channels(channels.split(','));
    }
    if let Some(teams) = secrets.get_respecting_empty("SLACK_ALLOWED_TEAMS") {
        allowlist = allowlist.with_teams(teams.split(','));
    }
    Ok(allowlist)
}

/// Construct the production Slack Socket Mode runner when an app token is configured.
pub(crate) fn build_gateway_slack_socket(
    secrets: &SecretScope,
    approval_broker: &Arc<GatewayApprovalBroker>,
) -> HermesResult<Option<Arc<SlackSocketRunner>>> {
    let Some(app_token) = secrets.get_respecting_empty("SLACK_APP_TOKEN") else {
        return Ok(None);
    };
    if app_token.trim().is_empty() {
        return Ok(None);
    }
    let allowlist = build_slack_clicker_allowlist(secrets)?;
    let approval_handler: Arc<dyn SlackActionHandler> =
        Arc::new(SlackApprovalActionHandler::new(Arc::clone(approval_broker)));
    let handlers = ["approve", "approve_session", "approve_always", "deny"]
        .into_iter()
        .map(|action_id| (action_id.to_owned(), Arc::clone(&approval_handler)))
        .collect();
    let dispatcher = Arc::new(SlackSocketDispatcher::new(
        allowlist,
        handlers,
        DEFAULT_MAX_SLACK_SEEN_ENVELOPES,
    ));
    let runner = SlackSocketRunner::new(secrecy::SecretString::from(app_token.trim()), dispatcher)?;
    Ok(Some(Arc::new(runner)))
}

/// Start the shared HTTP/WebSocket/Webhook gateway and cron scheduler until Ctrl+C.
pub(crate) async fn serve_gateway(
    cli: &Cli,
    bind: Option<&str>,
    port: Option<u16>,
    web_dist_dir: Option<PathBuf>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let effective_config = environment.effective_config(cli)?;
    let approval_broker = Arc::new(GatewayApprovalBroker::new());
    let approval_handler: Arc<dyn ApprovalHandler> =
        if effective_config.approval.mode == ApprovalMode::Yolo {
            Arc::new(AllowAllApprovalHandler)
        } else {
            Arc::clone(&approval_broker) as Arc<dyn ApprovalHandler>
        };
    let (runtime, cron_agent) = environment
        .build_agent_with_cron(cli, approval_handler)
        .await?;
    let mut config =
        apply_gateway_env_settings(runtime.config.gateway.clone(), environment.secrets.as_ref());
    if let Some(bind) = bind {
        if bind.trim().is_empty() {
            return Err(HermesError::Validation(
                "gateway bind address must not be empty".to_owned(),
            ));
        }
        config.bind = bind.to_owned();
    }
    if let Some(port) = port {
        config.port = port;
    }
    config_port_is_valid(config.port)?;
    let a2a = resolve_gateway_a2a(&config, environment.secrets.as_ref())?;
    let cron = Arc::new(
        CronScheduler::new(Arc::clone(&runtime.store), 4, MissedRunPolicy::RunOnce)?
            .with_secret_scope((*environment.secrets).clone()),
    );
    let (pairing_secret, pairing) = resolve_gateway_pairing(&environment)?;
    let coordinator = Arc::new(SessionTurnCoordinator::new());
    let controls = Arc::new(TurnControls::default());
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let telegram_poller = build_gateway_telegram_poller(
        &environment,
        &runtime,
        pairing_secret.as_ref(),
        &pairing,
        &approval_broker,
        &coordinator,
        &controls,
    )
    .await?;
    let slack_socket = build_gateway_slack_socket(environment.secrets.as_ref(), &approval_broker)?;
    drop(pairing_secret);
    let state = Arc::new(GatewayState {
        agent: Arc::clone(&runtime.agent),
        store: Arc::clone(&runtime.store),
        cron: Arc::clone(&cron),
        coordinator,
        controls,
        pairing: Arc::clone(&pairing),
        bearer_token: environment.secrets.get("HERMES_GATEWAY_BEARER_TOKEN"),
        webhook_secret: environment.secrets.get("HERMES_GATEWAY_WEBHOOK_SECRET"),
        whatsapp_app_secret: environment.secrets.get("WHATSAPP_APP_SECRET"),
        whatsapp_verify_token: environment.secrets.get("WHATSAPP_VERIFY_TOKEN"),
        msgraph_client_state: environment.secrets.get("MSGRAPH_CLIENT_STATE"),
        approval_broker: Some(Arc::clone(&approval_broker)),
        telegram_health: telegram_poller.as_ref().map(|poller| poller.health()),
        web_dist_dir: web_dist_dir.clone(),
        config: config.clone(),
    });
    let telegram_task = telegram_poller.map(|poller| {
        tracing::info!("starting outbound-only Telegram long-polling");
        tokio::spawn(poller.run(shutdown_rx.clone()))
    });
    let slack_task = slack_socket.map(|runner| {
        tracing::info!("starting Slack Socket Mode client");
        let shutdown = shutdown_rx.clone();
        tokio::spawn(async move { runner.run(shutdown).await })
    });
    let cron_task = tokio::spawn({
        let cron = Arc::clone(&cron);
        let shutdown = shutdown_rx.clone();
        let executor = Arc::new(AgentJobExecutor::new(&runtime, cron_agent));
        async move {
            cron.run_loop(executor, Duration::from_secs(5), shutdown)
                .await
        }
    });

    if !printer.json {
        if let Some(dir) = &web_dist_dir {
            printer.line(&format!(
                "Starting Hermes gateway + Web Dashboard ({}) on {}:{}; press Ctrl+C to stop.",
                dir.display(),
                config.bind,
                config.port
            ))?;
        } else {
            printer.line(&format!(
                "Starting Hermes gateway on {}:{}; press Ctrl+C to stop.",
                config.bind, config.port
            ))?;
        }
    }
    let hermes_home = Some(environment.home.root().to_path_buf());
    let server_task = if let Some(a2a) = a2a {
        tokio::spawn(hermes_gateway::serve_with_home_and_a2a(
            state,
            hermes_home,
            shutdown_rx,
            a2a,
        ))
    } else {
        tokio::spawn(hermes_gateway::serve_with_home(
            state,
            hermes_home,
            shutdown_rx,
        ))
    };
    run_gateway_supervised(
        server_task,
        cron_task,
        telegram_task,
        slack_task,
        shutdown_tx,
        tokio::signal::ctrl_c(),
        GATEWAY_SHUTDOWN_GRACE,
    )
    .await
}

/// Shared grace period allowed for gateway tasks to drain once shutdown starts.
const GATEWAY_SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

/// Bounded grace period spent awaiting aborted tasks after `GATEWAY_SHUTDOWN_GRACE`.
const GATEWAY_ABORT_GRACE: Duration = Duration::from_millis(500);

type GatewayTaskHandle = tokio::task::JoinHandle<HermesResult<()>>;
type GatewayTaskOutcome = Result<HermesResult<()>, tokio::task::JoinError>;

async fn run_gateway_supervised<F>(
    server_task: GatewayTaskHandle,
    cron_task: GatewayTaskHandle,
    mut telegram_task: Option<GatewayTaskHandle>,
    mut slack_task: Option<GatewayTaskHandle>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
    signal: F,
    grace: Duration,
) -> HermesResult<()>
where
    F: std::future::Future<Output = std::io::Result<()>>,
{
    let mut server_task = Some(server_task);
    let mut cron_task = Some(cron_task);
    let mut first_error = None;

    tokio::select! {
        biased;
        signal_result = signal => {
            if let Err(error) = signal_result {
                record_gateway_error(&mut first_error, Some(HermesError::from(error)));
            }
        }
        outcome = join_optional_task(&mut server_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("gateway server", outcome, shutdown_requested),
            );
        }
        outcome = join_optional_task(&mut cron_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("cron scheduler", outcome, shutdown_requested),
            );
        }
        outcome = join_optional_task(&mut telegram_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("Telegram poller", outcome, shutdown_requested),
            );
        }
        outcome = join_optional_task(&mut slack_task) => {
            let shutdown_requested = *shutdown_tx.borrow();
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit("Slack Socket Mode client", outcome, shutdown_requested),
            );
        }
    }

    let _ = shutdown_tx.send(true);
    let deadline = tokio::time::Instant::now().checked_add(grace);
    let mut aborted = Vec::new();
    for (name, task) in [
        ("gateway server", server_task),
        ("cron scheduler", cron_task),
        ("Telegram poller", telegram_task),
        ("Slack Socket Mode client", slack_task),
    ] {
        let Some(mut handle) = task else {
            continue;
        };
        if handle.is_finished() {
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit(name, handle.await, true),
            );
            continue;
        }
        let waited = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, &mut handle).await.ok(),
            None => Some((&mut handle).await),
        };
        if let Some(outcome) = waited {
            record_gateway_error(
                &mut first_error,
                classify_gateway_task_exit(name, outcome, true),
            );
        } else {
            handle.abort();
            aborted.push(handle);
            record_gateway_error(
                &mut first_error,
                Some(HermesError::Protocol(format!(
                    "{name} task did not exit within {}ms shutdown grace period",
                    grace.as_millis()
                ))),
            );
        }
    }

    if !aborted.is_empty() {
        let abort_deadline = tokio::time::Instant::now().checked_add(GATEWAY_ABORT_GRACE);
        for handle in aborted {
            if let Some(abort_deadline) = abort_deadline {
                let _ = tokio::time::timeout_at(abort_deadline, handle).await;
            } else {
                let _ = handle.await;
            }
        }
    }

    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

async fn join_optional_task(task: &mut Option<GatewayTaskHandle>) -> GatewayTaskOutcome {
    match task.as_mut() {
        Some(handle) => {
            let outcome = handle.await;
            *task = None;
            outcome
        }
        None => std::future::pending().await,
    }
}

fn classify_gateway_task_exit(
    name: &str,
    outcome: GatewayTaskOutcome,
    shutdown_requested: bool,
) -> Option<HermesError> {
    match outcome {
        Ok(Ok(())) if shutdown_requested => None,
        Ok(Ok(())) => Some(HermesError::Protocol(format!(
            "{name} task exited unexpectedly"
        ))),
        Ok(Err(error)) => Some(error),
        Err(error) => Some(HermesError::Protocol(format!(
            "{name} task failed: {error}"
        ))),
    }
}

fn record_gateway_error(slot: &mut Option<HermesError>, error: Option<HermesError>) {
    if let Some(error) = error {
        if slot.is_some() {
            tracing::warn!(%error, "additional gateway shutdown error");
        } else {
            *slot = Some(error);
        }
    }
}

fn config_port_is_valid(port: u16) -> HermesResult<()> {
    if port == 0 {
        Err(HermesError::Validation(
            "gateway port must be non-zero".to_owned(),
        ))
    } else {
        Ok(())
    }
}

fn resolve_pairing_secret(environment: &Environment) -> HermesResult<impl AsRef<[u8]>> {
    if let Some(secret) = environment.secrets.get("HERMES_PAIRING_SECRET") {
        return Ok(secret);
    }
    let mut generated = SecretScope::in_memory();
    generated.set(
        "HERMES_PAIRING_SECRET",
        format!("{}:{}", SessionId::generate(), SessionId::generate()),
    )?;
    generated
        .get("HERMES_PAIRING_SECRET")
        .ok_or_else(|| HermesError::Security("generated pairing secret is unavailable".to_owned()))
}

fn resolve_gateway_pairing(
    environment: &Environment,
) -> HermesResult<(impl AsRef<[u8]>, Arc<Mutex<PairingGate>>)> {
    let secret = resolve_pairing_secret(environment)?;
    let gate = build_pairing_gate_from_secret(secret.as_ref())?;
    Ok((secret, Arc::new(Mutex::new(gate))))
}

fn build_pairing_gate_from_secret(secret: &[u8]) -> HermesResult<PairingGate> {
    PairingGate::new(secret.to_vec())
}

async fn gateway_health(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let config = environment.effective_config(cli)?.gateway;
    config_port_is_valid(config.port)?;
    let host = if matches!(config.bind.as_str(), "0.0.0.0" | "::" | "[::]") {
        "127.0.0.1".to_owned()
    } else {
        config.bind
    };
    let host_header = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.clone()
    };
    let response = tokio::time::timeout(Duration::from_secs(3), async move {
        let mut stream = TcpStream::connect((host.as_str(), config.port)).await?;
        let request = format!(
            "GET /healthz HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\nAccept: application/json\r\n\r\n"
        );
        stream.write_all(request.as_bytes()).await?;
        let mut limited = stream.take(64 * 1024);
        let mut bytes = Vec::new();
        limited.read_to_end(&mut bytes).await?;
        Ok::<Vec<u8>, HermesError>(bytes)
    })
    .await
    .map_err(|_| HermesError::Timeout("gateway health check timed out".to_owned()))??;
    let response = String::from_utf8(response)
        .map_err(|_| HermesError::Protocol("gateway returned non-UTF-8 health data".to_owned()))?;
    let (head, body) = response.split_once("\r\n\r\n").ok_or_else(|| {
        HermesError::Protocol("gateway returned a malformed HTTP response".to_owned())
    })?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|status| status.parse::<u16>().ok())
        .ok_or_else(|| {
            HermesError::Protocol("gateway response lacked an HTTP status".to_owned())
        })?;
    if !(200..300).contains(&status) {
        return Err(HermesError::Provider(format!(
            "gateway health endpoint returned HTTP {status}"
        )));
    }
    let health: Value = serde_json::from_str(body).unwrap_or_else(|_| json!({ "raw": body }));
    let mut value = json!({ "status": "ok", "http_status": status, "health": health });
    redact_value(&mut value, &environment.secrets, None);
    if printer.json {
        printer.value(&value)
    } else {
        printer.text(&redact_display_text(body, &environment.secrets))
    }
}

async fn run_acp(cli: &Cli) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let runtime = environment.build_agent(cli).await?;
    let reader = tokio::io::BufReader::new(tokio::io::stdin());
    let writer = tokio::io::stdout();
    hermes_gateway::serve_acp_io_with_secrets(
        reader,
        writer,
        runtime.agent,
        Some(Arc::clone(&environment.secrets)),
    )
    .await
}

fn run_mcp(cli: &Cli, command: &McpCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    match command {
        McpCommand::List => run_mcp_list(cli, printer),
        McpCommand::Add(args) => run_mcp_add(cli, args, printer),
        McpCommand::Remove { name } => run_mcp_remove(cli, name, printer),
        McpCommand::Pin { name, tool, sha256 } => run_mcp_pin(cli, name, tool, sha256, printer),
        McpCommand::Unpin { name, tool } => run_mcp_unpin(cli, name, tool, printer),
    }
}

fn validate_mcp_server_name(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "MCP server name")?;
    if trimmed == "."
        || trimmed == ".."
        || !trimmed
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "invalid MCP server name: expected 1..=128 ASCII [A-Za-z0-9_.-] characters".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_transport(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "transport")?;
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "stdio" | "http" | "https" | "sse" => Ok(lower),
        _ => Err(HermesError::Validation(
            "invalid MCP transport: expected stdio, http, https, or sse".to_owned(),
        )),
    }
}

fn validate_mcp_command(raw: &str) -> HermesResult<String> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "MCP command must not contain control or bidi characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "MCP command must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_MCP_COMMAND_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP command must be at most {MAX_MCP_COMMAND_BYTES} bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_args(args: &[String]) -> HermesResult<Vec<String>> {
    if args.len() > MAX_MCP_ARGS {
        return Err(HermesError::Validation(format!(
            "MCP server accepts at most {MAX_MCP_ARGS} arguments"
        )));
    }
    for arg in args {
        if arg.len() > MAX_MCP_ARG_BYTES {
            return Err(HermesError::Validation(format!(
                "MCP argument must be at most {MAX_MCP_ARG_BYTES} bytes"
            )));
        }
        if arg
            .chars()
            .any(|character| character.is_control() || is_bidi_char(character))
        {
            return Err(HermesError::Validation(
                "MCP argument must not contain control or bidi characters".to_owned(),
            ));
        }
    }
    Ok(args.to_vec())
}

fn is_loopback_host(host: Option<&str>) -> bool {
    let Some(host) = host else {
        return false;
    };
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|inner| inner.strip_suffix(']'))
        .unwrap_or(host);
    unbracketed
        .parse::<std::net::IpAddr>()
        .is_ok_and(|addr| addr.to_canonical().is_loopback())
}

fn validate_mcp_url(raw: &str, transport: &str, allow_private: bool) -> HermesResult<String> {
    if raw
        .chars()
        .any(|character| character.is_control() || is_bidi_char(character))
    {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain control or bidi characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_MCP_URL_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP endpoint URL must be 1..={MAX_MCP_URL_BYTES} bytes"
        )));
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain whitespace".to_owned(),
        ));
    }
    let parsed = SsrfPolicy::validate_url(trimmed, allow_private).map_err(|_| {
        HermesError::Security("MCP endpoint URL rejected by SSRF policy".to_owned())
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain embedded credentials".to_owned(),
        ));
    }
    if parsed.query().is_some()
        || parsed.fragment().is_some()
        || trimmed.contains('?')
        || trimmed.contains('#')
    {
        return Err(HermesError::Validation(
            "MCP endpoint URL must not contain a query string or fragment".to_owned(),
        ));
    }
    let allows_plaintext =
        matches!(transport, "http" | "sse") && allow_private && is_loopback_host(parsed.host_str());
    if parsed.scheme() != "https" && !allows_plaintext {
        return Err(HermesError::Validation(
            "MCP endpoint URL must use https (plaintext http is only permitted for loopback with --allow-private)"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_bearer_token_env(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "bearer_token_env")?;
    let valid = trimmed
        .bytes()
        .next()
        .is_some_and(|byte| byte.is_ascii_uppercase() || byte == b'_')
        && trimmed
            .bytes()
            .skip(1)
            .all(|byte| byte.is_ascii_uppercase() || byte.is_ascii_digit() || byte == b'_');
    if !valid {
        return Err(HermesError::Validation(
            "invalid bearer_token_env: expected 1..=128 ASCII [A-Z_][A-Z0-9_]* characters"
                .to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn validate_mcp_pin_sha256(raw: &str) -> HermesResult<String> {
    let trimmed = validate_strict_identifier(raw, "sha256")?;
    let hex_part = trimmed
        .strip_prefix("sha256:")
        .or_else(|| trimmed.strip_prefix("SHA256:"))
        .unwrap_or(trimmed);
    if hex_part.len() != 64 || !hex_part.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(
            "invalid sha256 digest: expected 64 ASCII hex characters (optional sha256: prefix)"
                .to_owned(),
        ));
    }
    Ok(hex_part.to_ascii_lowercase())
}

fn validate_mcp_config_entry(
    config: &HermesConfig,
    name: &str,
    server: &McpServerConfig,
) -> HermesResult<()> {
    // Probe with `enabled = true` because `HermesConfig::validate` skips disabled MCP entries.
    let mut probe = config.clone();
    let mut enabled_server = server.clone();
    enabled_server.enabled = true;
    probe.mcp_servers.insert(name.to_owned(), enabled_server);
    probe.validate().map_err(|_| {
        HermesError::Validation(
            "MCP server configuration rejected (check transport and bearer_token_env allowlist)"
                .to_owned(),
        )
    })
}

fn save_mcp_config(environment: &Environment, config: &HermesConfig) -> HermesResult<()> {
    config
        .validate()
        .map_err(|_| HermesError::Validation("MCP server configuration is invalid".to_owned()))?;
    reject_symlink_or_nonregular_file(&environment.home.config_file(), "config file")?;
    environment
        .save_config(config)
        .map_err(|err| redact_cli_error(err, &environment.secrets))
}

fn run_mcp_list(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let servers: Vec<Value> = environment
        .config
        .mcp_servers
        .iter()
        .map(|(name, server)| {
            json!({
                "name": name,
                "transport": server.transport,
                "enabled": server.enabled,
                "has_command": server.command.is_some(),
                "argument_count": server.args.len(),
                "has_endpoint": server.url.is_some(),
                "pinned_tool_count": server.pinned_tool_hashes.len(),
            })
        })
        .collect();
    if printer.json {
        printer.value(&json!({ "count": servers.len(), "servers": servers }))
    } else if servers.is_empty() {
        printer.line("No MCP servers configured.")
    } else {
        for (name, server) in &environment.config.mcp_servers {
            printer.line(&format!(
                "{:<24} {:<8} {}  {} argument(s), {} pinned tool(s)",
                name,
                server.transport,
                if server.enabled {
                    "enabled"
                } else {
                    "disabled"
                },
                server.args.len(),
                server.pinned_tool_hashes.len()
            ))?;
        }
        Ok(())
    }
}

fn run_mcp_add(cli: &Cli, args: &McpAddArguments, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(&args.name)?;
    let transport = validate_mcp_transport(&args.transport)?;
    let is_stdio = transport == "stdio";
    let (command, command_args, url) = if is_stdio {
        if args.url.is_some() {
            return Err(HermesError::Validation(
                "--url is not allowed for stdio transport".to_owned(),
            ));
        }
        let raw_command = args.command.as_deref().ok_or_else(|| {
            HermesError::Validation("--command is required for stdio transport".to_owned())
        })?;
        let command = validate_mcp_command(raw_command)?;
        let validated_args = validate_mcp_args(&args.args)?;
        (Some(command), validated_args, None)
    } else {
        if args.command.is_some() || !args.args.is_empty() {
            return Err(HermesError::Validation(
                "--command and --arg are not allowed for HTTP/HTTPS/SSE transport".to_owned(),
            ));
        }
        let raw_url = args.url.as_deref().ok_or_else(|| {
            HermesError::Validation("--url is required for HTTP/HTTPS/SSE transport".to_owned())
        })?;
        let validated_url = validate_mcp_url(raw_url, &transport, args.allow_private)?;
        (None, Vec::new(), Some(validated_url))
    };
    let bearer_token_env = args
        .bearer_token_env
        .as_deref()
        .map(validate_mcp_bearer_token_env)
        .transpose()?;

    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    let mut config = environment.config.clone();
    let existed = config.mcp_servers.contains_key(&name);
    if existed && !args.overwrite {
        return Err(HermesError::Conflict(
            "MCP server already exists (pass --overwrite to replace)".to_owned(),
        ));
    }
    if !existed && config.mcp_servers.len() >= MAX_MCP_SERVERS {
        return Err(HermesError::Validation(format!(
            "cannot configure more than {MAX_MCP_SERVERS} MCP servers"
        )));
    }
    let server = McpServerConfig {
        transport,
        command,
        args: command_args,
        url,
        bearer_token_env,
        require_pinned_tools: args.require_pinned_tools,
        enabled: !args.disabled,
        allow_private: args.allow_private,
        ..McpServerConfig::default()
    };
    validate_mcp_config_entry(&config, &name, &server)?;
    config.mcp_servers.insert(name.clone(), server.clone());
    save_mcp_config(&environment, &config)?;

    let action = if existed { "updated" } else { "added" };
    let safe_name = scrub_cli_text(&name, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": action,
            "name": safe_name,
            "transport": server.transport,
            "enabled": server.enabled,
            "has_command": server.command.is_some(),
            "argument_count": server.args.len(),
            "has_endpoint": server.url.is_some(),
            "allow_private": server.allow_private,
            "require_pinned_tools": server.require_pinned_tools,
        }))
    } else {
        printer.line(&format!(
            "{action} MCP server {safe_name} (transport={}, enabled={}, args={}, has_endpoint={}).",
            server.transport,
            server.enabled,
            server.args.len(),
            server.url.is_some()
        ))
    }
}

fn run_mcp_remove(cli: &Cli, raw_name: &str, printer: &mut Printer<'_>) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    let mut config = environment.config.clone();
    if config.mcp_servers.remove(&name).is_none() {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    }
    save_mcp_config(&environment, &config)?;
    let safe_name = scrub_cli_text(&name, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "removed",
            "name": safe_name,
            "removed": true,
        }))
    } else {
        printer.line(&format!("Removed MCP server {safe_name}."))
    }
}

fn run_mcp_pin(
    cli: &Cli,
    raw_name: &str,
    raw_tool: &str,
    raw_sha256: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let tool = validate_strict_identifier(raw_tool, "tool name")?.to_owned();
    let sha256 = validate_mcp_pin_sha256(raw_sha256)?;
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    let mut config = environment.config.clone();
    let Some(server) = config.mcp_servers.get(&name).cloned() else {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    };
    let mut updated = server;
    if !updated.pinned_tool_hashes.contains_key(&tool)
        && updated.pinned_tool_hashes.len() >= MAX_MCP_SERVER_PINS
    {
        return Err(HermesError::Validation(format!(
            "cannot pin more than {MAX_MCP_SERVER_PINS} tools per MCP server"
        )));
    }
    updated
        .pinned_tool_hashes
        .insert(tool.clone(), sha256.clone());
    validate_mcp_config_entry(&config, &name, &updated)?;
    let pinned_count = updated.pinned_tool_hashes.len();
    config.mcp_servers.insert(name.clone(), updated);
    save_mcp_config(&environment, &config)?;
    let safe_name = scrub_cli_text(&name, &environment.secrets, true);
    let safe_tool = scrub_cli_text(&tool, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "pinned",
            "name": safe_name,
            "tool": safe_tool,
            "sha256": sha256,
            "pinned_tool_count": pinned_count,
        }))
    } else {
        printer.line(&format!(
            "Pinned tool {safe_tool} on MCP server {safe_name} ({pinned_count} pinned tool(s))."
        ))
    }
}

fn run_mcp_unpin(
    cli: &Cli,
    raw_name: &str,
    raw_tool: &str,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let _active = validate_active_profile_arg(cli)?;
    let name = validate_mcp_server_name(raw_name)?;
    let tool = validate_strict_identifier(raw_tool, "tool name")?.to_owned();
    let environment =
        Environment::load(cli).map_err(|err| redact_cli_error(err, &SecretScope::in_memory()))?;
    let mut config = environment.config.clone();
    let Some(server) = config.mcp_servers.get_mut(&name) else {
        return Err(HermesError::NotFound("MCP server not found".to_owned()));
    };
    if server.pinned_tool_hashes.remove(&tool).is_none() {
        return Err(HermesError::NotFound(
            "pinned tool not found on MCP server".to_owned(),
        ));
    }
    let pinned_count = server.pinned_tool_hashes.len();
    save_mcp_config(&environment, &config)?;
    let safe_name = scrub_cli_text(&name, &environment.secrets, true);
    let safe_tool = scrub_cli_text(&tool, &environment.secrets, true);
    if printer.json {
        printer.value(&json!({
            "action": "unpinned",
            "name": safe_name,
            "tool": safe_tool,
            "pinned_tool_count": pinned_count,
        }))
    } else {
        printer.line(&format!(
            "Unpinned tool {safe_tool} from MCP server {safe_name} ({pinned_count} pinned tool(s))."
        ))
    }
}

fn run_setup(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let home = resolve_home(cli)?;
    home.ensure_layout()?;
    let config_created = !home.config_file().exists();
    if config_created {
        HermesConfig::default().save_atomic(&home.config_file())?;
    } else {
        HermesConfig::load(&home.config_file())?;
    }
    let store = StateStore::open(&home.db_file())?;
    store.list_sessions(1, 0)?;
    let value = json!({
        "home": home.display_path(),
        "config": home.config_file(),
        "database": home.db_file(),
        "config_created": config_created,
        "database_verified": true,
    });
    if printer.json {
        printer.value(&value)
    } else {
        printer.line(&format!("Hermes profile '{}' is ready.", home.profile()))?;
        printer.line(&format!("Home: {}", home.display_path()))?;
        printer.line(&format!(
            "Config: {}{}",
            home.config_file().display(),
            if config_created {
                " (created)"
            } else {
                " (verified)"
            }
        ))?;
        printer.line(&format!(
            "Database: {} (verified)",
            home.db_file().display()
        ))
    }
}

fn run_theme(cli: &Cli, command: &ThemeCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    match command {
        ThemeCommand::List => {
            let selected = selected_theme(cli, &environment.config);
            let themes = [
                ThemeName::Dark,
                ThemeName::Light,
                ThemeName::HighContrastDark,
                ThemeName::HighContrastLight,
            ];
            if printer.json {
                printer.value(&json!({
                    "selected": selected.as_str(),
                    "themes": themes.map(ThemeName::as_str),
                }))
            } else {
                for theme in themes {
                    printer.line(&format!(
                        "{} {}{}",
                        if theme == selected { "*" } else { " " },
                        theme.as_str(),
                        match theme {
                            ThemeName::Dark => " — Obsidian violet dark",
                            ThemeName::Light => " — Clean light",
                            ThemeName::HighContrastDark => " — High-contrast dark (alias hc-dark)",
                            ThemeName::HighContrastLight =>
                                " — High-contrast light (alias hc-light)",
                        }
                    ))?;
                }
                Ok(())
            }
        }
        ThemeCommand::Set { theme } => {
            let mut config = environment.config.clone();
            config.display.theme = *theme;
            environment.save_config(&config)?;
            if printer.json {
                printer.value(&json!({ "updated": true, "theme": theme.as_str() }))
            } else {
                printer.line(&format!("Theme set to {}.", theme.as_str()))
            }
        }
        ThemeCommand::Preview => {
            let theme = selected_theme(cli, &environment.config);
            let palette = Palette::for_theme(theme, cli.effective_no_color());
            let roles = palette_roles(palette);
            if printer.json {
                let roles: Vec<Value> = roles
                    .iter()
                    .map(|(role, color)| json!({ "role": role, "color": color }))
                    .collect();
                printer.value(&json!({
                    "theme": theme.as_str(),
                    "no_color": palette.no_color,
                    "roles": roles,
                }))
            } else {
                printer.line(&format!("Theme: {}", theme.as_str()))?;
                for (role, color) in roles {
                    printer.line(&format!("{role:<22} {color}"))?;
                }
                Ok(())
            }
        }
    }
}

fn palette_roles(palette: Palette) -> [(&'static str, String); 14] {
    [
        ("canvas", format!("{:?}", palette.canvas)),
        ("inset", format!("{:?}", palette.inset)),
        ("surface", format!("{:?}", palette.surface)),
        ("elevated", format!("{:?}", palette.elevated)),
        ("text_primary", format!("{:?}", palette.text_primary)),
        ("text_secondary", format!("{:?}", palette.text_secondary)),
        ("text_muted", format!("{:?}", palette.text_muted)),
        ("border_subtle", format!("{:?}", palette.border_subtle)),
        ("accent_primary", format!("{:?}", palette.accent_primary)),
        ("accent_hover", format!("{:?}", palette.accent_hover)),
        ("ok", format!("{:?}", palette.ok)),
        ("warning", format!("{:?}", palette.warning)),
        ("danger", format!("{:?}", palette.danger)),
        ("info", format!("{:?}", palette.info)),
    ]
}

fn run_version(printer: &mut Printer<'_>) -> HermesResult<()> {
    let crates = workspace_crates();
    let value = json!({
        "name": "Hermes Agent",
        "version": env!("CARGO_PKG_VERSION"),
        "edition": "2024",
        "minimum_rust": env!("CARGO_PKG_RUST_VERSION"),
        "target": { "os": std::env::consts::OS, "arch": std::env::consts::ARCH },
        "build_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "generated_at": format_time(OffsetDateTime::now_utc()),
        "workspace_crates": crates.map(|(name, version)| json!({ "name": name, "version": version })),
    });
    if printer.json {
        return printer.value(&value);
    }
    printer.line(&format!("Hermes Rust {}", env!("CARGO_PKG_VERSION")))?;
    printer.line(&format!(
        "Edition 2024; minimum Rust {}; target {}-{}; {} build",
        env!("CARGO_PKG_RUST_VERSION"),
        std::env::consts::ARCH,
        std::env::consts::OS,
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    ))?;
    printer.line("Workspace crates:")?;
    for (name, version) in crates {
        printer.line(&format!("  {name:<20} {version}"))?;
    }
    Ok(())
}

fn workspace_crates() -> [(&'static str, &'static str); 17] {
    [
        ("hermes-core", hermes_core::CRATE_VERSION),
        ("hermes-storage", hermes_storage::CRATE_VERSION),
        ("hermes-security", hermes_security::CRATE_VERSION),
        ("hermes-providers", hermes_providers::CRATE_VERSION),
        ("hermes-skills", hermes_skills::CRATE_VERSION),
        ("hermes-terminal", hermes_terminal::CRATE_VERSION),
        ("hermes-tools", hermes_tools::CRATE_VERSION),
        ("hermes-browser", hermes_browser::CRATE_VERSION),
        ("hermes-media", hermes_media::CRATE_VERSION),
        ("hermes-sandbox", hermes_sandbox::CRATE_VERSION),
        ("hermes-ecosystem", hermes_ecosystem::CRATE_VERSION),
        ("hermes-agent", hermes_agent::CRATE_VERSION),
        ("hermes-cron", hermes_cron::CRATE_VERSION),
        ("hermes-gateway", hermes_gateway::CRATE_VERSION),
        ("hermes-platforms", hermes_platforms::CRATE_VERSION),
        ("hermes-tui", hermes_tui::CRATE_VERSION),
        ("hermes", env!("CARGO_PKG_VERSION")),
    ]
}

fn serializable_redacted<T: Serialize + ?Sized>(
    value: &T,
    secrets: &SecretScope,
) -> HermesResult<Value> {
    let mut value = serde_json::to_value(value)?;
    redact_value(&mut value, secrets, None);
    Ok(value)
}

fn mutation_result(printer: &mut Printer<'_>, action: &str, id: &str) -> HermesResult<()> {
    if printer.json {
        printer.value(&json!({ "result": action, "id": id }))
    } else {
        printer.line(&format!("{action}: {id}"))
    }
}

pub(crate) fn format_time(time: OffsetDateTime) -> String {
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        time.year(),
        u8::from(time.month()),
        time.day(),
        time.hour(),
        time.minute(),
        time.second()
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod command_security_tests {
    use clap::Parser;

    use super::*;

    fn kernel_temp_entries() -> BTreeSet<std::ffi::OsString> {
        std::fs::read_dir(std::env::temp_dir())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().starts_with("hermes-kernel-inspect"))
            .collect()
    }

    fn pairing_environment(configured_secret: Option<&str>) -> Environment {
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        if let Some(secret) = configured_secret {
            secrets.set("HERMES_PAIRING_SECRET", secret).unwrap();
        }
        Environment {
            home: hermes_core::HermesHome::resolve(Some(directory.path()), None).unwrap(),
            config: hermes_core::HermesConfig::default(),
            secrets: Arc::new(secrets),
        }
    }

    #[tokio::test]
    async fn tools_list_without_a_home_leaves_no_kernel_temp_directories() {
        let before = kernel_temp_entries();
        let test_root = tempfile::tempdir().unwrap();
        let missing_home = test_root.path().join("missing-home");
        let cli = Cli::try_parse_from([
            "hermes",
            "--home",
            missing_home.to_str().unwrap(),
            "--json",
            "tools",
            "list",
        ])
        .unwrap();

        let mut output = Vec::new();
        execute(&cli, &mut output).await.unwrap();
        assert!(serde_json::from_slice::<Value>(&output).is_ok());
        assert_eq!(kernel_temp_entries(), before);

        let first = TempKernelDir::new().unwrap();
        let second = TempKernelDir::new().unwrap();
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();
        assert_ne!(first_path, second_path);
        drop(first);
        drop(second);
        assert!(!first_path.exists());
        assert!(!second_path.exists());
    }

    #[test]
    fn ephemeral_pairing_secret_builds_both_gateway_gates() {
        let environment = pairing_environment(None);
        let secret = resolve_pairing_secret(&environment).unwrap();
        let secret_bytes: &[u8] = secret.as_ref();
        let secret_text = std::str::from_utf8(secret_bytes).unwrap();
        assert_eq!(secret_text.split(':').count(), 2);
        assert!(secret_text.split(':').all(|part| part.len() == 36));

        build_pairing_gate_from_secret(secret_bytes).unwrap();
        build_pairing_gate_from_secret(secret_bytes).unwrap();
        let another_invocation = resolve_pairing_secret(&environment).unwrap();
        let another_bytes: &[u8] = another_invocation.as_ref();
        assert_ne!(secret_bytes, another_bytes);
    }

    #[test]
    fn configured_pairing_secret_is_honored_by_both_gateway_gates() {
        let environment = pairing_environment(Some("explicit-pairing-secret"));
        let secret = resolve_pairing_secret(&environment).unwrap();
        let secret_bytes: &[u8] = secret.as_ref();
        assert_eq!(secret_bytes, b"explicit-pairing-secret");

        build_pairing_gate_from_secret(secret_bytes).unwrap();
        build_pairing_gate_from_secret(secret_bytes).unwrap();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod gateway_supervision_tests {
    use std::future::pending;

    use tokio::sync::{oneshot, watch};
    use tokio::time::{Instant, sleep, timeout};

    use super::*;

    fn spawn_cooperative(
        mut shutdown: watch::Receiver<bool>,
        delay: Duration,
    ) -> GatewayTaskHandle {
        tokio::spawn(async move {
            loop {
                if *shutdown.borrow_and_update() {
                    break;
                }
                if shutdown.changed().await.is_err() {
                    break;
                }
            }
            if !delay.is_zero() {
                sleep(delay).await;
            }
            Ok(())
        })
    }

    #[tokio::test]
    async fn clean_shutdown_signal_with_cooperative_tasks_returns_ok() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::from_millis(10));
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::from_millis(10));
        let telegram = Some(spawn_cooperative(shutdown_rx, Duration::from_millis(10)));
        let (sig_tx, sig_rx) = oneshot::channel::<()>();

        let run = tokio::spawn(run_gateway_supervised(
            server,
            cron,
            telegram,
            None,
            shutdown_tx,
            async move {
                let _ = sig_rx.await;
                Ok(())
            },
            Duration::from_millis(500),
        ));
        sig_tx.send(()).unwrap();
        timeout(Duration::from_secs(2), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn unexpected_cron_error_and_ok_exit_trigger_shutdown_and_return_err() {
        // Case 1: cron returns Err before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = tokio::spawn(async { Err(HermesError::Protocol("cron boom".to_owned())) });
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("cron boom"), "{err}");
        assert!(*shutdown_rx.borrow());

        // Case 2: cron unexpectedly returns Ok(()) before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = tokio::spawn(async { Ok(()) });
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("cron scheduler task exited unexpectedly"),
            "{err}"
        );
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn unexpected_telegram_error_and_panic_trigger_shutdown_and_return_err() {
        // Case 1: telegram returns Err before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let telegram = Some(tokio::spawn(async {
            Err(HermesError::Protocol("telegram boom".to_owned()))
        }));
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("telegram boom"), "{err}");
        assert!(*shutdown_rx.borrow());

        // Case 2: telegram panics before shutdown.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let telegram = Some(tokio::spawn(async {
            panic!("telegram panic");
        }));
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            err.to_string().contains("Telegram poller task failed"),
            "{err}"
        );
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn unexpected_slack_error_triggers_shutdown_and_returns_err() {
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let cron = spawn_cooperative(shutdown_rx.clone(), Duration::ZERO);
        let slack = Some(tokio::spawn(async {
            Err(HermesError::Protocol("slack boom".to_owned()))
        }));
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                None,
                slack,
                shutdown_tx,
                pending(),
                Duration::from_millis(500),
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(err.to_string().contains("slack boom"), "{err}");
        assert!(*shutdown_rx.borrow());
    }

    #[tokio::test]
    async fn wedged_server_or_cron_is_aborted_after_grace_and_returns_timeout_err() {
        struct DropFlag(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }

        let grace = Duration::from_millis(80);

        // Wedged server task must be aborted on expiry.
        let server_aborted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let server_flag = Arc::clone(&server_aborted);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = tokio::spawn(async move {
            let _guard = DropFlag(server_flag);
            pending::<HermesResult<()>>().await
        });
        let cron = spawn_cooperative(shutdown_rx, Duration::ZERO);
        let started = Instant::now();
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                None,
                None,
                shutdown_tx,
                async { Ok(()) },
                grace,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(server_aborted.load(std::sync::atomic::Ordering::SeqCst));
        assert!(
            err.to_string().contains("gateway server task did not exit"),
            "{err}"
        );

        // Wedged cron task + wedged telegram task share the single grace deadline.
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let server = spawn_cooperative(shutdown_rx, Duration::ZERO);
        let cron = tokio::spawn(async { pending::<HermesResult<()>>().await });
        let telegram = Some(tokio::spawn(async { pending::<HermesResult<()>>().await }));
        let started = Instant::now();
        let err = timeout(
            Duration::from_secs(2),
            run_gateway_supervised(
                server,
                cron,
                telegram,
                None,
                shutdown_tx,
                async { Ok(()) },
                grace,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            err.to_string().contains("cron scheduler task did not exit"),
            "{err}"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod a2a_wiring_tests {
    use super::*;

    const A2A_TOKEN: &str = "a2a-startup-wiring-token-123456";
    const A2A_URL: &str = "https://agent.example.invalid/a2a";

    #[test]
    fn config_enabled_a2a_requires_scoped_token_and_public_url() {
        let mut config = GatewayConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(resolve_gateway_a2a(&config, &secrets).unwrap().is_none());

        config.a2a.enabled = true;
        config.a2a.public_url = Some(A2A_URL.to_owned());
        assert!(matches!(
            resolve_gateway_a2a(&config, &secrets).unwrap_err(),
            HermesError::Security(_)
        ));

        secrets.set("HERMES_A2A_BEARER_TOKEN", A2A_TOKEN).unwrap();
        let resolved = resolve_gateway_a2a(&config, &secrets).unwrap().unwrap();
        assert_eq!(resolved.card.url, A2A_URL);
        assert_eq!(resolved.card.authentication.schemes, ["Bearer"]);
        assert!(!format!("{:?}", resolved.auth).contains(A2A_TOKEN));
    }

    #[test]
    fn env_overrides_enable_a2a_and_fail_closed_on_invalid_boolean() {
        let config = GatewayConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_A2A_ENABLED", "1").unwrap();
        secrets.set("HERMES_A2A_PUBLIC_URL", A2A_URL).unwrap();
        secrets.set("HERMES_A2A_BEARER_TOKEN", A2A_TOKEN).unwrap();
        assert!(resolve_gateway_a2a(&config, &secrets).unwrap().is_some());

        secrets.set("HERMES_A2A_ENABLED", "yes").unwrap();
        assert!(matches!(
            resolve_gateway_a2a(&config, &secrets).unwrap_err(),
            HermesError::Config(_)
        ));
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cli_parity_tests {
    use clap::Parser;
    use hermes_core::{HermesHome, TokenUsage, ToolCall};
    use hermes_cron::{JobDispatchResult, JobFuture};
    use hermes_storage::CronJobRecord;

    use super::*;

    const PROFILE_NAME: &str = "hp12d-test";
    const OPAQUE_SECRET: &str = "opaque-hp12d-vault-948271";
    const PATTERN_SECRET: &str = "sk-proj-1234567890abcdefghijklmnop";

    struct StubCronExecutor {
        reply: String,
    }

    impl JobExecutor for StubCronExecutor {
        fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
            let reply = self.reply.clone();
            let job_id = job.id;
            Box::pin(async move {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: format!("completed {job_id}: {reply}"),
                })
            })
        }
    }

    fn seed_test_profile() -> (tempfile::TempDir, HermesHome, Arc<StateStore>) {
        let dir = tempfile::tempdir().unwrap();
        let home = HermesHome::resolve(Some(dir.path()), Some(PROFILE_NAME)).unwrap();
        home.ensure_layout().unwrap();
        let env_path = home.env_file();
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut env_file = opts.open(&env_path).unwrap();
        writeln!(env_file, "OPENAI_API_KEY={OPAQUE_SECRET}").unwrap();
        drop(env_file);
        let store = Arc::new(StateStore::open(&home.db_file()).unwrap());
        (dir, home, store)
    }

    fn insert_sample_session(store: &StateStore, id: &str, title: &str, model: &str) {
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&SessionMetadata {
                id: SessionId(id.to_owned()),
                title: title.to_owned(),
                platform: "cli".to_owned(),
                provider: "openai".to_owned(),
                model: model.to_owned(),
                cwd: String::new(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
            })
            .unwrap();
    }

    fn test_cli(home: &tempfile::TempDir, extra_args: &[&str]) -> Cli {
        let mut argv = vec![
            "hermes".to_owned(),
            "--home".to_owned(),
            home.path().to_str().unwrap().to_owned(),
            "--profile".to_owned(),
            PROFILE_NAME.to_owned(),
        ];
        argv.extend(extra_args.iter().map(|arg| (*arg).to_owned()));
        Cli::try_parse_from(argv).unwrap()
    }

    #[test]
    fn cli_parses_status_cron_run_and_sessions_fork_export() {
        let status_cli = Cli::try_parse_from(["hermes", "--json", "status"]).unwrap();
        assert!(status_cli.json);
        assert!(matches!(status_cli.command, Some(Command::Status)));

        let cron_cli = Cli::try_parse_from(["hermes", "cron", "run", "job-42"]).unwrap();
        assert!(matches!(
            cron_cli.command,
            Some(Command::Cron(CronCommand::Run { ref id })) if id == "job-42"
        ));

        let fork_cli =
            Cli::try_parse_from(["hermes", "sessions", "fork", "sess-1", "--title", "branch"])
                .unwrap();
        assert!(matches!(
            fork_cli.command,
            Some(Command::Sessions(SessionsCommand::Fork { ref id, ref title }))
                if id == "sess-1" && title.as_deref() == Some("branch")
        ));

        let export_cli = Cli::try_parse_from([
            "hermes",
            "sessions",
            "export",
            "sess-1",
            "--format",
            "markdown",
            "--output",
            "/tmp/out.md",
        ])
        .unwrap();
        assert!(matches!(
            export_cli.command,
            Some(Command::Sessions(SessionsCommand::Export {
                ref id,
                format: SessionExportFormat::Markdown,
                ref output,
            })) if id == "sess-1" && output.as_deref() == Some(Path::new("/tmp/out.md"))
        ));

        let default_export =
            Cli::try_parse_from(["hermes", "sessions", "export", "sess-1"]).unwrap();
        assert!(matches!(
            default_export.command,
            Some(Command::Sessions(SessionsCommand::Export {
                format: SessionExportFormat::Json,
                output: None,
                ..
            }))
        ));

        assert!(
            Cli::try_parse_from(["hermes", "sessions", "export", "sess-1", "--format", "yaml"])
                .is_err()
        );
    }

    #[tokio::test]
    async fn status_command_reports_counts_and_redacts_secrets() {
        let (dir, home, store) = seed_test_profile();
        insert_sample_session(&store, "s1", "First", "gpt-5");
        insert_sample_session(&store, "s2", "Second", "gpt-5");

        let scheduler =
            CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce).unwrap();
        scheduler
            .create_job("daily", "0 * * * *", "check status", "cli", None)
            .unwrap();
        let paused = scheduler
            .create_job("weekly", "0 0 * * 0", "archive logs", "cli", None)
            .unwrap();
        scheduler.set_enabled(&paused.id, false).unwrap();

        let skill_dir = home.skills_dir().join("sample-skill");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: sample-skill\ndescription: Sample skill.\n---\n# Sample\n",
        )
        .unwrap();

        let leaky_model = format!("gpt-{OPAQUE_SECRET}-{PATTERN_SECRET}");
        let json_cli = test_cli(&dir, &["--json", "--model", &leaky_model, "status"]);
        let env = Environment::load(&json_cli).unwrap();
        let expected_skills = env.skills().discover().unwrap().len();
        assert!(expected_skills >= 1);

        let mut json_buf = Vec::new();
        execute(&json_cli, &mut json_buf).await.unwrap();
        let json_text = String::from_utf8(json_buf).unwrap();
        assert!(!json_text.contains(OPAQUE_SECRET), "{json_text}");
        assert!(!json_text.contains(PATTERN_SECRET), "{json_text}");
        let report: Value = serde_json::from_str(&json_text).unwrap();
        assert_eq!(report["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(report["profile"], PROFILE_NAME);
        assert_eq!(report["session_count"], 2);
        assert_eq!(report["cron_jobs_total"], 2);
        assert_eq!(report["cron_jobs_enabled"], 1);
        assert_eq!(report["skills_count"], expected_skills);
        assert!(report["memory_enabled"].is_boolean());

        let text_cli = test_cli(&dir, &["--model", &leaky_model, "status"]);
        let mut text_buf = Vec::new();
        execute(&text_cli, &mut text_buf).await.unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert!(!text_out.contains(OPAQUE_SECRET), "{text_out}");
        assert!(!text_out.contains(PATTERN_SECRET), "{text_out}");
        assert!(text_out.contains("sessions: 2"), "{text_out}");
        assert!(text_out.contains("cron jobs: 2 (1 enabled)"), "{text_out}");
    }

    #[tokio::test]
    async fn sessions_fork_validates_and_copies_messages() {
        let (dir, _home, store) = seed_test_profile();
        insert_sample_session(&store, "src-1", "Original", "gpt-5");
        store
            .append_message(&SessionId("src-1".to_owned()), &Message::user("hello"))
            .unwrap();
        store
            .append_message(
                &SessionId("src-1".to_owned()),
                &Message::assistant("world", None, Vec::new()),
            )
            .unwrap();

        let too_long = "a".repeat(MAX_FORK_TITLE_CHARS + 1);
        for bad_title in ["   ", "bad\x1btitle", "bad\u{202E}title", too_long.as_str()] {
            let cli = test_cli(&dir, &["sessions", "fork", "src-1", "--title", bad_title]);
            let mut buf = Vec::new();
            let err = execute(&cli, &mut buf).await.unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
        }

        let missing_cli = test_cli(&dir, &["sessions", "fork", "does-not-exist"]);
        let mut buf = Vec::new();
        let missing_err = execute(&missing_cli, &mut buf).await.unwrap_err();
        assert!(
            matches!(missing_err, HermesError::NotFound(_)),
            "{missing_err}"
        );

        let ok_cli = test_cli(
            &dir,
            &[
                "--json",
                "sessions",
                "fork",
                "src-1",
                "--title",
                "  branch  ",
            ],
        );
        let mut ok_buf = Vec::new();
        execute(&ok_cli, &mut ok_buf).await.unwrap();
        let parsed: Value = serde_json::from_slice(&ok_buf).unwrap();
        let forked_id = parsed["id"].as_str().unwrap();
        assert_ne!(forked_id, "src-1");
        assert_eq!(parsed["title"], "branch");
        assert_eq!(parsed["message_count"], 2);
        let forked_msgs = store
            .load_messages(&SessionId(forked_id.to_owned()))
            .unwrap();
        assert_eq!(forked_msgs.len(), 2);
    }

    #[tokio::test]
    async fn sessions_export_redacts_and_supports_stdout() {
        let (dir, _home, store) = seed_test_profile();
        let title = format!("Chat {OPAQUE_SECRET}");
        let model = format!("gpt-{PATTERN_SECRET}");
        insert_sample_session(&store, "exp-1", &title, &model);
        let (opaque_head, opaque_tail) = OPAQUE_SECRET.split_at(10);
        let mut args = serde_json::Map::new();
        args.insert("api_key".to_owned(), json!("raw-api-key-value"));
        args.insert("api\u{202E}_key".to_owned(), json!("raw-split-key-secret"));
        args.insert("note".to_owned(), json!(format!("use {PATTERN_SECRET}")));
        args.insert(format!("hdr-{OPAQUE_SECRET}"), json!("v1"));
        args.insert(format!("hdr-{PATTERN_SECRET}"), json!("v2"));
        args.insert(
            "bidi".to_owned(),
            json!(format!("{opaque_head}\u{202E}{opaque_tail}")),
        );
        args.insert(
            "nul".to_owned(),
            json!(format!("{opaque_head}\0{opaque_tail}")),
        );
        store
            .append_message(
                &SessionId("exp-1".to_owned()),
                &Message::user(format!("line1\nline2 token is {OPAQUE_SECRET}")),
            )
            .unwrap();
        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "fetch".to_owned(),
            arguments: Value::Object(args),
        };
        store
            .append_message(
                &SessionId("exp-1".to_owned()),
                &Message::assistant("done", None, vec![call]),
            )
            .unwrap();

        let missing_cli = test_cli(&dir, &["sessions", "export", "missing-id"]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let out_dir = tempfile::tempdir().unwrap();
        let json_path = out_dir.path().join("export.json");
        let md_path = out_dir.path().join("export.md");

        for (fmt, path) in [("json", &json_path), ("markdown", &md_path)] {
            let cli = test_cli(
                &dir,
                &[
                    "sessions",
                    "export",
                    "exp-1",
                    "--format",
                    fmt,
                    "--output",
                    path.to_str().unwrap(),
                ],
            );
            let mut out = Vec::new();
            execute(&cli, &mut out).await.unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = fs::symlink_metadata(path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }
            let content = fs::read_to_string(path).unwrap();
            assert!(!content.contains(OPAQUE_SECRET), "{content}");
            assert!(!content.contains(PATTERN_SECRET), "{content}");
            assert!(!content.contains("raw-api-key-value"), "{content}");
            assert!(!content.contains("raw-split-key-secret"), "{content}");
            assert!(!content.contains(opaque_head), "{content}");
            assert!(!content.contains(opaque_tail), "{content}");
            assert!(!content.contains('\u{202E}'), "{content}");
            assert!(!content.contains('\0'), "{content}");
            assert!(!content.contains("\\u0000"), "{content}");
        }

        let json_doc: Value =
            serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
        assert_eq!(json_doc["session"]["id"], "exp-1");
        assert_eq!(json_doc["session"]["platform"], "cli");
        assert_eq!(json_doc["session"]["message_count"], 2);
        assert_eq!(json_doc["messages"].as_array().unwrap().len(), 2);
        assert_eq!(
            json_doc["messages"][1]["tool_calls"][0]["arguments"]["api_key"],
            "[REDACTED]"
        );
        let md_doc = fs::read_to_string(&md_path).unwrap();
        assert!(md_doc.starts_with("# Chat "), "{md_doc}");
        assert!(md_doc.contains("line1\nline2"), "{md_doc}");
        assert!(md_doc.contains("**user**"), "{md_doc}");
        assert!(md_doc.contains("**assistant**"), "{md_doc}");

        let stdout_cli = test_cli(&dir, &["sessions", "export", "exp-1", "--format", "json"]);
        let mut stdout_buf = Vec::new();
        execute(&stdout_cli, &mut stdout_buf).await.unwrap();
        let stdout_text = String::from_utf8(stdout_buf).unwrap();
        assert!(!stdout_text.contains(OPAQUE_SECRET));
        let stdout_doc: Value = serde_json::from_str(&stdout_text).unwrap();
        assert_eq!(stdout_doc["session"]["id"], "exp-1");
    }

    #[tokio::test]
    async fn sessions_export_refuses_symlinks_and_missing_parent() {
        let (dir, _home, store) = seed_test_profile();
        insert_sample_session(&store, "exp-2", "Safe", "gpt-5");

        let out_dir = tempfile::tempdir().unwrap();
        let missing_parent = out_dir.path().join("nope").join("out.json");
        let missing_cli = test_cli(
            &dir,
            &[
                "sessions",
                "export",
                "exp-2",
                "--output",
                missing_parent.to_str().unwrap(),
            ],
        );
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let real_sub = out_dir.path().join("real-sub");
        fs::create_dir(&real_sub).unwrap();
        let trailing_new = format!("{}/newfile/", out_dir.path().display());
        for bad_target in [trailing_new.as_str(), real_sub.to_str().unwrap()] {
            let cli = test_cli(
                &dir,
                &["sessions", "export", "exp-2", "--output", bad_target],
            );
            let mut err_buf = Vec::new();
            let err = execute(&cli, &mut err_buf).await.unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
        }

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let victim = out_dir.path().join("victim.txt");
            fs::write(&victim, "keep-me").unwrap();
            let link_path = out_dir.path().join("link.json");
            symlink(&victim, &link_path).unwrap();

            let dangling = out_dir.path().join("dangling.json");
            symlink(out_dir.path().join("ghost.txt"), &dangling).unwrap();

            let link_sub = out_dir.path().join("link-sub");
            symlink(&real_sub, &link_sub).unwrap();
            let under_link_sub = link_sub.join("out.json");
            let dot_under_link = format!("{}/./out.json", link_sub.display());
            let trailing_link_dir = format!("{}/", link_sub.display());
            let trailing_link_dot = format!("{}/./", link_sub.display());

            for bad_path in [
                link_path.to_str().unwrap(),
                dangling.to_str().unwrap(),
                under_link_sub.to_str().unwrap(),
                dot_under_link.as_str(),
                trailing_link_dir.as_str(),
                trailing_link_dot.as_str(),
            ] {
                let cli = test_cli(&dir, &["sessions", "export", "exp-2", "--output", bad_path]);
                let mut err_buf = Vec::new();
                let err = execute(&cli, &mut err_buf).await.unwrap_err();
                assert!(matches!(err, HermesError::Security(_)), "{err}");
            }
            assert_eq!(fs::read_to_string(&victim).unwrap(), "keep-me");
            assert!(!out_dir.path().join("ghost.txt").exists());
        }

        let leftover: Vec<_> = fs::read_dir(out_dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".hermes-export-")
            })
            .collect();
        assert_eq!(leftover.len(), 0);
    }

    #[test]
    fn normalize_parent_terminates_for_roots_and_dot_segments() {
        for (input, expected) in [
            ("/", "/"),
            ("///", "/"),
            ("/.", "/"),
            ("/./", "/"),
            ("/link/./", "/link"),
            ("./", "."),
            (".", "."),
        ] {
            assert_eq!(
                normalize_parent_for_lstat(Path::new(input)),
                PathBuf::from(expected),
                "input={input:?}"
            );
        }
        assert!(matches!(
            write_private_atomic(Path::new("/"), b"x").unwrap_err(),
            HermesError::Validation(_)
        ));
    }

    #[tokio::test]
    async fn cron_run_rejects_missing_or_blank_and_redacts_summary() {
        let (dir, _home, store) = seed_test_profile();
        let blank_cli = test_cli(&dir, &["cron", "run", "   "]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&blank_cli, &mut buf).await.unwrap_err(),
            HermesError::Validation(_)
        ));

        let missing_cli = test_cli(&dir, &["cron", "run", "no-such-job"]);
        let mut buf = Vec::new();
        assert!(matches!(
            execute(&missing_cli, &mut buf).await.unwrap_err(),
            HermesError::NotFound(_)
        ));

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let executor: Arc<dyn JobExecutor> = Arc::new(StubCronExecutor {
            reply: format!("used {OPAQUE_SECRET} and {PATTERN_SECRET}"),
        });
        let scheduler = CronScheduler::new(Arc::clone(&store), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets.clone())
            .with_executor(executor);
        let raw_prompt = "TOP_SECRET_RAW_CRON_PROMPT_991";
        let job = scheduler
            .create_job("nightly", "0 0 * * *", raw_prompt, "cli", None)
            .unwrap();

        let mut json_buf = Vec::new();
        let mut json_printer = Printer::new(&mut json_buf, true);
        run_cron_job_now(&scheduler, &job.id, &secrets, &mut json_printer)
            .await
            .unwrap();
        let json_out = String::from_utf8(json_buf).unwrap();
        assert!(!json_out.contains(OPAQUE_SECRET), "{json_out}");
        assert!(!json_out.contains(PATTERN_SECRET), "{json_out}");
        assert!(!json_out.contains(raw_prompt), "{json_out}");
        let parsed: Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed["job_id"], job.id);
        assert_eq!(parsed["status"], "success");

        let mut text_buf = Vec::new();
        let mut text_printer = Printer::new(&mut text_buf, false);
        run_cron_job_now(&scheduler, &job.id, &secrets, &mut text_printer)
            .await
            .unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert!(!text_out.contains(OPAQUE_SECRET), "{text_out}");
        assert!(!text_out.contains(PATTERN_SECRET), "{text_out}");
        assert!(!text_out.contains(raw_prompt), "{text_out}");
        assert!(text_out.contains(&job.id), "{text_out}");
    }

    #[test]
    fn cli_parses_sessions_compress_checkpoints_and_hooks() {
        let compress_cli =
            Cli::try_parse_from(["hermes", "--json", "sessions", "compress", "sess-9"]).unwrap();
        assert!(compress_cli.json);
        assert!(matches!(
            compress_cli.command,
            Some(Command::Sessions(SessionsCommand::Compress { ref id })) if id == "sess-9"
        ));

        let list_cli = Cli::try_parse_from(["hermes", "checkpoints", "list", "sess-9"]).unwrap();
        assert!(matches!(
            list_cli.command,
            Some(Command::Checkpoints(CheckpointsCommand::List { ref session_id }))
                if session_id == "sess-9"
        ));

        let rollback_latest =
            Cli::try_parse_from(["hermes", "checkpoints", "rollback", "sess-9"]).unwrap();
        assert!(matches!(
            rollback_latest.command,
            Some(Command::Checkpoints(CheckpointsCommand::Rollback {
                ref session_id,
                checkpoint_id: None,
            })) if session_id == "sess-9"
        ));

        let rollback_specific =
            Cli::try_parse_from(["hermes", "checkpoints", "rollback", "sess-9", "1-0"]).unwrap();
        assert!(matches!(
            rollback_specific.command,
            Some(Command::Checkpoints(CheckpointsCommand::Rollback {
                ref session_id,
                ref checkpoint_id,
            })) if session_id == "sess-9" && checkpoint_id.as_deref() == Some("1-0")
        ));

        let hooks_cli = Cli::try_parse_from(["hermes", "--json", "hooks"]).unwrap();
        assert!(hooks_cli.json);
        assert!(matches!(hooks_cli.command, Some(Command::Hooks)));
    }

    #[tokio::test]
    async fn sessions_compress_validates_id_checks_missing_and_renders_counts_only() {
        let (dir, home, store) = seed_test_profile();

        for bad in ["", "   ", "sess\x001", "sess\u{202e}1"] {
            let cli = test_cli(&dir, &["sessions", "compress", bad]);
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&cli, &mut buf).await.unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        let missing_id = format!("missing-{OPAQUE_SECRET}");
        let missing_cli = test_cli(&dir, &["sessions", "compress", &missing_id]);
        let mut buf = Vec::new();
        let err = execute(&missing_cli, &mut buf).await.unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));
        assert!(!err.to_string().contains(OPAQUE_SECRET), "{err}");

        // Exercise real `run_session_compress` with a deterministic 1-message session (no network).
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let secrets = Arc::new(secrets);
        let workspace = dir.path().join("ws");
        fs::create_dir_all(&workspace).unwrap();
        insert_sample_session(&store, "sess-compact", "Compact test", "hermes");
        let agent = AIAgent::new(
            hermes_agent::AgentConfig {
                config: HermesConfig::default(),
                context_window: 128_000,
                workspace_root: workspace.clone(),
                home: home.clone(),
            },
            Arc::new(hermes_providers::types::MockProvider::new(Vec::new())),
            Arc::new(hermes_tools::build_default_registry()),
            Arc::clone(&store),
            Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            Arc::clone(&secrets),
            Arc::new(DenyAllApprovalHandler),
            Arc::new(hermes_terminal::LocalTerminal::new(workspace.clone())),
            Arc::new(hermes_terminal::BackgroundProcessRegistry::new(&workspace)),
            Vec::new(),
        )
        .unwrap();

        let mut json_buf = Vec::new();
        let mut json_printer = Printer::new(&mut json_buf, true);
        run_session_compress(
            &agent,
            &SessionId("sess-compact".to_owned()),
            &secrets,
            &mut json_printer,
        )
        .await
        .unwrap();
        let parsed: Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(parsed["session_id"], "sess-compact");
        assert_eq!(parsed["compressed"], false);
        assert_eq!(parsed["before_messages"], 0);
        assert_eq!(parsed["after_messages"], 0);
        assert!(parsed.get("note").is_none());

        let mut text_buf = Vec::new();
        let mut text_printer = Printer::new(&mut text_buf, false);
        render_compression_outcome("sess-compact", true, 12, 4, &secrets, &mut text_printer)
            .unwrap();
        assert_eq!(
            String::from_utf8(text_buf).unwrap().trim(),
            "Compacted session sess-compact: 12 -> 4 messages."
        );

        let mut noop_buf = Vec::new();
        let mut noop_printer = Printer::new(&mut noop_buf, false);
        render_compression_outcome("sess-compact", false, 2, 2, &secrets, &mut noop_printer)
            .unwrap();
        assert_eq!(
            String::from_utf8(noop_buf).unwrap().trim(),
            "Session sess-compact did not require compaction (2 messages)."
        );
    }

    #[tokio::test]
    async fn checkpoints_reject_invalid_ids_and_unconfigured_or_empty() {
        let (dir, home, _store) = seed_test_profile();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();

        // Reject blank and control/bidi session IDs and checkpoint IDs.
        for bad_session in ["", "   ", "sess\n1", "sess\u{202e}1"] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_list(None, &workspace, bad_session, &secrets, &mut printer)
                    .await
                    .unwrap_err(),
                HermesError::Validation(_)
            ));
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_rollback(
                    None,
                    &workspace,
                    bad_session,
                    None,
                    &secrets,
                    &mut printer,
                )
                .await
                .unwrap_err(),
                HermesError::Validation(_)
            ));
        }
        for bad_cp in ["", "   ", "1-0\n", "1-0\x00", "1-0\u{202e}"] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_checkpoints_rollback(
                    None,
                    &workspace,
                    "sess-cp",
                    Some(bad_cp),
                    &secrets,
                    &mut printer,
                )
                .await
                .unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        // Unconfigured checkpoints manager fails closed with Validation.
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_list(None, &workspace, "sess-cp", &secrets, &mut printer)
                .await
                .unwrap_err(),
            HermesError::Validation(_)
        ));
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_rollback(None, &workspace, "sess-cp", None, &secrets, &mut printer)
                .await
                .unwrap_err(),
            HermesError::Validation(_)
        ));

        // Empty manager returns empty list and NotFound rollback without creating store dirs.
        let manager =
            CheckpointManager::new(home.root().to_path_buf(), DEFAULT_MAX_CHECKPOINTS).unwrap();
        let mut empty_text = Vec::new();
        let mut printer = Printer::new(&mut empty_text, false);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        assert_eq!(
            String::from_utf8(empty_text).unwrap().trim(),
            "No checkpoints found for session sess-cp."
        );
        let mut empty_json = Vec::new();
        let mut printer = Printer::new(&mut empty_json, true);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let parsed_empty: Value = serde_json::from_slice(&empty_json).unwrap();
        assert_eq!(parsed_empty["count"], 0);
        assert_eq!(parsed_empty["checkpoints"].as_array().unwrap().len(), 0);
        let mut buf = Vec::new();
        let mut printer = Printer::new(&mut buf, false);
        assert!(matches!(
            run_checkpoints_rollback(
                Some(&manager),
                &workspace,
                "sess-cp",
                None,
                &secrets,
                &mut printer,
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));
        assert!(!home.root().join("checkpoints").exists());
    }

    #[tokio::test]
    async fn checkpoints_list_sorts_redacts_and_rolls_back_real_snapshots() {
        let (dir, home, _store) = seed_test_profile();
        let workspace = dir.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", OPAQUE_SECRET).unwrap();
        let manager =
            CheckpointManager::new(home.root().to_path_buf(), DEFAULT_MAX_CHECKPOINTS).unwrap();

        // Real shadow-git snapshots: verify ordering, path/secret redaction, and rollback.
        let note_file = workspace.join("note.txt");
        fs::write(&note_file, "v1\n").unwrap();
        let cp1 = manager
            .snapshot(
                &workspace,
                "sess-cp",
                1,
                &format!("turn one {OPAQUE_SECRET} {PATTERN_SECRET}"),
            )
            .await
            .unwrap()
            .unwrap();
        fs::write(&note_file, "v2\n").unwrap();
        let cp2 = manager
            .snapshot(&workspace, "sess-cp", 2, "turn two")
            .await
            .unwrap()
            .unwrap();

        let mut list_json = Vec::new();
        let mut printer = Printer::new(&mut list_json, true);
        run_checkpoints_list(
            Some(&manager),
            &workspace,
            "sess-cp",
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let list_raw = String::from_utf8(list_json).unwrap();
        assert!(!list_raw.contains(OPAQUE_SECRET), "{list_raw}");
        assert!(!list_raw.contains(PATTERN_SECRET), "{list_raw}");
        assert!(
            !list_raw.contains(workspace.to_str().unwrap()),
            "raw workspace path leaked: {list_raw}"
        );
        let parsed_list: Value = serde_json::from_str(&list_raw).unwrap();
        assert_eq!(parsed_list["session_id"], "sess-cp");
        assert_eq!(parsed_list["count"], 2);
        let items = parsed_list["checkpoints"].as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(items[0]["id"], cp1.id);
        assert_eq!(items[0]["turn"], 1);
        assert_eq!(items[1]["id"], cp2.id);
        assert_eq!(items[1]["turn"], 2);
        assert!(items[0].get("workspace").is_none());
        assert!(items[0].get("commit").is_none());

        // Mutate file then roll back to latest (None -> cp2).
        fs::write(&note_file, "dirty\n").unwrap();
        let mut rb_json = Vec::new();
        let mut printer = Printer::new(&mut rb_json, true);
        run_checkpoints_rollback(
            Some(&manager),
            &workspace,
            "sess-cp",
            None,
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        let parsed_rb: Value = serde_json::from_slice(&rb_json).unwrap();
        assert_eq!(parsed_rb["session_id"], "sess-cp");
        assert_eq!(parsed_rb["checkpoint_id"], cp2.id);
        assert_eq!(parsed_rb["turn"], 2);
        assert_eq!(parsed_rb["restored"], true);
        assert_eq!(fs::read_to_string(&note_file).unwrap(), "v2\n");

        // Roll back explicitly to cp1.
        let mut rb_text = Vec::new();
        let mut printer = Printer::new(&mut rb_text, false);
        run_checkpoints_rollback(
            Some(&manager),
            &workspace,
            "sess-cp",
            Some(&cp1.id),
            &secrets,
            &mut printer,
        )
        .await
        .unwrap();
        assert_eq!(
            String::from_utf8(rb_text).unwrap().trim(),
            format!("Rolled back workspace to checkpoint {} (turn 1).", cp1.id)
        );
        assert_eq!(fs::read_to_string(&note_file).unwrap(), "v1\n");

        // Checkpoint error redaction masks Tool/Io payloads and scrubs secrets.
        let masked_tool = redact_checkpoint_error(
            HermesError::Tool(format!("git failed with {OPAQUE_SECRET} in /secret/path")),
            &secrets,
        );
        assert_eq!(
            masked_tool.to_string(),
            "tool error: Checkpoint operation failed."
        );
    }

    #[tokio::test]
    async fn hooks_command_renders_counts_and_plan_gate_states_without_secrets() {
        let (dir, _home, _store) = seed_test_profile();
        let home_str = dir.path().to_str().unwrap();

        let mut text_buf = Vec::new();
        execute(&test_cli(&dir, &["hooks"]), &mut text_buf)
            .await
            .unwrap();
        let text_out = String::from_utf8(text_buf).unwrap();
        assert_eq!(
            text_out.trim(),
            "Tool interceptors: 0 total (0 custom) | plan gate: unconfigured"
        );
        assert!(!text_out.contains(OPAQUE_SECRET));
        assert!(!text_out.contains(home_str));

        let mut json_buf = Vec::new();
        execute(&test_cli(&dir, &["--json", "hooks"]), &mut json_buf)
            .await
            .unwrap();
        let json_raw = String::from_utf8(json_buf).unwrap();
        assert!(!json_raw.contains(OPAQUE_SECRET));
        assert!(!json_raw.contains(home_str));
        let parsed: Value = serde_json::from_str(&json_raw).unwrap();
        assert_eq!(parsed["total_interceptors"], 0);
        assert_eq!(parsed["custom_interceptors"], 0);
        assert_eq!(parsed["plan_gate"], "unconfigured");

        for (total, has_plan, active, expected_custom, expected_gate) in [
            (2, false, false, 2, "unconfigured"),
            (1, true, false, 0, "disabled"),
            (3, true, true, 2, "enabled"),
        ] {
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, true);
            render_hooks_summary(total, has_plan, active, &mut printer).unwrap();
            let val: Value = serde_json::from_slice(&buf).unwrap();
            assert_eq!(val["total_interceptors"], total);
            assert_eq!(val["custom_interceptors"], expected_custom);
            assert_eq!(val["plan_gate"], expected_gate);
        }
    }

    #[test]
    fn cli_parses_profile_and_pairing_subcommands() {
        let list_cli = Cli::try_parse_from(["hermes", "--json", "profile", "list"]).unwrap();
        assert!(list_cli.json);
        assert!(matches!(
            list_cli.command,
            Some(Command::Profile(ProfileCommand::List))
        ));

        let current_cli =
            Cli::try_parse_from(["hermes", "--profile", "work", "profile", "current"]).unwrap();
        assert_eq!(current_cli.profile, "work");
        assert!(matches!(
            current_cli.command,
            Some(Command::Profile(ProfileCommand::Current))
        ));

        let show_default = Cli::try_parse_from(["hermes", "profile", "show"]).unwrap();
        assert!(matches!(
            show_default.command,
            Some(Command::Profile(ProfileCommand::Show { name: None }))
        ));

        let show_named = Cli::try_parse_from(["hermes", "profile", "show", "ops-1"]).unwrap();
        assert!(matches!(
            show_named.command,
            Some(Command::Profile(ProfileCommand::Show { ref name }))
                if name.as_deref() == Some("ops-1")
        ));

        let pairing_list = Cli::try_parse_from([
            "hermes",
            "--json",
            "pairing",
            "list",
            "--platform",
            "telegram",
        ])
        .unwrap();
        assert!(pairing_list.json);
        assert!(matches!(
            pairing_list.command,
            Some(Command::Pairing(PairingCommand::List { ref platform }))
                if platform.as_deref() == Some("telegram")
        ));

        let pairing_revoke =
            Cli::try_parse_from(["hermes", "pairing", "revoke", "telegram", "42"]).unwrap();
        assert!(matches!(
            pairing_revoke.command,
            Some(Command::Pairing(PairingCommand::Revoke {
                ref platform,
                ref sender_id,
            })) if platform == "telegram" && sender_id == "42"
        ));
    }

    #[tokio::test]
    async fn profile_list_current_and_show_filter_invalid_symlinks_and_omit_secrets() {
        let (dir, _home, _store) = seed_test_profile();
        let profiles_dir = dir.path().join("profiles");
        fs::create_dir_all(profiles_dir.join("alpha")).unwrap();
        fs::create_dir_all(profiles_dir.join("zeta")).unwrap();
        fs::create_dir_all(profiles_dir.join(".hidden-bad")).unwrap();
        fs::create_dir_all(profiles_dir.join("bad space")).unwrap();
        fs::write(profiles_dir.join("not-a-dir"), b"file").unwrap();
        #[cfg(unix)]
        {
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), profiles_dir.join("sym-link")).unwrap();
        }
        HermesConfig::default()
            .save_atomic(&profiles_dir.join("alpha").join("config.yaml"))
            .unwrap();

        let mut json_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "list"]),
            &mut json_buf,
        )
        .await
        .unwrap();
        let raw = String::from_utf8(json_buf).unwrap();
        assert!(!raw.contains(OPAQUE_SECRET));
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["active"], PROFILE_NAME);
        assert_eq!(parsed["truncated"], false);
        let items = parsed["profiles"].as_array().unwrap();
        let names: Vec<&str> = items
            .iter()
            .map(|item| item["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["alpha", "default", PROFILE_NAME, "zeta"]);
        assert!(
            items.iter().any(|item| {
                item["name"] == PROFILE_NAME && item["active"] == Value::Bool(true)
            })
        );

        // Text list marks active profile.
        let mut text_buf = Vec::new();
        execute(&test_cli(&dir, &["profile", "list"]), &mut text_buf)
            .await
            .unwrap();
        let text = String::from_utf8(text_buf).unwrap();
        assert!(
            text.contains(&format!("* {PROFILE_NAME} (active)")),
            "{text}"
        );
        assert!(!text.contains("sym-link"));
        assert!(!text.contains("not-a-dir"));
        assert!(!text.contains(".hidden-bad"));

        // `profile current` prints active profile name.
        let mut cur_buf = Vec::new();
        execute(&test_cli(&dir, &["profile", "current"]), &mut cur_buf)
            .await
            .unwrap();
        assert_eq!(String::from_utf8(cur_buf).unwrap().trim(), PROFILE_NAME);

        // `profile show` for named, default, invalid (without echoing input), symlink, and missing.
        let mut show_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show", "alpha"]),
            &mut show_buf,
        )
        .await
        .unwrap();
        let show_val: Value = serde_json::from_slice(&show_buf).unwrap();
        assert_eq!(show_val["name"], "alpha");
        assert_eq!(show_val["active"], false);
        assert_eq!(show_val["directory_exists"], true);
        assert_eq!(show_val["config_exists"], true);
        assert_eq!(show_val["db_exists"], false);

        let mut show_active = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show"]),
            &mut show_active,
        )
        .await
        .unwrap();
        let active_raw = String::from_utf8(show_active).unwrap();
        assert!(!active_raw.contains(OPAQUE_SECRET));
        let active_val: Value = serde_json::from_str(&active_raw).unwrap();
        assert_eq!(active_val["name"], PROFILE_NAME);
        assert_eq!(active_val["active"], true);
        assert_eq!(active_val["db_exists"], true);

        let mut show_default = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "profile", "show", "default"]),
            &mut show_default,
        )
        .await
        .unwrap();
        let default_val: Value = serde_json::from_slice(&show_default).unwrap();
        assert_eq!(default_val["name"], "default");
        assert_eq!(default_val["directory_exists"], true);

        let bad_secret_name = format!("../{OPAQUE_SECRET}");
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["profile", "show", &bad_secret_name]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains(OPAQUE_SECRET), "{err}");

        let mut buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["profile", "show", "missing-prof"]),
                &mut buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        #[cfg(unix)]
        {
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, &["profile", "show", "sym-link"]), &mut buf)
                    .await
                    .unwrap_err(),
                HermesError::Security(_)
            ));
        }

        // Bounded truncation returns deterministically sorted smallest names.
        let mut trunc_buf = Vec::new();
        let mut printer = Printer::new(&mut trunc_buf, true);
        run_profile_list(dir.path(), PROFILE_NAME, 2, &mut printer).unwrap();
        let trunc_val: Value = serde_json::from_slice(&trunc_buf).unwrap();
        assert_eq!(trunc_val["count"], 2);
        assert_eq!(trunc_val["truncated"], true);
        let trunc_names: Vec<&str> = trunc_val["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["name"].as_str().unwrap())
            .collect();
        assert_eq!(trunc_names, vec!["alpha", "default"]);
    }

    #[tokio::test]
    async fn pairing_list_sorts_filters_redacts_and_handles_empty() {
        const PAIRING_SECRET: &str = "opaque-pairing-hmac-771234";
        let (dir, home, _store) = seed_test_profile();
        let mut env_file = OpenOptions::new()
            .append(true)
            .open(home.env_file())
            .unwrap();
        writeln!(env_file, "HERMES_PAIRING_SECRET={PAIRING_SECRET}").unwrap();
        drop(env_file);

        // Missing config.yaml returns empty list cleanly.
        let mut empty_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "list"]),
            &mut empty_buf,
        )
        .await
        .unwrap();
        let empty_raw = String::from_utf8(empty_buf).unwrap();
        assert!(!empty_raw.contains(PAIRING_SECRET));
        let empty_val: Value = serde_json::from_str(&empty_raw).unwrap();
        assert_eq!(empty_val["count"], 0);
        assert_eq!(empty_val["pairing_secret_configured"], true);
        assert_eq!(empty_val["pending_codes_ephemeral"], true);

        // Seed durable gateway.allow_from (including bare entry, duplicate, and secret leak).
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec![
            "webhook:bob".to_owned(),
            "telegram:42".to_owned(),
            "telegram:42".to_owned(),
            format!("telegram:{PAIRING_SECRET}"),
            "bare-ignored".to_owned(),
        ];
        cfg.gateway.allow_admin_from = vec!["admin-1".to_owned()];
        cfg.save_atomic(&home.config_file()).unwrap();

        let mut list_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "list"]),
            &mut list_buf,
        )
        .await
        .unwrap();
        let list_raw = String::from_utf8(list_buf).unwrap();
        assert!(!list_raw.contains(PAIRING_SECRET), "{list_raw}");
        assert!(!list_raw.contains("bare-ignored"), "{list_raw}");
        assert!(!list_raw.contains("admin-1"), "{list_raw}");
        let list_val: Value = serde_json::from_str(&list_raw).unwrap();
        assert_eq!(list_val["count"], 3);
        assert_eq!(list_val["ignored_bare_count"], 1);
        assert_eq!(list_val["allow_admin_from_count"], 1);
        let entries = list_val["entries"].as_array().unwrap();
        assert_eq!(entries[0]["platform"], "telegram");
        assert_eq!(entries[0]["sender_id"], "42");
        assert_eq!(entries[1]["platform"], "telegram");
        assert_eq!(entries[1]["sender_id"], "[REDACTED]");
        assert_eq!(entries[2]["platform"], "webhook");
        assert_eq!(entries[2]["sender_id"], "bob");

        // Filter by platform (case-insensitive normalized).
        let mut filtered_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "pairing", "list", "--platform", "WEBHOOK"],
            ),
            &mut filtered_buf,
        )
        .await
        .unwrap();
        let filtered_val: Value = serde_json::from_slice(&filtered_buf).unwrap();
        assert_eq!(filtered_val["count"], 1);
        assert_eq!(filtered_val["entries"][0]["sender_id"], "bob");
    }

    #[tokio::test]
    async fn pairing_revoke_validates_persists_atomically_and_refuses_symlinks() {
        const PAIRING_SECRET: &str = "opaque-pairing-hmac-771234";
        let (dir, home, _store) = seed_test_profile();
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec![
            "webhook:bob".to_owned(),
            "telegram:42".to_owned(),
            "telegram:42".to_owned(),
        ];
        cfg.save_atomic(&home.config_file()).unwrap();

        // Invalid platform / sender IDs fail without echoing input.
        let long_id = "x".repeat(MAX_CLI_IDENTIFIER_BYTES + 1);
        for bad_plat in ["", "bad/plat", "bad:plat", "bad plat", "bad\x00", &long_id] {
            let mut buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["pairing", "list", "--platform", bad_plat]),
                &mut buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !bad_plat.is_empty() {
                assert!(!err.to_string().contains(bad_plat), "{err}");
            }
        }
        let secret_bad_sender = format!("bad/{PAIRING_SECRET}");
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["pairing", "revoke", "telegram", &secret_bad_sender]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains(PAIRING_SECRET), "{err}");

        // Revoke existing entry removes duplicates and persists atomically; missing -> NotFound.
        let mut rev_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "revoke", "telegram", "42"]),
            &mut rev_buf,
        )
        .await
        .unwrap();
        let rev_val: Value = serde_json::from_slice(&rev_buf).unwrap();
        assert_eq!(rev_val["revoked"], true);
        assert_eq!(rev_val["removed_count"], 2);
        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert!(
            !reloaded
                .gateway
                .allow_from
                .iter()
                .any(|e| e == "telegram:42")
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(home.config_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["pairing", "revoke", "telegram", "42"]),
                &mut buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        // Refuse symlink and non-regular (directory) config.yaml on list.
        #[cfg(unix)]
        {
            let target = dir.path().join("other.yaml");
            fs::write(&target, b"").unwrap();
            fs::remove_file(home.config_file()).unwrap();
            std::os::unix::fs::symlink(&target, home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, &["pairing", "list"]), &mut buf)
                    .await
                    .unwrap_err(),
                HermesError::Security(_)
            ));
            fs::remove_file(home.config_file()).unwrap();
            fs::create_dir(home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(
                execute(&test_cli(&dir, &["pairing", "list"]), &mut buf)
                    .await
                    .is_err()
            );
        }
    }

    #[test]
    fn cli_parses_mcp_add_remove_pin_unpin() {
        let add_cli = Cli::try_parse_from([
            "hermes",
            "--json",
            "mcp",
            "add",
            "docs",
            "--transport",
            "stdio",
            "--command",
            "npx",
            "--arg",
            "-y",
            "--arg",
            "@example/mcp",
            "--require-pinned-tools",
            "--disabled",
            "--overwrite",
        ])
        .unwrap();
        assert!(add_cli.json);
        let Some(Command::Mcp(McpCommand::Add(parsed))) = add_cli.command else {
            panic!("expected mcp add");
        };
        assert_eq!(parsed.name, "docs");
        assert_eq!(parsed.transport, "stdio");
        assert_eq!(parsed.command.as_deref(), Some("npx"));
        assert_eq!(parsed.args, vec!["-y", "@example/mcp"]);
        assert!(parsed.require_pinned_tools);
        assert!(parsed.disabled);
        assert!(parsed.overwrite);

        let rm_cli = Cli::try_parse_from(["hermes", "mcp", "remove", "docs"]).unwrap();
        assert!(matches!(
            rm_cli.command,
            Some(Command::Mcp(McpCommand::Remove { ref name })) if name == "docs"
        ));

        let pin_cli =
            Cli::try_parse_from(["hermes", "mcp", "pin", "docs", "search", "sha256:abcd"]).unwrap();
        assert!(matches!(
            pin_cli.command,
            Some(Command::Mcp(McpCommand::Pin {
                ref name,
                ref tool,
                ref sha256,
            })) if name == "docs" && tool == "search" && sha256 == "sha256:abcd"
        ));

        let unpin_cli = Cli::try_parse_from(["hermes", "mcp", "unpin", "docs", "search"]).unwrap();
        assert!(matches!(
            unpin_cli.command,
            Some(Command::Mcp(McpCommand::Unpin { ref name, ref tool }))
                if name == "docs" && tool == "search"
        ));
    }

    #[tokio::test]
    async fn mcp_add_and_remove_enforce_validation_ssrf_redaction_and_overwrite() {
        const RAW_ARG: &str = "--token=secret-mcp-arg-9981";
        const RAW_CMD: &str = "/opt/private-mcp-bin-771";
        const RAW_URL: &str = "https://mcp.example.com/v1/secret-path-441";
        let (dir, home, _store) = seed_test_profile();

        // Add stdio server with hyphenated args; confirm output hides command/args and saves 0600.
        let mut out = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "--json",
                    "mcp",
                    "add",
                    "local-stdio",
                    "--command",
                    RAW_CMD,
                    "--arg",
                    "-y",
                    "--arg",
                    RAW_ARG,
                ],
            ),
            &mut out,
        )
        .await
        .unwrap();
        let raw_out = String::from_utf8(out).unwrap();
        assert!(!raw_out.contains(RAW_ARG), "{raw_out}");
        assert!(!raw_out.contains(RAW_CMD), "{raw_out}");
        let val: Value = serde_json::from_str(&raw_out).unwrap();
        assert_eq!(val["action"], "added");
        assert_eq!(val["has_command"], true);
        assert_eq!(val["argument_count"], 2);
        assert_eq!(val["has_endpoint"], false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(home.config_file())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Duplicate without --overwrite -> Conflict (without echoing name).
        let mut buf = Vec::new();
        let err = execute(
            &test_cli(&dir, &["mcp", "add", "local-stdio", "--command", "bin"]),
            &mut buf,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HermesError::Conflict(_)));
        assert!(!err.to_string().contains("local-stdio"), "{err}");

        // Overwrite with HTTPS + bearer_token_env updates cleanly without printing URL.
        let mut upd = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "--json",
                    "mcp",
                    "add",
                    "local-stdio",
                    "--transport",
                    "https",
                    "--url",
                    RAW_URL,
                    "--bearer-token-env",
                    "MCP_DOCS_TOKEN",
                    "--require-pinned-tools",
                    "--overwrite",
                ],
            ),
            &mut upd,
        )
        .await
        .unwrap();
        let upd_raw = String::from_utf8(upd).unwrap();
        assert!(!upd_raw.contains(RAW_URL), "{upd_raw}");
        assert!(!upd_raw.contains("MCP_DOCS_TOKEN"), "{upd_raw}");
        let upd_val: Value = serde_json::from_str(&upd_raw).unwrap();
        assert_eq!(upd_val["action"], "updated");
        assert_eq!(upd_val["has_endpoint"], true);
        assert_eq!(upd_val["require_pinned_tools"], true);

        // Remove server, then repeat -> NotFound without echoing name.
        let mut rm = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "remove", "local-stdio"]),
            &mut rm,
        )
        .await
        .unwrap();
        let rm_val: Value = serde_json::from_slice(&rm).unwrap();
        assert_eq!(rm_val["action"], "removed");
        assert_eq!(rm_val["removed"], true);
        let mut buf = Vec::new();
        let err = execute(&test_cli(&dir, &["mcp", "remove", "local-stdio"]), &mut buf)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));
        assert!(!err.to_string().contains("local-stdio"), "{err}");

        // Loopback HTTP allowed only with --allow-private and http/sse transport.
        let mut lo = Vec::new();
        execute(
            &test_cli(
                &dir,
                &[
                    "mcp",
                    "add",
                    "loopback",
                    "--transport",
                    "http",
                    "--url",
                    "http://127.0.0.1:8080/mcp",
                    "--allow-private",
                ],
            ),
            &mut lo,
        )
        .await
        .unwrap();
        assert!(!String::from_utf8(lo).unwrap().contains("127.0.0.1"));
    }

    #[tokio::test]
    async fn mcp_add_rejects_bad_flags_urls_env_and_symlinks_without_echoing() {
        const LEAK: &str = "secret-leak-probe-5521";
        let (dir, _home, _store) = seed_test_profile();
        let bad_cases: Vec<Vec<String>> = vec![
            // Cross-transport flags
            vec![
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--url",
                "https://mcp.example.com",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            vec![
                "mcp",
                "add",
                "a",
                "--transport",
                "https",
                "--url",
                "https://mcp.example.com",
                "--command",
                "bin",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            vec![
                "mcp",
                "add",
                "a",
                "--transport",
                "https",
                "--url",
                "https://mcp.example.com",
                "--arg",
                "x",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            // SSRF / plaintext / userinfo / query / fragment URLs
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                format!("http://169.254.169.254/{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                format!("http://mcp.example.com/{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://user:{LEAK}@mcp.example.com/v1"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://mcp.example.com/v1?k={LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "https".into(),
                "--url".into(),
                format!("https://mcp.example.com/v1#{LEAK}"),
            ],
            vec![
                "mcp".into(),
                "add".into(),
                "a".into(),
                "--transport".into(),
                "http".into(),
                "--url".into(),
                "http://127.0.0.1:8080/mcp".into(),
            ],
        ];
        for args in bad_cases {
            let refs: Vec<&str> = args.iter().map(String::as_str).collect();
            let mut buf = Vec::new();
            let err = execute(&test_cli(&dir, &refs), &mut buf).await.unwrap_err();
            assert!(
                !err.to_string().contains(LEAK),
                "leaked for {args:?}: {err}"
            );
        }
    }

    #[tokio::test]
    async fn mcp_add_rejects_bad_env_names_and_symlinks() {
        let (dir, home, _store) = seed_test_profile();
        let bad_cases: &[&[&str]] = &[
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "lowercase_bad",
            ],
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "LD_PRELOAD",
                "--disabled",
            ],
            &[
                "mcp",
                "add",
                "a",
                "--command",
                "bin",
                "--bearer-token-env",
                "HERMES_API_KEY",
            ],
            &["mcp", "add", "..", "--command", "bin"],
        ];
        for args in bad_cases {
            let mut buf = Vec::new();
            assert!(matches!(
                execute(&test_cli(&dir, args), &mut buf).await.unwrap_err(),
                HermesError::Validation(_)
            ));
        }

        // Refuse symlink config.yaml on mcp add.
        #[cfg(unix)]
        {
            let target = dir.path().join("other.yaml");
            fs::write(&target, b"").unwrap();
            std::os::unix::fs::symlink(&target, home.config_file()).unwrap();
            let mut buf = Vec::new();
            assert!(matches!(
                execute(
                    &test_cli(&dir, &["mcp", "add", "s", "--command", "bin"]),
                    &mut buf
                )
                .await
                .unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[tokio::test]
    async fn mcp_pin_and_unpin_normalize_digests_and_enforce_not_found() {
        let (dir, home, _store) = seed_test_profile();
        let mut buf = Vec::new();
        execute(
            &test_cli(&dir, &["mcp", "add", "docs", "--command", "npx"]),
            &mut buf,
        )
        .await
        .unwrap();

        let upper_digest = "A".repeat(64);
        let lower_digest = "a".repeat(64);
        let prefixed = format!("sha256:{upper_digest}");
        let mut pin_out = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "pin", "docs", "search", &prefixed]),
            &mut pin_out,
        )
        .await
        .unwrap();
        let pin_val: Value = serde_json::from_slice(&pin_out).unwrap();
        assert_eq!(pin_val["action"], "pinned");
        assert_eq!(pin_val["sha256"], lower_digest);
        assert_eq!(pin_val["pinned_tool_count"], 1);

        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(
            reloaded.mcp_servers["docs"].pinned_tool_hashes["search"],
            lower_digest
        );
        // Verify stored pin is accepted by `hermes_tools::ToolPinStore::try_from_pins`.
        hermes_tools::ToolPinStore::try_from_pins(
            reloaded.mcp_servers["docs"].pinned_tool_hashes.clone(),
        )
        .unwrap();

        // Invalid digests rejected without echoing input.
        for bad_hash in ["", "abcd", "sha256:zzzz", &"g".repeat(64)] {
            let mut err_buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["mcp", "pin", "docs", "search", bad_hash]),
                &mut err_buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !bad_hash.is_empty() {
                assert!(!err.to_string().contains(bad_hash), "{err}");
            }
        }

        // Unknown server / unknown tool -> NotFound.
        let mut err_buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["mcp", "pin", "missing", "search", &lower_digest]),
                &mut err_buf,
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));

        let mut unpin_out = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "mcp", "unpin", "docs", "search"]),
            &mut unpin_out,
        )
        .await
        .unwrap();
        let unpin_val: Value = serde_json::from_slice(&unpin_out).unwrap();
        assert_eq!(unpin_val["action"], "unpinned");
        assert_eq!(unpin_val["pinned_tool_count"], 0);

        let mut err_buf = Vec::new();
        assert!(matches!(
            execute(
                &test_cli(&dir, &["mcp", "unpin", "docs", "search"]),
                &mut err_buf
            )
            .await
            .unwrap_err(),
            HermesError::NotFound(_)
        ));
    }

    #[tokio::test]
    async fn hp12h_polishes_refuse_symlink_profiles_dir_and_normalize_pairing_case() {
        let (dir, home, _store) = seed_test_profile();
        let mut cfg = HermesConfig::default();
        cfg.gateway.allow_from = vec!["Telegram:42".to_owned(), "telegram:42".to_owned()];
        cfg.save_atomic(&home.config_file()).unwrap();

        let mut list_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "pairing", "list", "--platform", "telegram"],
            ),
            &mut list_buf,
        )
        .await
        .unwrap();
        let list_val: Value = serde_json::from_slice(&list_buf).unwrap();
        assert_eq!(list_val["count"], 1);
        assert_eq!(list_val["entries"][0]["platform"], "telegram");
        assert_eq!(list_val["entries"][0]["sender_id"], "42");

        let mut rev_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "pairing", "revoke", "telegram", "42"]),
            &mut rev_buf,
        )
        .await
        .unwrap();
        let rev_val: Value = serde_json::from_slice(&rev_buf).unwrap();
        assert_eq!(rev_val["removed_count"], 2);
        let reloaded = HermesConfig::load(&home.config_file()).unwrap();
        assert_eq!(reloaded.gateway.allow_from.len(), 0);

        #[cfg(unix)]
        {
            let base = tempfile::tempdir().unwrap();
            let outside = tempfile::tempdir().unwrap();
            std::os::unix::fs::symlink(outside.path(), base.path().join("profiles")).unwrap();
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            assert!(matches!(
                run_profile_list(base.path(), DEFAULT_PROFILE, 10, &mut printer).unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[test]
    fn cli_parses_backup_create_and_verify() {
        let create = Cli::try_parse_from([
            "hermes", "--json", "backup", "create", "--output", "out.json",
        ])
        .unwrap();
        assert!(create.json);
        assert!(matches!(
            create.command,
            Some(Command::Backup(BackupCommand::Create { ref output }))
                if output == Path::new("out.json")
        ));
        assert!(Cli::try_parse_from(["hermes", "backup", "create"]).is_err());

        let verify = Cli::try_parse_from(["hermes", "backup", "verify", "in.json"]).unwrap();
        assert!(matches!(
            verify.command,
            Some(Command::Backup(BackupCommand::Verify { ref path }))
                if path == Path::new("in.json")
        ));
    }

    #[tokio::test]
    async fn backup_create_and_verify_round_trip_excludes_secrets_and_sets_0600() {
        let (dir, home, _store) = seed_test_profile();
        let cfg = "model: gpt-5\n# safe config comment\n";
        let kanban = r#"{"columns":[]}"#;
        let skills_lock = r#"{"version":1,"skills":[]}"#;
        fs::write(home.root().join("config.yaml"), cfg).unwrap();
        fs::write(home.root().join("kanban.json"), kanban).unwrap();
        fs::write(home.root().join("skills.lock.json"), skills_lock).unwrap();
        fs::write(home.root().join(".env.local"), OPAQUE_SECRET).unwrap();
        fs::create_dir_all(home.root().join("plugins")).unwrap();
        fs::write(home.root().join("plugins/plugins.lock.json"), "{}").unwrap();
        fs::write(home.root().join("notes.txt"), "not allowlisted").unwrap();

        let out_dir = tempfile::tempdir().unwrap();
        let bundle_path = out_dir.path().join("backup.json");
        let bundle_str = bundle_path.to_str().unwrap();

        let mut create_buf = Vec::new();
        execute(
            &test_cli(
                &dir,
                &["--json", "backup", "create", "--output", bundle_str],
            ),
            &mut create_buf,
        )
        .await
        .unwrap();
        let create_text = String::from_utf8(create_buf).unwrap();
        assert!(!create_text.contains(OPAQUE_SECRET));
        assert!(!create_text.contains("safe config comment"));
        let created: Value = serde_json::from_str(&create_text).unwrap();
        assert_eq!(created["action"], "created");
        assert_eq!(created["schema_version"], 1);
        assert_eq!(created["profile"], PROFILE_NAME);
        assert_eq!(created["file_count"], 3);
        assert_eq!(created["excludes_secrets"], true);
        assert_eq!(created["excluded_files"], json!([".env", "state.db"]));
        let names: Vec<&str> = created["files"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec!["config.yaml", "kanban.json", "skills.lock.json"]
        );
        assert!(created["files"][0].get("content").is_none());
        assert_eq!(
            created["files"][0]["sha256"],
            Redactor::sha256_hex(cfg.as_bytes())
        );

        let raw_bundle = fs::read_to_string(&bundle_path).unwrap();
        assert!(!raw_bundle.contains(OPAQUE_SECRET));
        assert!(!raw_bundle.contains("not allowlisted"));
        assert!(!raw_bundle.contains("delivery-ledger.json"));
        assert!(!raw_bundle.contains("plugins.lock.json"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::symlink_metadata(&bundle_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut verify_buf = Vec::new();
        execute(
            &test_cli(&dir, &["--json", "backup", "verify", bundle_str]),
            &mut verify_buf,
        )
        .await
        .unwrap();
        let verify_text = String::from_utf8(verify_buf).unwrap();
        assert!(!verify_text.contains("safe config comment"));
        let verified: Value = serde_json::from_str(&verify_text).unwrap();
        assert_eq!(verified["action"], "verified");
        assert_eq!(verified["valid"], true);
        assert_eq!(verified["file_count"], 3);

        let mut text_buf = Vec::new();
        execute(
            &test_cli(&dir, &["backup", "verify", bundle_str]),
            &mut text_buf,
        )
        .await
        .unwrap();
        assert!(String::from_utf8(text_buf).unwrap().contains("valid"));

        let missing_home = out_dir.path().join("absent-home");
        let empty_bundle = out_dir.path().join("empty.json");
        let cli = Cli::try_parse_from([
            "hermes",
            "--json",
            "--home",
            missing_home.to_str().unwrap(),
            "backup",
            "create",
            "--output",
            empty_bundle.to_str().unwrap(),
        ])
        .unwrap();
        let mut empty_buf = Vec::new();
        execute(&cli, &mut empty_buf).await.unwrap();
        let empty_val: Value = serde_json::from_slice(&empty_buf).unwrap();
        assert_eq!(empty_val["file_count"], 0);
        assert!(!missing_home.exists());
    }

    #[tokio::test]
    async fn backup_create_rejects_embedded_credentials_without_writing_bundle() {
        let (dir, home, _store) = seed_test_profile();
        let out_dir = tempfile::tempdir().unwrap();
        let cases = vec![
            (
                "api-key",
                "model: gpt-5\napi_key: \"short-value\"\n".to_owned(),
            ),
            (
                "headers",
                "model: gpt-5\nextra_headers:\n  Authorization: \"Bearer secret\"\n".to_owned(),
            ),
            (
                "header-value",
                "model: gpt-5\nextra_headers:\n  X-Trace: \"trace-value\"\n".to_owned(),
            ),
            (
                "url-userinfo",
                "model: gpt-5\nbase_url: \"https://user:pass@example.com/v1\"\n".to_owned(),
            ),
            (
                "profile-secret",
                format!("model: gpt-5\nnote: \"{OPAQUE_SECRET}\"\n"),
            ),
            (
                "yaml-alias",
                "model: &base gpt-5\nother: *base\n".to_owned(),
            ),
            ("invalid-yaml", "model: [unterminated\n".to_owned()),
        ];
        for (label, config) in cases {
            fs::write(home.root().join("config.yaml"), &config).unwrap();
            let bundle_path = out_dir.path().join(format!("{label}.json"));
            let bundle_str = bundle_path.to_str().unwrap();
            let mut buf = Vec::new();
            let err = execute(
                &test_cli(&dir, &["backup", "create", "--output", bundle_str]),
                &mut buf,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{label}: {err}");
            assert!(!bundle_path.exists(), "{label}");
            assert!(!err.to_string().contains(OPAQUE_SECRET), "{label}: {err}");
            assert!(!err.to_string().contains("trace-value"), "{label}: {err}");
        }
    }

    fn valid_backup_json() -> Value {
        let content = "model: gpt-5\n";
        json!({
            "schema_version": 1,
            "profile": "default",
            "created_at": "2026-01-01T00:00:00Z",
            "excludes_secrets": true,
            "excluded_files": [".env", "state.db"],
            "files": [{
                "name": "config.yaml",
                "size_bytes": content.len(),
                "sha256": Redactor::sha256_hex(content.as_bytes()),
                "content": content,
            }]
        })
    }

    fn backup_verify_cli(home: &Path) -> Cli {
        Cli::try_parse_from([
            "hermes",
            "--home",
            home.to_str().unwrap(),
            "--profile",
            "default",
            "backup",
            "verify",
            "bundle.json",
        ])
        .unwrap()
    }

    fn set_backup_entry(value: &mut Value, name: &str, content: &str) {
        value["files"][0]["name"] = json!(name);
        value["files"][0]["content"] = json!(content);
        value["files"][0]["size_bytes"] = json!(content.len());
        value["files"][0]["sha256"] = json!(Redactor::sha256_hex(content.as_bytes()));
    }

    #[test]
    fn backup_verify_rejects_tampered_schema_and_policy_violations() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bundle.json");
        let cli = backup_verify_cli(dir.path());
        let check_invalid = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let mut printer = Printer::new(&mut buf, false);
            let err = run_backup_verify(&cli, &path, &mut printer).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)));
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden));
            }
        };

        let mut tampered = valid_backup_json();
        tampered["files"][0]["content"] = json!("model: gpt-6\n");
        check_invalid(&tampered, "gpt-6");

        let mut bad_size = valid_backup_json();
        bad_size["files"][0]["size_bytes"] = json!(99);
        check_invalid(&bad_size, "");

        let mut upper_hex = valid_backup_json();
        let up = upper_hex["files"][0]["sha256"]
            .as_str()
            .unwrap()
            .to_ascii_uppercase();
        upper_hex["files"][0]["sha256"] = json!(up);
        check_invalid(&upper_hex, "");

        let mut bad_ver = valid_backup_json();
        bad_ver["schema_version"] = json!(2);
        check_invalid(&bad_ver, "");

        let mut unknown_field = valid_backup_json();
        unknown_field["extra_token"] = json!("LEAK_ME_NOT");
        check_invalid(&unknown_field, "LEAK_ME_NOT");

        for bad_name in ["../.env", ".env", "state.db", "plugins.lock.json"] {
            let mut disallowed = valid_backup_json();
            disallowed["files"][0]["name"] = json!(bad_name);
            check_invalid(&disallowed, bad_name);
        }

        let mut duplicate = valid_backup_json();
        let first = duplicate["files"][0].clone();
        duplicate["files"].as_array_mut().unwrap().push(first);
        check_invalid(&duplicate, "");

        let mut has_secrets = valid_backup_json();
        has_secrets["excludes_secrets"] = json!(false);
        check_invalid(&has_secrets, "");

        let mut bad_profile = valid_backup_json();
        bad_profile["profile"] = json!("../escape");
        check_invalid(&bad_profile, "escape");

        let mut too_many_excluded = valid_backup_json();
        too_many_excluded["excluded_files"] = json!(vec![".env"; MAX_BACKUP_EXCLUDED_FILES + 1]);
        check_invalid(&too_many_excluded, "");

        fs::write(&path, b"{not json LEAK_BODY").unwrap();
        let mut buf = Vec::new();
        let err = run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)));
        assert!(!err.to_string().contains("LEAK_BODY"));

        let huge = dir.path().join("huge.json");
        let file = fs::File::create(&huge).unwrap();
        file.set_len(u64::try_from(MAX_BACKUP_BUNDLE_BYTES + 1).unwrap())
            .unwrap();
        drop(file);
        assert!(matches!(
            run_backup_verify(&cli, &huge, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        let missing = dir.path().join("missing.json");
        assert!(matches!(
            run_backup_verify(&cli, &missing, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::NotFound(_)
        ));
    }

    #[test]
    fn backup_verify_rejects_embedded_credentials_and_bad_metadata() {
        let (dir, _home, _store) = seed_test_profile();
        let cli = test_cli(&dir, &["backup", "verify", "bundle.json"]);
        let path = dir.path().join("bundle.json");
        let check_security = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let err =
                run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err}");
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden), "{err}");
            }
        };
        let check_validation = |value: &Value, forbidden: &str| {
            fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
            let mut buf = Vec::new();
            let err =
                run_backup_verify(&cli, &path, &mut Printer::new(&mut buf, false)).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
            if !forbidden.is_empty() {
                assert!(!err.to_string().contains(forbidden), "{err}");
            }
        };

        let mut api_key = valid_backup_json();
        set_backup_entry(
            &mut api_key,
            "config.yaml",
            "model: gpt-5\napi_key: \"short-value\"\n",
        );
        check_security(&api_key, "short-value");

        let mut headers = valid_backup_json();
        set_backup_entry(
            &mut headers,
            "config.yaml",
            "model: gpt-5\nextra_headers:\n  Authorization: \"Bearer secret\"\n",
        );
        check_security(&headers, "Bearer secret");

        let mut userinfo = valid_backup_json();
        set_backup_entry(
            &mut userinfo,
            "config.yaml",
            "model: gpt-5\nbase_url: \"https://user:pass@example.com/v1\"\n",
        );
        check_security(&userinfo, "user:pass");

        let mut profile_secret = valid_backup_json();
        set_backup_entry(
            &mut profile_secret,
            "config.yaml",
            &format!("model: gpt-5\nnote: \"{OPAQUE_SECRET}\"\n"),
        );
        check_security(&profile_secret, OPAQUE_SECRET);

        let mut kanban_secret = valid_backup_json();
        set_backup_entry(
            &mut kanban_secret,
            "kanban.json",
            &format!("{{\"note\":\"{OPAQUE_SECRET}\"}}"),
        );
        check_security(&kanban_secret, OPAQUE_SECRET);

        let mut pattern_secret = valid_backup_json();
        set_backup_entry(
            &mut pattern_secret,
            "skills.lock.json",
            &format!("{{\"token\":\"{PATTERN_SECRET}\"}}"),
        );
        check_security(&pattern_secret, PATTERN_SECRET);

        let mut aliased = valid_backup_json();
        set_backup_entry(
            &mut aliased,
            "config.yaml",
            "model: &base gpt-5\nother: *base\n",
        );
        check_security(&aliased, "");

        let mut invalid_yaml = valid_backup_json();
        set_backup_entry(&mut invalid_yaml, "config.yaml", "model: [unterminated\n");
        check_security(&invalid_yaml, "");

        let mut missing_excluded = valid_backup_json();
        missing_excluded["excluded_files"] = json!([]);
        check_validation(&missing_excluded, "");

        let mut extra_excluded = valid_backup_json();
        extra_excluded["excluded_files"] = json!([".env", "state.db", "notes.txt"]);
        check_validation(&extra_excluded, "");

        let mut bad_created_at = valid_backup_json();
        bad_created_at["created_at"] = json!("not-an-rfc3339-timestamp");
        check_validation(&bad_created_at, "");
    }

    #[test]
    fn backup_verify_rejects_symlinks_fifo_and_invalid_paths() {
        let dir = tempfile::tempdir().unwrap();
        let cli = backup_verify_cli(dir.path());
        let real = dir.path().join("real.json");
        fs::write(&real, serde_json::to_vec(&valid_backup_json()).unwrap()).unwrap();
        let mut buf = Vec::new();

        let ctrl = dir.path().join("bad\n.json");
        assert!(matches!(
            run_backup_verify(&cli, &ctrl, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        let trailing = PathBuf::from(format!("{}/", real.display()));
        assert!(matches!(
            run_backup_verify(&cli, &trailing, &mut Printer::new(&mut buf, false)).unwrap_err(),
            HermesError::Validation(_)
        ));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let file_link = dir.path().join("link.json");
            symlink(&real, &file_link).unwrap();
            assert!(matches!(
                run_backup_verify(&cli, &file_link, &mut Printer::new(&mut buf, false))
                    .unwrap_err(),
                HermesError::Security(_)
            ));

            let real_dir = dir.path().join("sub");
            fs::create_dir_all(real_dir.join("nested")).unwrap();
            fs::write(
                real_dir.join("nested/b.json"),
                serde_json::to_vec(&valid_backup_json()).unwrap(),
            )
            .unwrap();
            let dir_link = dir.path().join("dir-link");
            symlink(&real_dir, &dir_link).unwrap();
            assert!(matches!(
                run_backup_verify(
                    &cli,
                    &dir_link.join("nested/b.json"),
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let fifo = dir.path().join("bundle.fifo");
            if std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .is_ok_and(|status| status.success())
            {
                assert!(matches!(
                    run_backup_verify(&cli, &fifo, &mut Printer::new(&mut buf, false)).unwrap_err(),
                    HermesError::Security(_)
                ));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn backup_profile_exports_reject_symlinks_and_credentials() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("home");
        let profile = dir.path().join("profile");
        fs::create_dir_all(home.join(".ssh")).unwrap();
        fs::create_dir_all(&profile).unwrap();

        let safe = profile.join("config.yaml");
        fs::write(&safe, b"model: gpt-5\n").unwrap();
        let private_key = home.join(".ssh/config");
        fs::write(&private_key, b"PRIVATE KEY\n").unwrap();

        let policy = OutboundSafetyPolicy::new(
            [home.clone(), profile.clone()],
            std::iter::empty::<PathBuf>(),
        );

        let symlink_candidate = profile.join("symlinked-config.yaml");
        symlink(&safe, &symlink_candidate).unwrap();
        let err = open_backup_profile_exports(&[("config.yaml", symlink_candidate)], &policy)
            .unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
        assert!(!err.to_string().contains("PRIVATE KEY"));

        for (name, path) in [
            ("config.yaml", private_key),
            ("kanban.json", profile.join(".env")),
        ] {
            let err = open_backup_profile_exports(&[(name, path)], &policy).unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{err}");
            assert!(!err.to_string().contains("PRIVATE KEY"));
        }

        let mut exports =
            open_backup_profile_exports(&[("config.yaml", safe.clone())], &policy).unwrap();
        assert_eq!(exports.len(), 1);
        assert_eq!(exports[0].0, "config.yaml");
        assert_eq!(
            exports[0].1.canonical_path,
            fs::canonicalize(&safe).unwrap()
        );
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut exports[0].1.file, &mut bytes).unwrap();
        assert_eq!(bytes, b"model: gpt-5\n");
    }

    #[cfg(unix)]
    #[test]
    fn backup_profile_exports_reject_silently_omitted_candidates() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("profile");
        fs::create_dir_all(&profile).unwrap();

        let config = profile.join("config.yaml");
        fs::write(&config, b"model: gpt-5\n").unwrap();
        // The shared helper deduplicates hard links by (dev, ino), so the
        // second validated candidate is opened but never returned.
        let kanban = profile.join("kanban.json");
        fs::hard_link(&config, &kanban).unwrap();

        let policy = OutboundSafetyPolicy::new([profile], std::iter::empty::<PathBuf>());

        let err = open_backup_profile_exports(
            &[("config.yaml", config), ("kanban.json", kanban)],
            &policy,
        )
        .unwrap_err();
        assert!(err.to_string().contains("kanban.json"), "{err}");
    }

    #[test]
    fn backup_create_refuses_symlinks_and_invalid_paths() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let valid_out = out_dir.path().join("out.json");
        let make_cli = |home: &Path, profile: &str| {
            Cli::try_parse_from([
                "hermes",
                "--home",
                home.to_str().unwrap(),
                "--profile",
                profile,
                "backup",
                "create",
                "--output",
                valid_out.to_str().unwrap(),
            ])
            .unwrap()
        };
        let mut buf = Vec::new();

        let trailing = PathBuf::from(format!("{}/", out_dir.path().join("out").display()));
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &trailing,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        let ctrl = out_dir.path().join("bad\r.json");
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &ctrl,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));

        fs::write(dir.path().join("config.yaml"), [0xff, 0xfe]).unwrap();
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &valid_out,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        let cfg_file = fs::File::create(dir.path().join("config.yaml")).unwrap();
        cfg_file
            .set_len(u64::try_from(MAX_BACKUP_FILE_BYTES + 1).unwrap())
            .unwrap();
        drop(cfg_file);
        assert!(matches!(
            run_backup_create(
                &make_cli(dir.path(), "default"),
                &valid_out,
                &mut Printer::new(&mut buf, false)
            )
            .unwrap_err(),
            HermesError::Validation(_)
        ));
        fs::remove_file(dir.path().join("config.yaml")).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside = tempfile::tempdir().unwrap();
            let home_link = dir.path().join("home-link");
            symlink(outside.path(), &home_link).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&home_link, "default"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let cfg_home = dir.path().join("cfg-home");
            fs::create_dir_all(&cfg_home).unwrap();
            symlink(outside.path().join("secret"), cfg_home.join("config.yaml")).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&cfg_home, "default"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let prof_home = dir.path().join("prof-home");
            fs::create_dir_all(&prof_home).unwrap();
            symlink(outside.path(), prof_home.join("profiles")).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&prof_home, "work"),
                    &valid_out,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));

            let clean_home = dir.path().join("clean-home");
            fs::create_dir_all(&clean_home).unwrap();
            let out_link = out_dir.path().join("out-link.json");
            symlink(outside.path().join("victim.json"), &out_link).unwrap();
            assert!(matches!(
                run_backup_create(
                    &make_cli(&clean_home, "default"),
                    &out_link,
                    &mut Printer::new(&mut buf, false)
                )
                .unwrap_err(),
                HermesError::Security(_)
            ));
            assert!(!outside.path().join("victim.json").exists());
        }
    }
}
