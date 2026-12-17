//! Command dispatch for interactive chat, headless turns, and management surfaces.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{SecondsFormat, Utc};
use hermes_agent::{AllowAllApprovalHandler, ApprovalHandler};
use hermes_core::{
    ApprovalMode, GatewayConfig, HermesConfig, HermesError, HermesResult, SecretScope, SessionId,
    ThemeName,
};
use hermes_cron::{CronExpr, CronScheduler, MissedRunPolicy, parse_schedule_input};
use hermes_gateway::{
    GatewayApprovalBroker, GatewayState, SessionTurnCoordinator, TelegramAdapter, TelegramPoller,
    TelegramPollerConfig, TurnControls,
};
use hermes_providers::{ModelCatalog, ModelInfo};
use hermes_security::PairingGate;
use hermes_skills::SkillFrontmatter;
use hermes_storage::{MemoryEntry, StateStore};
use hermes_tui::Palette;
use serde::Serialize;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::app::{
    AgentJobExecutor, Environment, build_full_native_registry, ensure_session, initial_tui_state,
    resolve_home, resolve_web_dist_dir, selected_theme,
};
use crate::driver::{AgentTuiDriver, InteractiveApprovalHandler};
use crate::output::{Printer, redact_display_text, redact_value, redacted_config_value};
use crate::{
    ChatArguments, Cli, Command, ConfigCommand, CronCommand, GatewayCommand, McpCommand,
    MemoryCommand, ModelCommand, SessionsCommand, SkillsCommand, ThemeCommand, ToolsCommand,
    commands_extra, doctor,
};

/// Execute parsed CLI arguments using `output` for all normal command output.
pub(crate) async fn execute(cli: &Cli, output: &mut dyn Write) -> HermesResult<()> {
    let mut printer = Printer::new(output, cli.json);
    match &cli.command {
        None => run_chat(cli, None, &mut printer).await,
        Some(Command::Chat(arguments)) => run_chat(cli, Some(arguments), &mut printer).await,
        Some(Command::Model(command)) => run_model(cli, command, &mut printer),
        Some(Command::Tools(command)) => run_tools(cli, command, &mut printer),
        Some(Command::Config(command)) => run_config(cli, command, &mut printer),
        Some(Command::Sessions(command)) => run_sessions(cli, command, &mut printer),
        Some(Command::Skills(command)) => run_skills(cli, command, &mut printer).await,
        Some(Command::Memory(command)) => run_memory(cli, command, &mut printer),
        Some(Command::Cron(command)) => run_cron(cli, command, &mut printer),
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
        Some(Command::Doctor) => doctor::execute(cli, &mut printer),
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
    let environment = Environment::load(cli)?;
    let (session_id, title) = arguments.map_or((None, None), |arguments| {
        (arguments.session.as_deref(), arguments.title.as_deref())
    });

    if let Some(prompt) = &cli.prompt {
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

fn run_sessions(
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
        SessionsCommand::Backup { dest } => {
            store.backup_to(dest)?;
            mutation_result(printer, "backed_up", &dest.display().to_string())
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
    let occurrences = expression.preview_next(Utc::now(), usize::from(count));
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

fn run_cron(cli: &Cli, command: &CronCommand, printer: &mut Printer<'_>) -> HermesResult<()> {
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
    let cron = Arc::new(
        CronScheduler::new(Arc::clone(&runtime.store), 4, MissedRunPolicy::RunOnce)?
            .with_secret_scope((*environment.secrets).clone()),
    );
    let (pairing_secret, pairing) = resolve_gateway_pairing(&environment)?;
    let coordinator = Arc::new(SessionTurnCoordinator::new());
    let controls = Arc::new(TurnControls::default());
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let telegram_poller = match environment.secrets.get("TELEGRAM_BOT_TOKEN") {
        Some(token) if !token.trim().is_empty() => {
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
            let poller_config = apply_telegram_poller_env_settings(
                build_telegram_poller_config(
                    &allowed_users,
                    &allowed_chats,
                    chat_restriction_configured,
                )?,
                environment.secrets.as_ref(),
            )?
            .with_offset_path(environment.home.root().join("telegram_offset"));
            let adapter = Arc::new(TelegramAdapter::new(
                token.as_str(),
                build_pairing_gate_from_secret(pairing_secret.as_ref())?,
            )?);
            let poller = Arc::new(
                TelegramPoller::new(
                    adapter,
                    Arc::clone(&runtime.agent),
                    Arc::clone(&runtime.store),
                    Arc::clone(&pairing),
                    Arc::clone(&approval_broker),
                    poller_config,
                )
                .with_turn_controls(Arc::clone(&controls))
                .with_coordinator(Arc::clone(&coordinator)),
            );
            poller.validate_offset_store().await?;
            Some(poller)
        }
        _ => None,
    };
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
    let server_task = tokio::spawn(hermes_gateway::serve_with_home(
        state,
        Some(environment.home.root().to_path_buf()),
        shutdown_rx,
    ));
    run_gateway_supervised(
        server_task,
        cron_task,
        telegram_task,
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
    }

    let _ = shutdown_tx.send(true);
    let deadline = tokio::time::Instant::now().checked_add(grace);
    let mut aborted = Vec::new();
    for (name, task) in [
        ("gateway server", server_task),
        ("cron scheduler", cron_task),
        ("Telegram poller", telegram_task),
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
        McpCommand::List => {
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
        "generated_at": format_time(Utc::now()),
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

fn format_time(time: chrono::DateTime<Utc>) -> String {
    time.to_rfc3339_opts(SecondsFormat::Secs, true)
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
            run_gateway_supervised(server, cron, None, shutdown_tx, async { Ok(()) }, grace),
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
            run_gateway_supervised(server, cron, telegram, shutdown_tx, async { Ok(()) }, grace),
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
