//! Extended CLI subcommands wiring `hermes-ecosystem`, `hermes-media`,
//! `hermes-platforms`, and the React 19 web dashboard.

use std::io::Read;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use crate::commands::format_time;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_ecosystem::skills_hub::MAX_SKILL_SCAN_FILE_BYTES;
use hermes_ecosystem::{
    BatchRunner, EvalRunner, HomeImporter, ImportApplyReport, ImportDisposition, ImportItem,
    ImportOptions, KanbanColumn, KanbanPriority, KanbanStore, OAuthClient, OAuthConfig,
    PluginGuard, PluginManager, ReleaseManifest, SemVer, SignatureStatus, SkillAuditVerdict,
    SkillSecurityScanner, SkillsHubClient, UpdateChecker, UpdateDecision, WorktreeManager,
    clear_tokens, load_tokens, parse_ed25519_public_key_hex,
};
use hermes_gateway::PlatformAdapter;
use hermes_media::{
    AudioFormat, DEFAULT_TTS_CHUNK_CHARS, VadConfig, VoiceMode, VoiceModeController,
    split_tts_sentences,
};
use hermes_platforms::{
    DeliveryLedger, MAX_LEDGER_ENTRIES, MatrixAdapter, MatrixConfig, MattermostAdapter,
    MattermostConfig, MsGraphAdapter, MsGraphConfig, NtfyAdapter, NtfyConfig, WhatsAppAdapter,
    WhatsAppConfig,
};
use hermes_security::{PairingGate, SsrfPolicy};
use serde_json::{Value, json};

use crate::app::{Environment, canonical_workspace, resolve_home, resolve_web_dist_dir};
use crate::commands::serve_gateway;
use crate::output::{Printer, redact_display_text, redact_value};
use crate::{
    AuthCommand, Cli, EvalCommand, ImportArguments, KanbanCommand, PluginsCommand,
    SkillHubSourceArgument, SkillsHubCommand, UpdateCommand, VoiceCommand, WebCommand,
    WorktreeCommand,
};

/// Maximum permitted size for a local release manifest JSON file (1 MiB).
const MAX_UPDATE_MANIFEST_BYTES: u64 = 1024 * 1024;

/// Maximum permitted size for a single local skill file, matching directory scans (16 MiB).
const MAX_AUDIT_SKILL_FILE_BYTES: u64 = MAX_SKILL_SCAN_FILE_BYTES as u64;

/// Well-known OAuth provider names checked when `hermes auth status` is invoked without a provider.
const DEFAULT_OAUTH_PROVIDERS: [&str; 5] = ["openai", "anthropic", "github", "google", "microsoft"];

/// Dispatch `hermes auth` subcommands.
pub(crate) fn run_auth(
    cli: &Cli,
    command: &AuthCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        AuthCommand::PkceUrl {
            provider,
            authorize_url,
            token_url,
            client_id,
            redirect_uri,
            scopes,
        } => {
            let config = OAuthConfig {
                provider: provider.clone(),
                authorize_url: authorize_url.clone(),
                token_url: token_url.clone(),
                device_authorization_url: None,
                client_id: client_id.clone(),
                scopes: scopes.clone(),
                redirect_uri: redirect_uri.clone(),
            };
            let client = OAuthClient::new(config)?;
            let auth_request = client.build_authorize_request()?;
            let value = json!({
                "provider": client.config().provider,
                "url": auth_request.url.as_str(),
                "state": auth_request.state,
                "code_challenge": auth_request.pkce.challenge(),
                "code_challenge_method": auth_request.pkce.method(),
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!("Provider: {}", client.config().provider))?;
                printer.line(&format!("Authorize URL: {}", auth_request.url))?;
                printer.line(&format!("CSRF state: {}", auth_request.state))?;
                printer.line(&format!(
                    "PKCE challenge ({}): {}",
                    auth_request.pkce.method(),
                    auth_request.pkce.challenge()
                ))
            }
        }
        AuthCommand::Status { provider } => {
            let environment = Environment::load(cli)?;
            if let Some(provider) = provider {
                let entry = auth_status_entry(provider, &environment.secrets)?;
                if printer.json {
                    printer.value(&entry)
                } else {
                    print_auth_status_line(&entry, printer)
                }
            } else {
                let mut entries = Vec::with_capacity(DEFAULT_OAUTH_PROVIDERS.len());
                for name in DEFAULT_OAUTH_PROVIDERS {
                    entries.push(auth_status_entry(name, &environment.secrets)?);
                }
                if printer.json {
                    printer.value(&json!({
                        "count": entries.len(),
                        "providers": entries,
                    }))
                } else {
                    for entry in &entries {
                        print_auth_status_line(entry, printer)?;
                    }
                    Ok(())
                }
            }
        }
        AuthCommand::Logout { provider } => {
            let home = resolve_home(cli)?;
            home.ensure_layout()?;
            let existed = SecretScope::mutate_locked(&home.env_file(), false, |scope| {
                let existed = load_tokens(provider, scope)?.is_some();
                clear_tokens(provider, scope)?;
                Ok((home.env_file().exists() || existed, existed))
            })?;
            if printer.json {
                printer.value(&json!({
                    "logged_out": true,
                    "provider": provider,
                    "had_tokens": existed,
                }))
            } else if existed {
                printer.line(&format!("Cleared OAuth tokens for '{provider}'."))
            } else {
                printer.line(&format!("No stored OAuth tokens found for '{provider}'."))
            }
        }
    }
}

fn auth_status_entry(provider: &str, secrets: &SecretScope) -> HermesResult<Value> {
    match load_tokens(provider, secrets)? {
        Some(tokens) => Ok(json!({
            "provider": provider,
            "authenticated": true,
            "token_type": tokens.token_type,
            "scope": tokens.scope,
            "expires_at": tokens.expires_at.map(format_time),
            "expired": tokens.is_expired(),
            "has_refresh_token": tokens.refresh_token.is_some(),
        })),
        None => Ok(json!({
            "provider": provider,
            "authenticated": false,
            "expired": false,
            "has_refresh_token": false,
        })),
    }
}

fn print_auth_status_line(entry: &Value, printer: &mut Printer<'_>) -> HermesResult<()> {
    let provider = entry["provider"].as_str().unwrap_or("");
    let authenticated = entry["authenticated"].as_bool().unwrap_or(false);
    let state = if !authenticated {
        "not authenticated"
    } else if entry["expired"].as_bool().unwrap_or(false) {
        "authenticated (expired)"
    } else {
        "authenticated"
    };
    printer.line(&format!("{provider:<16} {state}"))
}

/// Dispatch `hermes plugins` subcommands.
pub(crate) fn run_plugins(
    cli: &Cli,
    command: &PluginsCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let manager = PluginManager::from_home(&environment.home, PluginGuard::strict_default());
    match command {
        PluginsCommand::List => {
            let plugins = manager.list()?;
            if printer.json {
                let mut value = json!({
                    "count": plugins.len(),
                    "plugins": plugins,
                    "root": manager.root(),
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if plugins.is_empty() {
                printer.line("No plugins installed.")
            } else {
                for plugin in plugins {
                    printer.line(&format!(
                        "{:<24} {:<10} {:<10} {}",
                        plugin.name,
                        plugin.version,
                        if plugin.enabled {
                            "enabled"
                        } else {
                            "disabled"
                        },
                        plugin.entry
                    ))?;
                }
                Ok(())
            }
        }
        PluginsCommand::Install { path } => {
            let installed = manager.install(path)?;
            if printer.json {
                printer.value(&json!({
                    "installed": true,
                    "plugin": installed,
                }))
            } else if installed.enabled {
                printer.line(&format!(
                    "Installed plugin {} v{}.",
                    installed.name, installed.version
                ))
            } else {
                printer.line(&format!(
                    "Installed plugin {} v{} (left disabled; run `hermes plugins enable {}` to turn it on).",
                    installed.name, installed.version, installed.name
                ))
            }
        }
        PluginsCommand::Verify { name } => {
            let manifest = manager.verify(name)?;
            if printer.json {
                printer.value(&json!({
                    "verified": true,
                    "plugin": manifest,
                }))
            } else {
                printer.line(&format!(
                    "Verified plugin {} v{} (sha256 {}).",
                    manifest.name, manifest.version, manifest.sha256
                ))
            }
        }
        PluginsCommand::Enable { name } => {
            let entry = manager.enable(name)?;
            if printer.json {
                printer.value(&json!({
                    "enabled": true,
                    "plugin": entry,
                }))
            } else {
                printer.line(&format!("Enabled plugin {}.", entry.name))
            }
        }
        PluginsCommand::Disable { name } => {
            let entry = manager.disable(name)?;
            if printer.json {
                printer.value(&json!({
                    "enabled": false,
                    "plugin": entry,
                }))
            } else {
                printer.line(&format!("Disabled plugin {}.", entry.name))
            }
        }
        PluginsCommand::Uninstall { name } => {
            if !manager.uninstall(name)? {
                return Err(HermesError::NotFound(format!("plugin '{name}'")));
            }
            if printer.json {
                printer.value(&json!({
                    "result": "uninstalled",
                    "id": name,
                }))
            } else {
                printer.line(&format!("Uninstalled plugin {name}."))
            }
        }
    }
}

/// Dispatch `hermes kanban` subcommands backed by `<profile>/kanban.json`.
pub(crate) fn run_kanban(
    cli: &Cli,
    command: &KanbanCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let store = KanbanStore::open(environment.home.root().join("kanban.json"))?;
    match command {
        KanbanCommand::List { column } => {
            let cards = if let Some(col_raw) = column {
                let col = KanbanColumn::from_str(col_raw)?;
                store.filter_by_column(col)?
            } else {
                store.list_cards()?
            };
            if printer.json {
                let mut value = json!({
                    "count": cards.len(),
                    "cards": cards,
                    "path": store.path(),
                });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else if cards.is_empty() {
                printer.line("No kanban cards found.")
            } else {
                for card in cards {
                    printer.line(&format!(
                        "{}  [{:<11}] ({:<8}) {}",
                        card.id,
                        card.column.as_str(),
                        card.priority.as_str(),
                        redact_display_text(&card.title, &environment.secrets)
                    ))?;
                }
                Ok(())
            }
        }
        KanbanCommand::Create {
            title,
            description,
            column,
            priority,
            assignee,
            labels,
        } => {
            environment.home.ensure_layout()?;
            let col = KanbanColumn::from_str(column)?;
            let prio = KanbanPriority::from_str(priority)?;
            let card = store.create_card(
                title.clone(),
                description.clone(),
                col,
                prio,
                assignee.clone(),
                labels.clone(),
            )?;
            if printer.json {
                let mut value = json!({ "created": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Created kanban card {} [{}]: {}",
                    card.id,
                    card.column,
                    redact_display_text(&card.title, &environment.secrets)
                ))
            }
        }
        KanbanCommand::Move { id, column } => {
            let col = KanbanColumn::from_str(column)?;
            let card = store.move_card(id, col)?;
            if printer.json {
                let mut value = json!({ "moved": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Moved kanban card {} to {}.",
                    card.id, card.column
                ))
            }
        }
        KanbanCommand::Delete { id } => {
            let card = store.delete_card(id)?;
            if printer.json {
                let mut value = json!({ "deleted": true, "card": card });
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!("Deleted kanban card {}.", card.id))
            }
        }
    }
}

/// Dispatch `hermes import`.
///
/// Planning is strictly read-only, so a dry run (the default) never creates,
/// truncates, or replaces anything below the target home. Applying is
/// fail-closed: files whose content carries secret material are never written
/// unless the operator explicitly asks for scrubbed copies with
/// `--redact-secrets`. Existing targets are preserved unless `--overwrite` is set.
pub(crate) fn handle_import(
    cli: &Cli,
    arguments: &ImportArguments,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let options = ImportOptions {
        dry_run: !arguments.apply,
        redact_secrets: arguments.redact_secrets,
        overwrite: arguments.overwrite,
        ..Default::default()
    };
    let target_home = environment.home.root();
    let report = HomeImporter::apply_with_secrets(
        arguments.from.as_ecosystem(),
        &arguments.source_dir,
        target_home,
        &options,
        Some(environment.secrets.as_ref()),
    )?;
    let blocked_secrets = import_blocked_secret_count(&report.items);

    if cli.json || arguments.json {
        let value = import_report_value(arguments, target_home, &report, blocked_secrets);
        printer.value(&value)?;
    } else {
        print_import_report(arguments, target_home, &report, blocked_secrets, printer)?;
    }

    if arguments.apply && !arguments.redact_secrets && blocked_secrets > 0 {
        return Err(HermesError::Security(format!(
            "import blocked {blocked_secrets} secret-bearing item(s); nothing was written for them (re-run with --redact-secrets to import scrubbed copies)"
        )));
    }
    Ok(())
}

/// Render the human-readable import summary.
fn print_import_report(
    arguments: &ImportArguments,
    target_home: &Path,
    report: &ImportApplyReport,
    blocked_secrets: usize,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let mode = if report.dry_run { "DRY-RUN" } else { "APPLIED" };
    printer.line(&format!("Import {mode}: {}", report.source.as_str()))?;
    printer.line(&format!(
        "Source dir: {}",
        import_fragment(&arguments.source_dir.display().to_string())
    ))?;
    printer.line(&format!(
        "Target home: {}",
        import_fragment(&target_home.display().to_string())
    ))?;
    if report.dry_run {
        printer.line("No files were written; pass --apply to perform the import.")?;
    }
    printer.line(&format!(
        "Secrets: {}",
        if arguments.redact_secrets {
            "scrub detected secrets (--redact-secrets)"
        } else {
            "block secret-bearing files (fail closed)"
        }
    ))?;
    printer.line(&format!(
        "Items: {} total, {} planned, {} written, {} skipped, {} blocked ({blocked_secrets} secret-bearing)",
        report.items.len(),
        import_planned_count(&report.items),
        report.written_count,
        report.skipped_count,
        report.blocked_count
    ))?;

    if report.items.is_empty() {
        return printer.line("No importable artifacts were found in the source directory.");
    }

    for item in &report.items {
        printer.line(&format!(
            "  {:<13} {} -> {}{} [{}]",
            item.kind.as_str(),
            import_fragment(&item.source_rel),
            import_fragment(&item.target_rel),
            if item.redacted { " (scrubbed)" } else { "" },
            import_disposition_text(&item.disposition)
        ))?;
    }
    if report.dry_run && blocked_secrets > 0 {
        printer.line(
            "Blocked items were not written; pass --redact-secrets to import scrubbed copies.",
        )?;
    }
    Ok(())
}

/// Build the structured import summary without any source content.
fn import_report_value(
    arguments: &ImportArguments,
    target_home: &Path,
    report: &ImportApplyReport,
    blocked_secrets: usize,
) -> Value {
    let items = report
        .items
        .iter()
        .map(import_item_value)
        .collect::<Vec<_>>();
    json!({
        "source": report.source.as_str(),
        "source_dir": import_fragment(&arguments.source_dir.display().to_string()),
        "target_home": import_fragment(&target_home.display().to_string()),
        "dry_run": report.dry_run,
        "applied": !report.dry_run,
        "redact_secrets": arguments.redact_secrets,
        "overwrite": arguments.overwrite,
        "counts": {
            "total": report.items.len(),
            "planned": import_planned_count(&report.items),
            "written": report.written_count,
            "skipped": report.skipped_count,
            "blocked": report.blocked_count,
            "blocked_secrets": blocked_secrets,
        },
        "items": items,
    })
}

/// Describe one planned artifact without exposing its bytes.
fn import_item_value(item: &ImportItem) -> Value {
    json!({
        "kind": item.kind.as_str(),
        "source": import_fragment(&item.source_rel),
        "target": import_fragment(&item.target_rel),
        "bytes": item.bytes,
        "sha256": item.sha256,
        "redacted": item.redacted,
        "disposition": import_disposition_label(&item.disposition),
        "detail": import_disposition_detail(&item.disposition),
    })
}

fn import_planned_count(items: &[ImportItem]) -> usize {
    items
        .iter()
        .filter(|item| matches!(&item.disposition, ImportDisposition::Planned))
        .count()
}

fn import_blocked_secret_count(items: &[ImportItem]) -> usize {
    items
        .iter()
        .filter(|item| matches!(&item.disposition, ImportDisposition::BlockedSecret { .. }))
        .count()
}

fn import_disposition_label(disposition: &ImportDisposition) -> &'static str {
    match disposition {
        ImportDisposition::Planned => "planned",
        ImportDisposition::Written => "written",
        ImportDisposition::SkippedExists => "skipped-exists",
        ImportDisposition::BlockedSecret { .. } => "blocked-secret",
        ImportDisposition::BlockedUnsafePath { .. } => "blocked-unsafe-path",
        ImportDisposition::BlockedOversized { .. } => "blocked-oversized",
    }
}

fn import_disposition_detail(disposition: &ImportDisposition) -> Option<String> {
    match disposition {
        ImportDisposition::Planned | ImportDisposition::Written => None,
        other => Some(import_disposition_text(other)),
    }
}

fn import_disposition_text(disposition: &ImportDisposition) -> String {
    match disposition {
        ImportDisposition::Planned => "planned".to_owned(),
        ImportDisposition::Written => "written".to_owned(),
        ImportDisposition::SkippedExists => "skipped: target exists (pass --overwrite)".to_owned(),
        ImportDisposition::BlockedSecret { finding_count } => format!(
            "blocked: secret material detected ({finding_count} finding(s); pass --redact-secrets)"
        ),
        ImportDisposition::BlockedUnsafePath { reason } => {
            format!("blocked: unsafe path ({})", import_fragment(reason))
        }
        ImportDisposition::BlockedOversized { bytes } => {
            format!("blocked: oversized source file ({bytes} bytes)")
        }
    }
}

/// Redact secret-shaped text and escape terminal control characters for display.
fn import_fragment(text: &str) -> String {
    audit_one_line(&redact_display_text(text, &SecretScope::in_memory()))
}

/// Dispatch `hermes worktree` subcommands.
pub(crate) async fn run_worktree(
    cli: &Cli,
    command: &WorktreeCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    environment.home.ensure_layout()?;
    let worktrees_base = environment.home.root().join("worktrees");

    let repo_override = match command {
        WorktreeCommand::List { repo }
        | WorktreeCommand::Create { repo, .. }
        | WorktreeCommand::Remove { repo, .. }
        | WorktreeCommand::Prune { repo } => repo.as_deref(),
    };
    let repo_root = match repo_override {
        Some(path) => path.to_path_buf(),
        None => canonical_workspace()?,
    };
    let manager = WorktreeManager::new(repo_root, worktrees_base)?;

    match command {
        WorktreeCommand::List { .. } => {
            let worktrees = manager.list().await?;
            if printer.json {
                printer.value(&json!({
                    "count": worktrees.len(),
                    "worktrees": worktrees,
                }))
            } else if worktrees.is_empty() {
                printer.line("No git worktrees found.")
            } else {
                for wt in worktrees {
                    printer.line(&format!(
                        "{:<20} {:<24} {}",
                        wt.name,
                        if wt.branch.is_empty() {
                            "(detached)"
                        } else {
                            &wt.branch
                        },
                        wt.path.display()
                    ))?;
                }
                Ok(())
            }
        }
        WorktreeCommand::Create {
            name, branch, base, ..
        } => {
            let branch_name = branch.as_deref().unwrap_or(name.as_str());
            let info = manager.create(name, branch_name, base.as_deref()).await?;
            if printer.json {
                printer.value(&json!({
                    "created": true,
                    "worktree": info,
                }))
            } else {
                printer.line(&format!(
                    "Created worktree '{}' on branch '{}' at {}.",
                    info.name,
                    info.branch,
                    info.path.display()
                ))
            }
        }
        WorktreeCommand::Remove { name, force, .. } => {
            manager.remove(name, *force).await?;
            if printer.json {
                printer.value(&json!({
                    "removed": true,
                    "name": name,
                }))
            } else {
                printer.line(&format!("Removed worktree '{name}'."))
            }
        }
        WorktreeCommand::Prune { .. } => {
            let output = manager.prune().await?;
            if printer.json {
                printer.value(&json!({
                    "pruned": true,
                    "output": output.trim(),
                }))
            } else if output.trim().is_empty() {
                printer.line("Pruned stale worktree metadata.")
            } else {
                printer.text(&output)
            }
        }
    }
}

/// Dispatch `hermes eval` subcommands.
pub(crate) async fn run_eval(
    cli: &Cli,
    command: &EvalCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        EvalCommand::Inspect { suite } => {
            let cases = EvalRunner::load_jsonl(suite)?;
            if printer.json {
                printer.value(&json!({
                    "path": suite,
                    "count": cases.len(),
                    "cases": cases,
                }))
            } else if cases.is_empty() {
                printer.line("Evaluation suite contains 0 cases.")
            } else {
                printer.line(&format!(
                    "Evaluation suite {} ({} case(s)):",
                    suite.display(),
                    cases.len()
                ))?;
                for case in cases {
                    printer.line(&format!(
                        "  {:<24} contains={} regex={} tags={}",
                        case.id,
                        case.expected_contains.len(),
                        case.expected_regex.is_some(),
                        case.tags.join(",")
                    ))?;
                }
                Ok(())
            }
        }
        EvalCommand::Run {
            suite,
            concurrency,
            out_json,
            out_jsonl,
            dry_run,
        } => {
            let environment = Environment::load(cli)?;
            let batch = BatchRunner::new(*concurrency)?;
            let report = if *dry_run {
                let callback = Arc::new(|case: hermes_ecosystem::EvalCase| async move {
                    Ok::<String, HermesError>(case.prompt)
                });
                batch
                    .run_jsonl_file(suite, callback, out_json.as_deref(), out_jsonl.as_deref())
                    .await?
            } else {
                let runtime = Arc::new(environment.build_agent(cli).await?);
                let callback = Arc::new(move |case: hermes_ecosystem::EvalCase| {
                    let runtime = Arc::clone(&runtime);
                    async move {
                        let session = runtime
                            .agent
                            .new_session(&format!("eval:{}", case.id), "eval")?;
                        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
                        let outcome = runtime
                            .agent
                            .run_turn(&session.id, &case.prompt, cancel_rx)
                            .await?;
                        Ok::<String, HermesError>(outcome.final_response)
                    }
                });
                batch
                    .run_jsonl_file(suite, callback, out_json.as_deref(), out_jsonl.as_deref())
                    .await?
            };
            if printer.json {
                let mut value = serde_json::to_value(&report)?;
                redact_value(&mut value, &environment.secrets, None);
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Eval complete: {}/{} passed ({:.1}%), avg latency {:.1} ms.",
                    report.passed,
                    report.total,
                    report.pass_rate * 100.0,
                    report.avg_latency_ms
                ))
            }
        }
    }
}

/// Read a regular file without following links, returning `None` only when it is absent.
pub(crate) fn read_regular_bytes_bounded(
    path: &Path,
    label: &str,
    max_bytes: u64,
) -> HermesResult<Option<Vec<u8>>> {
    let Some((file, meta)) = hermes_core::open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    if meta.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    let capacity = usize::try_from(meta.len().min(64 * 1024)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(capacity);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > max_bytes {
        return Err(HermesError::Validation(format!(
            "{label} '{}' exceeds maximum size of {max_bytes} bytes",
            path.display()
        )));
    }
    Ok(Some(bytes))
}

/// Dispatch `hermes update` subcommands.
pub(crate) async fn run_update(
    cli: &Cli,
    command: &UpdateCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        UpdateCommand::Check {
            manifest_url,
            manifest_file,
            allow_downgrade,
            signing_key,
            require_signature: _,
            allow_unsigned,
        } => {
            let require_https = Environment::load(cli)?
                .effective_config(cli)?
                .security
                .require_https_downloads;
            if manifest_url.is_none() && manifest_file.is_none() {
                return Err(HermesError::Config(
                    "no update manifest configured; pass --manifest-url or --manifest-file"
                        .to_owned(),
                ));
            }
            let current = SemVer::parse(env!("CARGO_PKG_VERSION"))?;
            let require_sig = !*allow_unsigned;
            let url = manifest_url.clone().unwrap_or_default();
            let mut checker = UpdateChecker::new(current, url)
                .with_allow_downgrade(*allow_downgrade)
                .with_require_https_downloads(require_https)
                .with_require_signature(require_sig);
            if let Some(raw_key) = signing_key {
                checker = checker.with_trusted_public_key(parse_ed25519_public_key_hex(raw_key)?);
            }

            let (decision, signature_status) = if let Some(path) = manifest_file {
                let bytes =
                    read_regular_bytes_bounded(path, "update manifest", MAX_UPDATE_MANIFEST_BYTES)?
                        .ok_or_else(|| {
                            HermesError::Io(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                format!("update manifest not found: {}", path.display()),
                            ))
                        })?;
                let manifest: ReleaseManifest = serde_json::from_slice(&bytes)?;
                if manifest.sha256.len() != 64
                    || !manifest.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
                {
                    return Err(HermesError::Validation(
                        "release manifest sha256 must be a 64-character hex digest".to_owned(),
                    ));
                }
                let parsed_download = SsrfPolicy::validate_url(&manifest.download_url, false)?;
                if require_https && parsed_download.scheme() != "https" {
                    return Err(HermesError::Security(
                        "refusing non-HTTPS update download_url while require_https_downloads is enabled"
                            .to_owned(),
                    ));
                }
                let signature_status = checker.verify_manifest(&manifest)?;
                let decision = checker.evaluate_manifest(&manifest);
                (decision, signature_status)
            } else {
                let (signature_status, decision) = checker.check_with_signature_status().await?;
                (decision, signature_status)
            };

            if printer.json {
                printer.value(&json!({
                    "current_version": current.to_string(),
                    "allow_downgrade": allow_downgrade,
                    "signature_status": signature_status,
                    "decision": decision,
                }))
            } else {
                if signature_status == SignatureStatus::Unsigned {
                    printer.line(
                        "Warning: release manifest is unsigned; pass --signing-key <hex> to verify Ed25519 signatures.",
                    )?;
                }
                match &decision {
                    UpdateDecision::UpToDate { current, latest } => {
                        printer.line(&format!("Hermes {current} is up to date (latest {latest})."))
                    }
                    UpdateDecision::Available { current, release } => printer.line(&format!(
                        "Update available: {} -> {} ({}).",
                        current, release.version, release.download_url
                    )),
                    UpdateDecision::BlockedDowngrade { current, candidate } => {
                        printer.line(&format!(
                            "Blocked downgrade from {current} to {candidate} (use --allow-downgrade to override)."
                        ))
                    }
                    UpdateDecision::DigestMismatch { expected, actual } => printer.line(&format!(
                        "Update rejected: digest mismatch (expected {expected}, got {actual})."
                    )),
                }
            }
        }
    }
}

fn audit_one_line(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            c if c.is_control()
                || matches!(
                    c,
                    '\u{0085}'
                        | '\u{2028}'
                        | '\u{2029}'
                        | '\u{00ad}'
                        | '\u{034f}'
                        | '\u{061c}'
                        | '\u{180e}'
                        | '\u{200b}'..='\u{200f}'
                        | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{206f}'
                        | '\u{feff}'
                        | '\u{e0000}'..='\u{e007f}'
                ) =>
            {
                output.extend(c.escape_unicode());
            }
            c => output.push(c),
        }
    }
    output
}

/// Build a configured Skills Hub client with optional explicit source index URL.
fn skills_hub_client(
    require_https: bool,
    source: Option<SkillHubSourceArgument>,
    index_url: Option<&str>,
    force: bool,
    index_cache_dir: Option<&Path>,
) -> SkillsHubClient {
    let mut client = SkillsHubClient::new()
        .with_optional_skills_dir_from_env()
        .with_require_https_downloads(require_https)
        .with_force_replace(force);
    if let Some(dir) = index_cache_dir {
        client = client.with_index_cache_dir(dir);
    }
    if let (Some(source), Some(index_url)) = (source, index_url) {
        client.with_source_url(source.as_ecosystem(), index_url)
    } else {
        // The official source resolves packaged optional skills without an index URL;
        // the other sources remain unconfigured and fail clearly.
        client
    }
}

/// Execute `hermes skills hub search`.
async fn run_skills_hub_search(
    client: SkillsHubClient,
    query: &str,
    source: Option<SkillHubSourceArgument>,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let entries = client
        .search(query, source.map(SkillHubSourceArgument::as_ecosystem))
        .await?;
    if printer.json {
        printer.value(&json!({
            "count": entries.len(),
            "entries": entries,
        }))
    } else if entries.is_empty() {
        printer.line("No matching skills found in Skills Hub.")
    } else {
        for entry in entries {
            printer.line(&format!(
                "{:<24} {:<10} [{:<9}] {}",
                entry.name, entry.version, entry.source, entry.description
            ))?;
        }
        Ok(())
    }
}

/// Dispatch `hermes skills hub` subcommands.
pub(crate) async fn run_skills_hub(
    cli: &Cli,
    command: &SkillsHubCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let require_https = environment
        .effective_config(cli)?
        .security
        .require_https_downloads;
    let index_cache_dir = environment.home.cache_dir().join("skills-hub");
    match command {
        SkillsHubCommand::Search {
            query,
            source,
            index_url,
        } => {
            let client = skills_hub_client(
                require_https,
                *source,
                index_url.as_deref(),
                false,
                Some(&index_cache_dir),
            );
            run_skills_hub_search(client, query, *source, printer).await
        }
        SkillsHubCommand::Audit { path } => {
            let scanner = SkillSecurityScanner::new();
            let meta = std::fs::symlink_metadata(path).map_err(HermesError::Io)?;
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing to audit symlink '{}'",
                    path.display()
                )));
            }
            let report = if meta.file_type().is_dir() {
                scanner.scan_directory(path)?
            } else {
                let bytes =
                    read_regular_bytes_bounded(path, "skill file", MAX_AUDIT_SKILL_FILE_BYTES)?
                        .ok_or_else(|| {
                            HermesError::Io(std::io::Error::new(
                                std::io::ErrorKind::NotFound,
                                format!("skill file not found: {}", path.display()),
                            ))
                        })?;
                let content = String::from_utf8(bytes).map_err(|error| {
                    HermesError::Validation(format!(
                        "skill file '{}' is not valid UTF-8: {error}",
                        path.display()
                    ))
                })?;
                scanner.scan_content(&content, &[])
            };
            if printer.json {
                printer.value(&json!({
                    "path": path,
                    "verdict": report.verdict,
                    "passed": report.is_passed(),
                    "blocked": report.is_blocked(),
                    "finding_count": report.findings.len(),
                    "rule_count": scanner.rule_count(),
                    "findings": report.findings,
                }))
            } else {
                let label = match report.verdict {
                    SkillAuditVerdict::Passed => "PASSED",
                    SkillAuditVerdict::Warn => "WARN",
                    SkillAuditVerdict::Blocked => "BLOCKED",
                };
                printer.line(&format!(
                    "Skill audit {}: {} ({} finding(s), {} rules)",
                    audit_one_line(&path.display().to_string()),
                    label,
                    report.findings.len(),
                    scanner.rule_count()
                ))?;
                for finding in &report.findings {
                    printer.line(&format!(
                        "  [{:?}] {} ({}): {}",
                        finding.severity,
                        finding.rule,
                        audit_one_line(&finding.file),
                        audit_one_line(&finding.detail)
                    ))?;
                }
                Ok(())
            }
        }
        SkillsHubCommand::Install {
            name,
            source,
            index_url,
            force,
        } => {
            environment.home.ensure_layout()?;
            let install_cache_dir = environment.home.cache_dir().join("skills-hub");
            let client = skills_hub_client(
                require_https,
                *source,
                index_url.as_deref(),
                *force,
                Some(&install_cache_dir),
            );
            let entries = client
                .search(name, source.map(SkillHubSourceArgument::as_ecosystem))
                .await?;
            let entry = entries
                .into_iter()
                .find(|candidate| candidate.name == *name)
                .ok_or_else(|| {
                    HermesError::NotFound(format!("skill '{name}' not found in Skills Hub"))
                })?;
            let lock_path = environment.home.root().join("skills.lock.json");
            let installed = client
                .install(&entry, &environment.home.skills_dir(), &lock_path)
                .await?;
            if printer.json {
                printer.value(&json!({
                    "installed": true,
                    "name": installed.entry.name,
                    "version": installed.entry.version,
                    "source": installed.entry.source,
                    "installed_dir": installed.installed_dir,
                    "audit": installed.audit_report,
                }))
            } else {
                printer.line(&format!(
                    "Installed skill '{}' v{} to {}.",
                    installed.entry.name,
                    installed.entry.version,
                    installed.installed_dir.display()
                ))
            }
        }
    }
}

/// Dispatch `hermes voice` subcommands.
pub(crate) fn run_voice(
    cli: &Cli,
    command: &VoiceCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    match command {
        VoiceCommand::Status => {
            let controller = VoiceModeController::new(VoiceMode::PushToTalk);
            let vad = VadConfig::default();
            let formats = [
                AudioFormat::Wav,
                AudioFormat::Mp3,
                AudioFormat::Ogg,
                AudioFormat::Flac,
                AudioFormat::Webm,
                AudioFormat::M4a,
                AudioFormat::Pcm16,
            ];
            let value = json!({
                "mode": controller.state().mode,
                "supported_modes": ["push_to_talk", "wake_word", "continuous"],
                "listening": controller.state().listening,
                "muted": controller.state().muted,
                "default_tts_chunk_chars": DEFAULT_TTS_CHUNK_CHARS,
                "vad": {
                    "energy_threshold": vad.energy_threshold,
                    "min_speech_frames": vad.min_speech_frames,
                    "min_silence_frames": vad.min_silence_frames,
                },
                "audio_formats": formats.map(AudioFormat::as_str),
                "providers": {
                    "openai_tts_stt": environment.secrets.get("OPENAI_API_KEY").is_some(),
                    "elevenlabs_tts": environment.secrets.get("ELEVENLABS_API_KEY").is_some(),
                    "fal_media": environment.secrets.get("FAL_KEY").is_some(),
                },
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer
                    .line("Voice runtime: push_to_talk (push_to_talk, wake_word, continuous)")?;
                printer.line(&format!(
                    "Default TTS chunk size: {DEFAULT_TTS_CHUNK_CHARS} chars"
                ))?;
                printer.line(&format!(
                    "Providers: openai={} elevenlabs={} fal={}",
                    environment.secrets.get("OPENAI_API_KEY").is_some(),
                    environment.secrets.get("ELEVENLABS_API_KEY").is_some(),
                    environment.secrets.get("FAL_KEY").is_some()
                ))
            }
        }
        VoiceCommand::Chunk { text, max_chars } => {
            if *max_chars == 0 {
                return Err(HermesError::Validation(
                    "--max-chars must be at least 1".to_owned(),
                ));
            }
            let redacted = redact_display_text(text, &environment.secrets);
            let chunks = split_tts_sentences(&redacted, *max_chars);
            if printer.json {
                printer.value(&json!({
                    "max_chars": max_chars,
                    "count": chunks.len(),
                    "chunks": chunks,
                }))
            } else if chunks.is_empty() {
                printer.line("No chunks generated.")
            } else {
                for (index, chunk) in chunks.iter().enumerate() {
                    printer.line(&format!("[{}] {chunk}", index + 1))?;
                }
                Ok(())
            }
        }
    }
}

/// Dispatch `hermes web` subcommands for the React 19 web dashboard.
pub(crate) async fn run_web(
    cli: &Cli,
    command: &WebCommand,
    printer: &mut Printer<'_>,
) -> HermesResult<()> {
    match command {
        WebCommand::Status { dist_dir } => {
            let environment = Environment::load(cli)?;
            let gateway = environment.effective_config(cli)?.gateway;
            let resolved = resolve_web_dist_dir(dist_dir.as_deref());
            let index_html = resolved.join("index.html");
            let available = index_html.is_file();
            let asset_count = count_assets(&resolved.join("assets"));
            let gateway_url = format!("http://{}:{}", gateway.bind, gateway.port);
            let value = json!({
                "dist_dir": resolved,
                "index_html": index_html,
                "available": available,
                "asset_count": asset_count,
                "bind": gateway.bind,
                "port": gateway.port,
                "gateway_url": gateway_url,
                "security_headers": [
                    "X-Content-Type-Options: nosniff",
                    "X-Frame-Options: DENY",
                    "Referrer-Policy: no-referrer",
                    "Content-Security-Policy",
                ],
            });
            if printer.json {
                printer.value(&value)
            } else {
                printer.line(&format!(
                    "Web dashboard: {} ({})",
                    resolved.display(),
                    if available { "ready" } else { "not built" }
                ))?;
                printer.line(&format!("Static assets: {asset_count}"))?;
                printer.line(&format!("Gateway target: {gateway_url}"))
            }
        }
        WebCommand::Serve {
            bind,
            port,
            dist_dir,
        } => {
            let resolved = resolve_web_dist_dir(dist_dir.as_deref());
            if !resolved.join("index.html").is_file() {
                return Err(HermesError::NotFound(format!(
                    "web dashboard bundle missing '{}'; run `make web-build` or pass --dist-dir",
                    resolved.join("index.html").display()
                )));
            }
            serve_gateway(cli, bind.as_deref(), *port, Some(resolved), printer).await
        }
    }
}

fn count_assets(assets_dir: &Path) -> usize {
    std::fs::read_dir(assets_dir).map_or(0, |entries| entries.filter_map(Result::ok).count())
}

/// Dispatch `hermes gateway platforms` listing all 9 supported chat platforms,
/// pairing readiness, and `DeliveryLedger` state.
pub(crate) fn run_gateway_platforms(cli: &Cli, printer: &mut Printer<'_>) -> HermesResult<()> {
    let environment = Environment::load(cli)?;
    let config = environment.effective_config(cli)?;

    let whatsapp_status = inspect_whatsapp(&environment.secrets);
    let msgraph_status = inspect_msgraph(&environment.secrets);
    let ntfy_status = inspect_ntfy(&environment.secrets);
    let matrix_status = inspect_matrix(&environment.secrets);
    let mattermost_status = inspect_mattermost(&environment.secrets);

    let ledger_path = environment.home.root().join("delivery-ledger.json");
    let (ledger, persisted) = load_delivery_ledger(&ledger_path)?;

    let platforms = vec![
        json!({
            "platform": "telegram",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/telegram",
            "configured": environment.secrets.get("TELEGRAM_BOT_TOKEN").is_some(),
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        json!({
            "platform": "discord",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/discord",
            "configured": environment.secrets.get("DISCORD_BOT_TOKEN").is_some(),
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        json!({
            "platform": "slack",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/slack",
            "configured": environment.secrets.get("SLACK_BOT_TOKEN").is_some(),
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        whatsapp_status,
        msgraph_status,
        json!({
            "platform": "webhook",
            "crate": "hermes-gateway",
            "webhook": "POST /webhooks/webhook",
            "configured": environment.secrets.get("HERMES_GATEWAY_WEBHOOK_SECRET").is_some(),
            "auth": "HMAC-SHA256 + PairingGate",
        }),
        ntfy_status,
        matrix_status,
        mattermost_status,
    ];

    let value = json!({
        "count": platforms.len(),
        "platforms": platforms,
        "pairing": {
            "allow_from_count": config.gateway.allow_from.len(),
            "allow_admin_from_count": config.gateway.allow_admin_from.len(),
            "pairing_secret_configured": environment.secrets.get("HERMES_PAIRING_SECRET").is_some(),
            "webhook_secret_configured": environment.secrets.get("HERMES_GATEWAY_WEBHOOK_SECRET").is_some(),
        },
        "delivery_ledger": {
            "path": ledger_path,
            "persisted": persisted,
            "entries": ledger.len(),
            "capacity": ledger.capacity(),
            "default_max_entries": MAX_LEDGER_ENTRIES,
        },
    });

    if printer.json {
        printer.value(&value)
    } else {
        printer.line("Supported gateway chat platforms:")?;
        for item in &platforms {
            printer.line(&format!(
                "  {:<10} {:<18} {:<44} configured={}",
                item["platform"].as_str().unwrap_or(""),
                item["crate"].as_str().unwrap_or(""),
                item["webhook"].as_str().unwrap_or("outbound-only"),
                item["configured"].as_bool().unwrap_or(false)
            ))?;
        }
        printer.line(&format!(
            "Pairing: {} allowlisted sender(s), {} admin(s)",
            config.gateway.allow_from.len(),
            config.gateway.allow_admin_from.len()
        ))?;
        printer.line(&format!(
            "Delivery ledger: {}/{} entries ({})",
            ledger.len(),
            ledger.capacity(),
            if persisted { "persisted" } else { "in-memory" }
        ))
    }
}

fn inspect_whatsapp(secrets: &SecretScope) -> Value {
    let phone_id = secrets.get("WHATSAPP_PHONE_NUMBER_ID");
    let access_token = secrets.get("WHATSAPP_ACCESS_TOKEN");
    let app_secret = secrets.get("WHATSAPP_APP_SECRET");
    let verify_token = secrets.get("WHATSAPP_VERIFY_TOKEN");

    let (configured, api_base, validation_error) = match (
        phone_id.as_deref(),
        access_token.as_deref(),
        app_secret.as_deref(),
        verify_token.as_deref(),
    ) {
        (Some(phone), Some(token), Some(secret), Some(verify)) => {
            let result = WhatsAppConfig::new(phone, token, secret, verify).and_then(|cfg| {
                let gate = PairingGate::new(b"whatsapp-status-check")?;
                WhatsAppAdapter::new(cfg, gate)
            });
            match result {
                Ok(adapter) => (
                    adapter.platform() == "whatsapp",
                    Some(adapter.config().api_base().to_owned()),
                    None,
                ),
                Err(error) => (
                    false,
                    None,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None, None),
    };

    json!({
        "platform": "whatsapp",
        "crate": "hermes-platforms",
        "webhook": "GET/POST /webhooks/whatsapp",
        "configured": configured,
        "api_base": api_base,
        "validation_error": validation_error,
        "auth": "hub.verify_token + X-Hub-Signature-256 + PairingGate",
    })
}

fn inspect_msgraph(secrets: &SecretScope) -> Value {
    let tenant_id = secrets.get("MSGRAPH_TENANT_ID");
    let access_token = secrets.get("MSGRAPH_ACCESS_TOKEN");
    let client_state = secrets.get("MSGRAPH_CLIENT_STATE");

    let (configured, api_base, validation_error) = match (
        tenant_id.as_deref(),
        access_token.as_deref(),
        client_state.as_deref(),
    ) {
        (Some(tenant), Some(token), Some(state)) => {
            let result = MsGraphConfig::new(tenant, token, state).and_then(|cfg| {
                let gate = PairingGate::new(b"msgraph-status-check")?;
                MsGraphAdapter::new(cfg, gate)
            });
            match result {
                Ok(adapter) => (
                    adapter.platform() == "msgraph",
                    Some(adapter.config().api_base().to_owned()),
                    None,
                ),
                Err(error) => (
                    false,
                    None,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None, None),
    };

    json!({
        "platform": "msgraph",
        "crate": "hermes-platforms",
        "webhook": "POST /webhooks/msgraph?validationToken=...",
        "configured": configured,
        "api_base": api_base,
        "validation_error": validation_error,
        "auth": "validationToken + clientState + PairingGate",
    })
}

fn inspect_ntfy(secrets: &SecretScope) -> Value {
    let server_url = secrets.get("NTFY_SERVER_URL");
    let auth_token = secrets.get("NTFY_AUTH_TOKEN");

    // The raw server URL (which may be private or credential-bearing) and
    // the token are never emitted; only their presence is reported.
    let (configured, validation_error) = match (server_url.as_deref(), auth_token.as_deref()) {
        (Some(url), token) => {
            let result = NtfyConfig::new()
                .with_server_url(url)
                .and_then(|config| match token {
                    Some(token) => config.with_auth_token(token),
                    None => Ok(config),
                })
                .and_then(NtfyAdapter::new);
            match result {
                Ok(adapter) => (adapter.platform() == "ntfy", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        (None, _) => (false, None),
    };

    json!({
        "platform": "ntfy",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "configured": configured,
        "has_server_url": server_url.is_some(),
        "has_auth_token": auth_token.is_some(),
        "validation_error": validation_error,
        "auth": "Optional Bearer token (outbound-only)",
    })
}

fn inspect_matrix(secrets: &SecretScope) -> Value {
    let homeserver_url = secrets.get("MATRIX_HOMESERVER_URL");
    let access_token = secrets.get("MATRIX_ACCESS_TOKEN");

    // The raw homeserver URL and access token are never emitted; only their
    // presence is reported.
    let (configured, validation_error) = match (homeserver_url.as_deref(), access_token.as_deref())
    {
        (Some(url), Some(token)) => {
            match MatrixConfig::new(url, token).and_then(MatrixAdapter::new) {
                Ok(adapter) => (adapter.platform() == "matrix", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None),
    };

    json!({
        "platform": "matrix",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "configured": configured,
        "has_homeserver_url": homeserver_url.is_some(),
        "has_access_token": access_token.is_some(),
        "validation_error": validation_error,
        "auth": "Bearer access token (outbound-only)",
    })
}

fn inspect_mattermost(secrets: &SecretScope) -> Value {
    let server_url = secrets.get("MATTERMOST_URL");
    let bot_token = secrets.get("MATTERMOST_TOKEN");

    // The raw server URL (which may be private or credential-bearing) and the
    // bot token are never emitted; only their presence is reported.
    let (configured, validation_error) = match (server_url.as_deref(), bot_token.as_deref()) {
        (Some(url), Some(token)) => {
            match MattermostConfig::new(url, token).and_then(MattermostAdapter::new) {
                Ok(adapter) => (adapter.platform() == "mattermost", None),
                Err(error) => (
                    false,
                    Some(redact_display_text(&error.to_string(), secrets)),
                ),
            }
        }
        _ => (false, None),
    };

    json!({
        "platform": "mattermost",
        "crate": "hermes-platforms",
        "webhook": Value::Null,
        "configured": configured,
        "has_server_url": server_url.is_some(),
        "has_bot_token": bot_token.is_some(),
        "validation_error": validation_error,
        "auth": "Bearer bot token (outbound-only)",
    })
}

/// Maximum permitted size for a persisted delivery ledger JSON file (16 MiB).
pub(crate) const MAX_LEDGER_FILE_BYTES: u64 = 16 * 1024 * 1024;

pub(crate) fn load_delivery_ledger(path: &Path) -> HermesResult<(DeliveryLedger, bool)> {
    let Some(bytes) = read_regular_bytes_bounded(path, "delivery ledger", MAX_LEDGER_FILE_BYTES)?
    else {
        return Ok((DeliveryLedger::new(), false));
    };
    let raw = String::from_utf8(bytes).map_err(|error| {
        HermesError::Validation(format!(
            "delivery ledger '{}' is not valid UTF-8: {error}",
            path.display()
        ))
    })?;
    Ok((DeliveryLedger::from_json(&raw)?, true))
}

#[cfg(test)]
mod tests {
    use super::audit_one_line;

    #[test]
    fn audit_one_line_escapes_terminal_controls_and_backslashes() {
        assert_eq!(audit_one_line("plain café 北"), "plain café 北");
        assert_eq!(
            audit_one_line("a\\b\n\t\r\u{1b}\u{202e}\u{200b}\u{2028}"),
            "a\\\\b\\n\\t\\r\\u{1b}\\u{202e}\\u{200b}\\u{2028}"
        );
        assert_eq!(audit_one_line(r"\n"), r"\\n");
    }

    #[test]
    fn audit_one_line_escapes_boundaries_and_path_escape_details() {
        for (scalar, expected) in [
            ('\n', r"\n"),
            ('\r', r"\r"),
            ('\t', r"\t"),
            ('\u{0000}', r"\u{0}"),
            ('\u{0001}', r"\u{1}"),
            ('\u{0008}', r"\u{8}"),
            ('\u{000b}', r"\u{b}"),
            ('\u{000c}', r"\u{c}"),
            ('\u{001b}', r"\u{1b}"),
            ('\u{001f}', r"\u{1f}"),
            ('\u{007f}', r"\u{7f}"),
            ('\u{0080}', r"\u{80}"),
            ('\u{0085}', r"\u{85}"),
            ('\u{009f}', r"\u{9f}"),
            ('\u{00ad}', r"\u{ad}"),
            ('\u{034f}', r"\u{34f}"),
            ('\u{061c}', r"\u{61c}"),
            ('\u{180e}', r"\u{180e}"),
            ('\u{200b}', r"\u{200b}"),
            ('\u{200f}', r"\u{200f}"),
            ('\u{2028}', r"\u{2028}"),
            ('\u{2029}', r"\u{2029}"),
            ('\u{202a}', r"\u{202a}"),
            ('\u{202e}', r"\u{202e}"),
            ('\u{2060}', r"\u{2060}"),
            ('\u{2066}', r"\u{2066}"),
            ('\u{2069}', r"\u{2069}"),
            ('\u{206f}', r"\u{206f}"),
            ('\u{feff}', r"\u{feff}"),
            ('\u{e0000}', r"\u{e0000}"),
            ('\u{e007f}', r"\u{e007f}"),
        ] {
            let escaped = audit_one_line(&scalar.to_string());
            assert_eq!(escaped, expected, "U+{:04X}", u32::from(scalar));
            assert!(
                !escaped.contains(scalar),
                "output retained U+{:04X}",
                u32::from(scalar)
            );
        }

        let detail = "path_escape: root/bad\n\u{1b}\u{202e}\\name";
        let escaped = audit_one_line(detail);
        assert_eq!(escaped, "path_escape: root/bad\\n\\u{1b}\\u{202e}\\\\name");
        for scalar in ['\n', '\u{1b}', '\u{202e}'] {
            assert!(!escaped.contains(scalar));
        }
    }
}
