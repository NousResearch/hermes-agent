//! Bounded upstream WebSocket JSON-RPC methods with strict ownership and redaction.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{
    DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, I18nCatalog, Role, SessionId,
    SessionMetadata, TokenUsage, normalize_language, validate_profile_name,
};
use hermes_security::Redactor;
use serde_json::{Map, Value, json};

use crate::server::{
    RuntimeState, SESSION_HISTORY_MAX_BYTES, WsConnectionState, ensure_ws_request_ownership,
    redact_json_value_with_secrets, run_blocking_storage, sanitize_hermes_error_message,
    ws_rpc_error, ws_rpc_result,
};

pub(crate) const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;
pub(crate) const METHOD_NOT_FOUND: i64 = -32601;
pub(crate) const NOT_FOUND: i64 = -32004;
const MAX_CATALOG_ENTRIES: usize = 512;
const MAX_MCP_ENTRIES: usize = 256;
const MAX_PROFILE_ENTRIES: usize = 1_000;
const MAX_PREFIX_BYTES: usize = 1_024;
const MAX_CLIENT_CAPABILITIES: usize = 64;
const MAX_CLIENT_CAPABILITY_BYTES: usize = 64;
const MAX_EVENT_LIMIT: usize = 200;
const MAX_STATS_MESSAGES: usize = 1_000;
const MAX_EVENT_BYTES: usize = 256 * 1024;
const AGGREGATE_PAGE_SIZE: usize = 250;
const MAX_AGGREGATE_SESSIONS: usize = 1_000;
const MAX_AGGREGATE_SCAN_ROWS: usize = MAX_AGGREGATE_SESSIONS * 4;
const MAX_JOB_ID_BYTES: usize = 256;
const MAX_I18N_ENTRIES: usize = 500;

const LEGACY_READ_METHODS: &[&str] = &[
    "approval.pending",
    "cron.list",
    "health",
    "session.active_list",
    "session.history",
    "session.list",
    "session.most_recent",
    "session.status",
];
const LEGACY_WRITE_METHODS: &[&str] = &[
    "approval.respond",
    "auth",
    "detached.deliver",
    "prompt.submit",
    "session.close",
    "session.create",
    "session.delete",
    "session.interrupt",
    "session.steer",
    "session.title",
    "turn.cancel",
    "turn.send",
    "turn.steer",
];
const READ_METHODS: &[&str] = &[
    "agents.list",
    "client.capabilities",
    "commands.catalog",
    "complete.path",
    "complete.slash",
    "config.get",
    "config.show",
    "delegation.status",
    "gateway.capabilities",
    "i18n.catalog",
    "i18n.languages",
    "insights.get",
    "mcp.catalog",
    "mcp.servers.list",
    "mcp.servers.status",
    "model.options",
    "ping",
    "plugins.list",
    "process.list",
    "profiles.describe",
    "profiles.list",
    "rollback.diff",
    "rollback.list",
    "rollback.session_diff",
    "session.context_breakdown",
    "session.control.read",
    "session.events.since",
    "session.events.stats",
    "session.usage",
    "setup.runtime_check",
    "setup.status",
    "subagent.list",
    "subagent.roster",
    "subagent.tail",
    "tools.list",
    "tools.show",
    "toolsets.list",
    "usage.bars",
    "verification.status",
];
const WRITE_METHODS: &[&str] = &[
    "cron.manage",
    "mcp.servers.add",
    "mcp.servers.remove",
    "mcp.servers.set_api_key",
    "mcp.servers.test",
    "process.kill",
    "process.stop",
    "rollback.restore",
    "session.resume",
    "skills.manage",
    "skills.reload",
    "subagent.interrupt",
    "subagent.steer",
];
const EXCLUDED_SURFACES: &[&str] = &["shared_metrics", "billing", "free_tier", "shell.exec"];
const SUPPORTED_CLIENT_CAPABILITIES: &[&str] = &[
    "canonical_session_authority",
    "client_capabilities",
    "commands_catalog",
    "i18n_catalog",
    "session_events",
    "session_ownership",
];
const SUPPORTED_LOCALES: &[&str] = &[
    "af", "ar", "de", "en", "es", "fr", "ga", "hu", "it", "ja", "ko", "pt", "ru", "tr", "uk", "zh",
    "zh-hant",
];

pub(crate) type RpcResult = Result<Value, (i64, String)>;

pub(crate) fn is_ws_rpc_read_method(method: &str) -> bool {
    READ_METHODS.contains(&method)
}

pub(crate) fn is_ws_rpc_write_method(method: &str) -> bool {
    WRITE_METHODS.contains(&method)
}

pub(crate) fn is_async_ws_rpc_read_method(method: &str) -> bool {
    matches!(
        method,
        "rollback.list" | "rollback.diff" | "rollback.session_diff"
    )
}

fn supported_methods() -> Vec<&'static str> {
    LEGACY_READ_METHODS
        .iter()
        .chain(LEGACY_WRITE_METHODS)
        .chain(READ_METHODS)
        .chain(WRITE_METHODS)
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn response_id(value: &Value) -> Value {
    value.get("id").cloned().unwrap_or(Value::Null)
}

pub(crate) fn redacted_text(state: &RuntimeState, text: &str) -> String {
    let redacted = Redactor::redact_text(text, state.secrets());
    if let Some(scope) = state.agent.profile_secrets() {
        Redactor::redact_text(&redacted, Some(scope.as_ref()))
    } else {
        redacted
    }
}

fn redacted_result(state: &RuntimeState, value: Value) -> Value {
    let redacted = redact_json_value_with_secrets(value, state.secrets());
    if let Some(scope) = state.agent.profile_secrets() {
        redact_json_value_with_secrets(redacted, Some(scope.as_ref()))
    } else {
        redacted
    }
}

fn finish_response(state: &RuntimeState, id: Value, result: RpcResult) -> Value {
    match result {
        Ok(value) => ws_rpc_result(id, redacted_result(state, value)),
        Err((code, message)) => {
            let message = redacted_text(state, &message);
            ws_rpc_error(id, code, &message, None, state.secrets())
        }
    }
}

pub(crate) fn internal_error(error: &HermesError) -> (i64, String) {
    match error {
        HermesError::Validation(_) | HermesError::Protocol(_) => {
            (INVALID_PARAMS, "Invalid request".to_owned())
        }
        HermesError::NotFound(_) => (NOT_FOUND, "Not found".to_owned()),
        HermesError::Security(_) => (-32001, "Forbidden".to_owned()),
        _ => (INTERNAL_ERROR, sanitize_hermes_error_message(error)),
    }
}

pub(crate) fn invalid(message: impl Into<String>) -> (i64, String) {
    (INVALID_PARAMS, message.into())
}

fn params_object(params: &Value) -> Result<&Map<String, Value>, (i64, String)> {
    params
        .as_object()
        .ok_or_else(|| invalid("params must be an object"))
}

pub(crate) fn bounded_string<'a>(
    params: &'a Map<String, Value>,
    key: &str,
    maximum: usize,
) -> Result<Option<&'a str>, (i64, String)> {
    let Some(value) = params.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(raw) = value.as_str() else {
        return Err(invalid(format!("{key} must be a string")));
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || raw.len() > maximum || raw.chars().any(char::is_control) {
        return Err(invalid(format!(
            "{key} must be non-empty, at most {maximum} bytes, and contain no control characters"
        )));
    }
    Ok(Some(trimmed))
}

fn bounded_limit(
    params: &Map<String, Value>,
    default: usize,
    maximum: usize,
) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("limit") else {
        return Ok(default);
    };
    let Some(limit) = raw.as_u64() else {
        return Err(invalid("limit must be a positive integer"));
    };
    if limit == 0 {
        return Err(invalid("limit must be a positive integer"));
    }
    Ok(usize::try_from(limit).unwrap_or(maximum).min(maximum))
}

fn bounded_offset(params: &Map<String, Value>) -> Result<usize, (i64, String)> {
    let Some(raw) = params.get("offset") else {
        return Ok(0);
    };
    if raw.is_null() {
        return Ok(0);
    }
    let Some(offset) = raw.as_u64() else {
        return Err(invalid("offset must be a non-negative integer"));
    };
    if offset > 100_000 {
        return Err(invalid("offset must be at most 100000"));
    }
    usize::try_from(offset).map_err(|_| invalid("offset is too large"))
}

fn requested_session(
    params: &Map<String, Value>,
    required: bool,
) -> Result<Option<SessionId>, (i64, String)> {
    let snake = params.get("session_id");
    let camel = params.get("sessionId");
    if snake.is_some() && camel.is_some() && snake != camel {
        return Err(invalid("session_id and sessionId must match"));
    }
    let raw = snake.or(camel);
    let Some(raw) = raw else {
        return if required {
            Err(invalid("session_id is required"))
        } else {
            Ok(None)
        };
    };
    let Some(id) = raw.as_str() else {
        return Err(invalid("session_id must be a string"));
    };
    if !crate::server::valid_session_id(id) {
        return Err(invalid("session_id is invalid"));
    }
    Ok(Some(SessionId(id.to_owned())))
}

pub(crate) fn required_session(params: &Map<String, Value>) -> Result<SessionId, (i64, String)> {
    requested_session(params, true)?.ok_or_else(|| invalid("session_id is required"))
}

fn visible_session(state: &RuntimeState, conn_id: u64, session_id: &str) -> bool {
    crate::server::ensure_ws_session_access(state, conn_id, session_id).is_ok()
}

pub(crate) fn stored_session(
    state: &RuntimeState,
    session_id: &SessionId,
) -> Result<SessionMetadata, (i64, String)> {
    state
        .store
        .get_session(session_id)
        .map_err(|error| internal_error(&error))?
        .ok_or_else(|| (NOT_FOUND, "Session not found".to_owned()))
}

fn active_profile(state: &RuntimeState) -> String {
    state.agent.hermes_home().map_or_else(
        || DEFAULT_PROFILE.to_owned(),
        |home| home.profile().to_owned(),
    )
}

fn profile_home(state: &RuntimeState) -> Option<(PathBuf, String)> {
    if let Some(home) = state.agent.hermes_home() {
        let profile = home.profile().to_owned();
        if profile == DEFAULT_PROFILE {
            return Some((home.root().to_path_buf(), profile));
        }
        let profiles = home.root().parent()?;
        if profiles.file_name().and_then(|name| name.to_str()) == Some("profiles") {
            return Some((profiles.parent()?.to_path_buf(), profile));
        }
    }
    state
        .hermes_home
        .clone()
        .map(|root| (root, DEFAULT_PROFILE.to_owned()))
}

fn runtime_config_summary(state: &RuntimeState) -> Value {
    let active_model = state.agent.current_model();
    let config = state.agent.hermes_config();
    let default_model = config.map_or_else(|| active_model.clone(), |cfg| cfg.model.clone());
    let provider = config.map_or("unknown", |cfg| cfg.provider.as_str());
    let language = config.map_or("en", |cfg| cfg.display.language.as_str());
    let mcp_server_count = config.map_or(0, |cfg| cfg.mcp_servers.len());
    let fallbacks = config.map_or_else(Vec::new, |cfg| {
        cfg.fallbacks
            .iter()
            .filter_map(|fallback| {
                fallback.model.as_ref().map(|model| {
                    json!({
                        "provider": fallback.provider,
                        "model": model,
                    })
                })
            })
            .collect::<Vec<_>>()
    });
    let mut available = BTreeSet::new();
    available.insert(active_model.clone());
    available.insert(default_model.clone());
    for fallback in &fallbacks {
        if let Some(model) = fallback.get("model").and_then(Value::as_str) {
            available.insert(model.to_owned());
        }
    }
    let profile_configured = profile_home(state).is_some();
    let active = active_profile(state);
    json!({
        "model": active_model,
        "default_model": default_model,
        "provider": provider,
        "active_profile": active,
        "profile_configured": profile_configured,
        "language": language,
        "available_models": available.into_iter().collect::<Vec<_>>(),
        "fallbacks": fallbacks,
        "mcp_server_count": mcp_server_count,
        "gateway": {
            "bind": state.config.bind,
            "port": state.config.port,
            "enable_openai_api": state.config.enable_openai_api,
            "allow_from_count": state.config.allow_from.len(),
            "allow_admin_from_count": state.config.allow_admin_from.len(),
            "whatsapp_configured": state.config.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": state.config.msgraph_tenant_id.is_some(),
            "strict_session_create": state.strict_session_create,
        },
        "runtime": {
            "memory_enabled": state.store.memory_enabled(),
            "memory_max_entries": state.store.memory_max_entries(),
            "cron_max_concurrency": state.cron.max_concurrency(),
            "cron_job_timeout_secs": state.cron.job_timeout().as_secs(),
        },
        "profile_root_configured": profile_configured,
        "zero_telemetry": true,
    })
}

fn config_summary(config: &HermesConfig) -> Value {
    let fallbacks: Vec<Value> = config
        .fallbacks
        .iter()
        .filter_map(|fallback| {
            fallback.model.as_ref().map(|model| {
                json!({
                    "provider": fallback.provider,
                    "model": model,
                })
            })
        })
        .collect();
    json!({
        "provider": config.provider,
        "model": config.model,
        "api_mode": config.api_mode,
        "personality": config.personality,
        "language": config.display.language,
        "fallbacks": fallbacks,
        "toolsets": {
            "enabled": config.toolsets.enabled,
            "disabled": config.toolsets.disabled,
        },
        "mcp_server_count": config.mcp_servers.len(),
        "mcp_servers": mcp_server_values(config, None, false),
        "gateway": {
            "bind": config.gateway.bind,
            "port": config.gateway.port,
            "enable_openai_api": config.gateway.enable_openai_api,
            "allow_from_count": config.gateway.allow_from.len(),
            "allow_admin_from_count": config.gateway.allow_admin_from.len(),
            "whatsapp_configured": config.gateway.whatsapp_phone_number_id.is_some(),
            "msgraph_configured": config.gateway.msgraph_tenant_id.is_some(),
        },
    })
}

fn mcp_server_values(config: &HermesConfig, only: Option<&str>, status: bool) -> Vec<Value> {
    config
        .mcp_servers
        .iter()
        .filter(|(name, _)| only.is_none_or(|only| name.as_str() == only))
        .take(MAX_MCP_ENTRIES)
        .map(|(name, server)| {
            let mut value = json!({
                "name": name,
                "transport": server.transport,
                "enabled": server.enabled,
                "configured": true,
                "status": if server.enabled { "enabled" } else { "disabled" },
                "has_command": server.command.is_some(),
                "argument_count": server.args.len(),
                "has_endpoint": server.url.is_some(),
                "has_credential": server.bearer_token_env.is_some(),
                "pinned_tool_count": server.pinned_tool_hashes.len(),
                "require_pinned_tools": server.require_pinned_tools,
                "allow_private": server.allow_private,
                "allowed_tool_count": server.allowed_tools.len(),
            });
            if status {
                value["health"] = Value::String("not_probed".to_owned());
            }
            value
        })
        .collect()
}

fn runtime_status(state: &RuntimeState) -> (bool, Result<usize, HermesError>, String) {
    let store_ready = state.store.check_ready().is_ok();
    let cron_jobs = state.cron.list_jobs().map(|jobs| jobs.len());
    let model = state.agent.current_model();
    (store_ready, cron_jobs, model)
}

fn readiness_result(state: &RuntimeState, kind: &str) -> Value {
    let (store_ready, cron_jobs, model) = runtime_status(state);
    let model_ready = !model.trim().is_empty();
    let cron_ready = cron_jobs.is_ok();
    let ready = store_ready && cron_ready && model_ready;
    let cron_value = cron_jobs.map_or(Value::Null, |count| json!(count));
    let common = json!({
        "ready": ready,
        "store_ready": store_ready,
        "cron_ready": cron_ready,
        "cron_jobs": cron_value,
        "model": model,
        "strict_session_create": state.strict_session_create,
        "zero_telemetry": true,
    });
    match kind {
        "setup.status" => json!({
            "ready": ready,
            "reason": if ready { "ready" } else { "runtime_not_ready" },
            "provider_configured": model_ready,
            "store_ready": store_ready,
            "cron_ready": cron_ready,
            "cron_jobs": cron_value,
            "model": model,
            "strict_session_create": state.strict_session_create,
            "zero_telemetry": true,
        }),
        "setup.runtime_check" => json!({
            "status": if ready { "ready" } else { "not_ready" },
            "checks": {
                "store": store_ready,
                "cron": cron_ready,
                "model": model_ready,
            },
            "details": common,
        }),
        _ => json!({
            "verified": ready,
            "status": if ready { "verified" } else { "not_ready" },
            "runtime": common,
            "zero_telemetry": true,
        }),
    }
}

fn client_capabilities(params: &Map<String, Value>) -> RpcResult {
    let Some(raw) = params.get("capabilities") else {
        return Ok(json!({
            "acknowledged": [],
            "requested": [],
            "supported": SUPPORTED_CLIENT_CAPABILITIES,
        }));
    };
    if raw.is_null() {
        return Ok(json!({
            "acknowledged": [],
            "requested": [],
            "supported": SUPPORTED_CLIENT_CAPABILITIES,
        }));
    }
    let Some(items) = raw.as_array() else {
        return Err(invalid("capabilities must be an array"));
    };
    if items.len() > MAX_CLIENT_CAPABILITIES {
        return Err(invalid("too many client capabilities"));
    }
    let mut requested = BTreeSet::new();
    for item in items {
        let Some(capability) = item.as_str() else {
            return Err(invalid("capabilities entries must be strings"));
        };
        let capability = capability.trim();
        if capability.is_empty()
            || capability.len() > MAX_CLIENT_CAPABILITY_BYTES
            || capability.chars().any(char::is_control)
        {
            return Err(invalid("invalid client capability"));
        }
        requested.insert(capability.to_owned());
    }
    let acknowledged: Vec<&str> = requested
        .iter()
        .map(String::as_str)
        .filter(|capability| SUPPORTED_CLIENT_CAPABILITIES.contains(capability))
        .collect();
    Ok(json!({
        "acknowledged": acknowledged,
        "requested": requested,
        "supported": SUPPORTED_CLIENT_CAPABILITIES,
    }))
}

fn capabilities(state: &RuntimeState) -> Value {
    json!({
        "methods": supported_methods(),
        "read_methods": LEGACY_READ_METHODS.iter().chain(READ_METHODS).copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
        "write_methods": LEGACY_WRITE_METHODS.iter().chain(WRITE_METHODS).copied().collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>(),
        "strict_session_create": state.strict_session_create,
        "version": crate::CRATE_VERSION,
        "protocol": crate::PROTOCOL_VERSION,
        "zero_telemetry": true,
        "excluded_surfaces": EXCLUDED_SURFACES,
        "exclusions": [
            {"surface": "shared_metrics.*", "reason": "zero telemetry"},
            {"surface": "billing.*", "reason": "hosted billing is not exposed"},
            {"surface": "free_tier.*", "reason": "hosted free-tier portal is not exposed"},
            {"surface": "diagnostics.share_nous", "reason": "diagnostic sharing is disabled"},
            {"surface": "subscription.*", "reason": "hosted subscriptions are not exposed"},
            {"surface": "shell.exec", "reason": "raw shell execution is not exposed over WS RPC"},
            {"surface": "cli.exec", "reason": "raw CLI execution is not exposed over WS RPC"},
            {"surface": "mcp.servers.oauth.*", "reason": "interactive browser OAuth loopback flow is not exposed over headless WS RPC"},
        ],
    })
}

pub(crate) fn toolset_values(state: &RuntimeState) -> Vec<Value> {
    state
        .agent
        .toolset_catalog()
        .into_iter()
        .take(MAX_CATALOG_ENTRIES)
        .map(|(toolset, tools)| {
            let tools = tools
                .into_iter()
                .take(MAX_CATALOG_ENTRIES)
                .collect::<Vec<_>>();
            json!({
                "name": toolset,
                "tool_count": tools.len(),
                "tools": tools,
            })
        })
        .collect()
}

type SkillEntry = (String, String, Option<String>);

fn skill_values(state: &RuntimeState) -> Result<Vec<SkillEntry>, (i64, String)> {
    let values = state
        .agent
        .skills_catalog()
        .map_err(|error| internal_error(&error))?;
    Ok(values.into_iter().take(MAX_CATALOG_ENTRIES).collect())
}

fn command_values(state: &RuntimeState) -> Result<Vec<Value>, (i64, String)> {
    let builtins = [
        ("/stop", "Stop the active turn"),
        ("/cancel", "Cancel the active turn"),
        ("/approve", "Answer a pending tool approval"),
        ("/deny", "Deny a pending tool approval"),
        ("/reject", "Reject a pending tool approval"),
        ("/approvals", "Inspect or configure approval behavior"),
        ("/pair", "Pair a messaging-platform sender"),
    ];
    let mut commands: Vec<Value> = builtins
        .into_iter()
        .map(|(name, description)| {
            json!({
                "name": name,
                "usage": name,
                "description": description,
                "kind": "gateway",
                "subcommands": if name == "/approve" || name == "/deny" || name == "/reject" {
                    json!(["once", "session", "always"])
                } else {
                    json!([])
                },
            })
        })
        .collect();
    for (name, description, _) in skill_values(state)? {
        if name.is_empty()
            || name.len() > 128
            || name
                .chars()
                .any(|character| character.is_control() || character.is_whitespace())
        {
            continue;
        }
        let command = format!("/{}", name.replace('_', "-"));
        commands.push(json!({
            "name": command,
            "usage": format!("/{} [prompt]", name.replace('_', "-")),
            "description": description.chars().take(200).collect::<String>(),
            "kind": "skill",
            "subcommands": [],
        }));
    }
    commands.sort_by(|left, right| {
        left.get("name")
            .and_then(Value::as_str)
            .cmp(&right.get("name").and_then(Value::as_str))
    });
    commands.dedup_by(|left, right| left.get("name") == right.get("name"));
    commands.truncate(MAX_CATALOG_ENTRIES);
    Ok(commands)
}

fn commands_catalog(state: &RuntimeState) -> RpcResult {
    let commands = command_values(state)?;
    let pairs: Vec<Value> = commands
        .iter()
        .filter_map(|command| Some(json!([command.get("usage")?, command.get("description")?])))
        .collect();
    let canon: Map<String, Value> = commands
        .iter()
        .filter_map(|command| {
            let name = command.get("name")?.as_str()?;
            Some((name.to_owned(), Value::String(name.to_owned())))
        })
        .collect();
    let skill_count = commands
        .iter()
        .filter(|command| command.get("kind").and_then(Value::as_str) == Some("skill"))
        .count();
    let count = commands.len();
    Ok(json!({
        "commands": commands,
        "count": count,
        "pairs": pairs,
        "categories": [{"name": "Gateway and skills", "pairs": pairs}],
        "canon": canon,
        "skill_count": skill_count,
    }))
}

fn complete_slash(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let text = bounded_string(params, "text", MAX_PREFIX_BYTES)?
        .ok_or_else(|| invalid("text is required"))?;
    if text.contains(['\n', '\r']) {
        return Err(invalid("text must be one line"));
    }
    let Some(line) = text.strip_prefix('/') else {
        return Ok(json!({"items": [], "replace_from": 0}));
    };
    let (word, argument) = line
        .split_once(char::is_whitespace)
        .map_or((line, None), |(word, rest)| (word, Some(rest.trim_start())));
    let needle = argument.unwrap_or(word).to_ascii_lowercase();
    let commands = command_values(state)?;
    let mut items = Vec::new();
    for command in commands {
        let Some(name) = command.get("name").and_then(Value::as_str) else {
            continue;
        };
        if argument.is_none() {
            if name[1..].to_ascii_lowercase().starts_with(&needle) {
                items.push(json!({
                    "text": name,
                    "display": name,
                    "meta": command.get("description"),
                }));
            }
        } else if name.trim_start_matches('/').eq_ignore_ascii_case(word) {
            for subcommand in command
                .get("subcommands")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .filter(|subcommand| subcommand.starts_with(&needle))
            {
                items.push(json!({"text": subcommand, "display": subcommand, "meta": ""}));
            }
        }
    }
    items.sort_by(|left, right| {
        left.get("text")
            .and_then(Value::as_str)
            .cmp(&right.get("text").and_then(Value::as_str))
    });
    items.dedup_by(|left, right| left.get("text") == right.get("text"));
    items.truncate(64);
    let replace_from = argument.map_or(1, |argument| {
        text.encode_utf16().count() - argument.encode_utf16().count()
    });
    Ok(json!({"items": items, "replace_from": replace_from}))
}

fn normalized_locale(requested: &str) -> Result<String, (i64, String)> {
    if !requested
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(invalid("locale contains invalid characters"));
    }
    let primary = requested.split(['-', '_']).next().unwrap_or(requested);
    let normalized = normalize_language(requested);
    if !(2..=8).contains(&primary.len())
        || !primary.bytes().all(|byte| byte.is_ascii_alphabetic())
        || !SUPPORTED_LOCALES.contains(&normalized.as_str())
    {
        return Err(invalid("locale is not supported"));
    }
    Ok(normalized)
}

fn i18n_catalog(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let requested = bounded_string(params, "locale", 32)?.unwrap_or("en");
    let normalized = normalized_locale(requested)?;
    let namespace = bounded_string(params, "namespace", 64)?;
    let limit = bounded_limit(params, 100, MAX_I18N_ENTRIES)?;
    let Some((base, active)) = profile_home(state) else {
        return Err((NOT_FOUND, "No profile home is configured".to_owned()));
    };
    let home = HermesHome::new(base, active).map_err(|error| internal_error(&error))?;
    let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../locales");
    let catalog = I18nCatalog::load(&home, Some(&bundled), &normalized)
        .map_err(|error| internal_error(&error))?;
    let language = catalog.language().to_owned();
    let prefix = namespace.map(|namespace| format!("{namespace}."));
    let matched = catalog
        .entries()
        .iter()
        .filter(|(key, _)| {
            prefix
                .as_deref()
                .is_none_or(|prefix| key.starts_with(prefix))
        })
        .take(limit.saturating_add(1))
        .collect::<Vec<_>>();
    let truncated = matched.len() > limit;
    let strings: Map<String, Value> = matched
        .into_iter()
        .take(limit)
        .map(|(key, value)| (key.clone(), Value::String(value.clone())))
        .collect();
    let count = strings.len();
    Ok(json!({
        "locale": language,
        "requested_locale": requested,
        "fallback": language != normalized,
        "available_locales": SUPPORTED_LOCALES,
        "namespace": namespace,
        "strings": strings,
        "count": count,
        "truncated": truncated,
    }))
}

fn profiles_list(state: &RuntimeState) -> RpcResult {
    let Some((base, active)) = profile_home(state) else {
        return Ok(json!({
            "profiles": [],
            "active": null,
            "count": 0,
            "truncated": false,
        }));
    };
    let mut names = BTreeSet::new();
    names.insert(DEFAULT_PROFILE.to_owned());
    names.insert(active.clone());
    let profiles_dir = base.join("profiles");
    match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => {
            for entry in entries.take(MAX_PROFILE_ENTRIES) {
                let Ok(entry) = entry else {
                    continue;
                };
                let Ok(metadata) = std::fs::symlink_metadata(entry.path()) else {
                    continue;
                };
                if !metadata.is_dir() || metadata.file_type().is_symlink() {
                    continue;
                }
                let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if validate_profile_name(&name).is_ok() {
                    names.insert(name);
                }
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(internal_error(&HermesError::Io(error))),
    }
    let truncated = names.len() > MAX_PROFILE_ENTRIES;
    let profiles: Vec<Value> = names
        .into_iter()
        .take(MAX_PROFILE_ENTRIES)
        .map(|name| {
            json!({
                "name": name,
                "active": name == active,
            })
        })
        .collect();
    let count = profiles.len();
    Ok(json!({
        "profiles": profiles,
        "count": count,
        "active": active,
        "truncated": truncated,
    }))
}

fn profile_describe(state: &RuntimeState, params: &Map<String, Value>) -> RpcResult {
    let name = bounded_string(params, "profile", 64)?
        .or(bounded_string(params, "name", 64)?)
        .map_or_else(|| active_profile(state), str::to_owned);
    validate_profile_name(&name).map_err(|_| invalid("profile name is invalid"))?;
    let Some((base, active)) = profile_home(state) else {
        return Err((NOT_FOUND, "Profile not found".to_owned()));
    };
    let available: BTreeSet<String> = profiles_list(state)?
        .get("profiles")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|profile| profile.get("name")?.as_str().map(str::to_owned))
        .collect();
    if !available.contains(&name) {
        return Err((NOT_FOUND, "Profile not found".to_owned()));
    }
    let config = if name == active {
        state.agent.hermes_config().cloned().unwrap_or_default()
    } else {
        let root = if name == DEFAULT_PROFILE {
            base.clone()
        } else {
            base.join("profiles").join(&name)
        };
        match std::fs::symlink_metadata(&root) {
            Ok(metadata) if metadata.is_dir() && !metadata.file_type().is_symlink() => {}
            Ok(_) => return Err(invalid("profile home must be a real directory")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(internal_error(&HermesError::Io(error))),
        }
        let config_path = root.join("config.yaml");
        match std::fs::symlink_metadata(&config_path) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
                return Err(invalid("profile config is not a regular file"));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(internal_error(&HermesError::Io(error))),
        }
        HermesConfig::load(&config_path).map_err(|error| internal_error(&error))?
    };
    Ok(json!({
        "name": name,
        "active": name == active,
        "config": config_summary(&config),
        "redacted": true,
    }))
}

fn tools_list(state: &RuntimeState) -> Vec<Value> {
    let toolsets: BTreeMap<String, String> = state
        .agent
        .toolset_catalog()
        .into_iter()
        .flat_map(|(toolset, tools)| {
            tools
                .into_iter()
                .map(move |tool| (tool, toolset.clone()))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut definitions = state.agent.tool_definitions();
    definitions.sort_by(|left, right| left.0.cmp(&right.0));
    definitions
        .into_iter()
        .take(MAX_CATALOG_ENTRIES)
        .map(|(name, description, _)| {
            json!({
                "name": name,
                "description": description.chars().take(512).collect::<String>(),
                "toolset": toolsets.get(&name),
            })
        })
        .collect()
}

fn delegation_values(
    state: &RuntimeState,
    conn_id: u64,
    requested: Option<&SessionId>,
) -> Vec<Value> {
    let Some(snapshot) = state.agent.delegation_status_snapshot() else {
        return Vec::new();
    };
    snapshot
        .get("delegations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|delegation| {
            let parent = delegation
                .get("parent_session_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let child = delegation
                .get("child_session_id")
                .and_then(Value::as_str)
                .unwrap_or_default();
            requested
                .is_none_or(|requested| parent == requested.as_str() || child == requested.as_str())
                && visible_session(state, conn_id, parent)
                && visible_session(state, conn_id, child)
        })
        .take(MAX_CATALOG_ENTRIES)
        .cloned()
        .collect()
}

fn durable_subagents(state: &RuntimeState, conn_id: u64, parent: &SessionId) -> RpcResult {
    let children = state
        .store
        .list_child_sessions(parent)
        .map_err(|error| internal_error(&error))?;
    let roster: Vec<Value> = children
        .into_iter()
        .filter(|child| visible_session(state, conn_id, child.id.as_str()))
        .take(MAX_CATALOG_ENTRIES)
        .map(|child| {
            json!({
                "generation": null,
                "parent_session_id": parent,
                "child_session_id": child.id,
                "cancelled": null,
                "live": false,
                "metadata": {
                    "title": child.title,
                    "platform": child.platform,
                    "provider": child.provider,
                    "model": child.model,
                    "usage": child.usage,
                    "message_count": child.message_count,
                    "created_at": child.created_at,
                    "updated_at": child.updated_at,
                },
            })
        })
        .collect();
    Ok(json!(roster))
}

fn subagent_roster(state: &RuntimeState, conn_id: u64, requested: Option<&SessionId>) -> RpcResult {
    let mut roster = delegation_values(state, conn_id, requested);
    for delegation in &mut roster {
        delegation["live"] = Value::Bool(true);
    }
    if let Some(parent) = requested {
        let durable = durable_subagents(state, conn_id, parent)?;
        for child in durable.as_array().into_iter().flatten() {
            let duplicate = roster
                .iter()
                .any(|live| live.get("child_session_id") == child.get("child_session_id"));
            if !duplicate {
                roster.push(child.clone());
            }
        }
    }
    roster.sort_by(|left, right| {
        left.get("child_session_id")
            .and_then(Value::as_str)
            .cmp(&right.get("child_session_id").and_then(Value::as_str))
    });
    roster.truncate(MAX_CATALOG_ENTRIES);
    let count = roster.len();
    Ok(json!({
        "supported": state.agent.delegation_status_snapshot().is_some(),
        "count": count,
        "subagents": roster,
    }))
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn message_page(
    state: &RuntimeState,
    session_id: &SessionId,
    after_seq: Option<i64>,
    offset: usize,
    limit: usize,
    maximum_bytes: usize,
) -> Result<hermes_storage::MessagePage, (i64, String)> {
    state
        .store
        .load_messages_page_bounded(session_id, after_seq, offset, limit, maximum_bytes)
        .map_err(|error| internal_error(&error))
}

fn session_usage(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session(state, session_id)?;
    let total = metadata.usage.total();
    Ok(json!({
        "session_id": session_id,
        "model": metadata.model,
        "message_count": metadata.message_count,
        "usage": metadata.usage,
        "input_tokens": metadata.usage.input_tokens,
        "output_tokens": metadata.usage.output_tokens,
        "cache_read_tokens": metadata.usage.cache_read_tokens,
        "cache_write_tokens": metadata.usage.cache_write_tokens,
        "reasoning_tokens": metadata.usage.reasoning_tokens,
        "total_tokens": total,
        "created_at": metadata.created_at,
        "updated_at": metadata.updated_at,
    }))
}

fn session_context_breakdown(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session(state, session_id)?;
    let page = message_page(
        state,
        session_id,
        None,
        0,
        MAX_STATS_MESSAGES,
        SESSION_HISTORY_MAX_BYTES,
    )?;
    let mut categories: BTreeMap<&str, (usize, usize, usize, usize)> = BTreeMap::new();
    let mut tool_calls = 0_usize;
    let mut images = 0_usize;
    for message in &page.messages {
        let entry = categories.entry(role_name(message.role)).or_default();
        entry.0 = entry.0.saturating_add(1);
        entry.1 = entry.1.saturating_add(message.content.len());
        entry.2 = entry
            .2
            .saturating_add(message.reasoning.as_ref().map_or(0, String::len));
        entry.3 = entry.3.saturating_add(message.tool_calls.len());
        tool_calls = tool_calls.saturating_add(message.tool_calls.len());
        images = images.saturating_add(message.images.len());
    }
    let categories: Vec<Value> = categories
        .into_iter()
        .map(|(role, (messages, content_bytes, reasoning_bytes, calls))| {
            json!({
                "role": role,
                "messages": messages,
                "content_bytes": content_bytes,
                "reasoning_bytes": reasoning_bytes,
                "tool_calls": calls,
                "estimated_tokens": content_bytes.saturating_add(reasoning_bytes).saturating_add(3) / 4,
            })
        })
        .collect();
    let content_bytes: usize = page
        .messages
        .iter()
        .fold(0_usize, |acc, m| acc.saturating_add(m.content.len()));
    Ok(json!({
        "session_id": session_id,
        "stored_message_count": metadata.message_count,
        "scanned_message_count": page.messages.len(),
        "truncated": page.has_more || metadata.message_count > page.messages.len(),
        "scope": "oldest bounded transcript page",
        "content_bytes": content_bytes,
        "estimated_tokens": content_bytes.saturating_add(3) / 4,
        "tool_calls": tool_calls,
        "images": images,
        "categories": categories,
        "next_after_seq": page.next_after_seq,
    }))
}

fn session_events_since(
    state: &RuntimeState,
    session_id: &SessionId,
    params: &Map<String, Value>,
) -> RpcResult {
    stored_session(state, session_id)?;
    let after_seq = match params.get("after_seq").or_else(|| params.get("since")) {
        None | Some(Value::Null) => None,
        Some(value) => {
            let after = value
                .as_i64()
                .filter(|after| *after >= 0)
                .ok_or_else(|| invalid("after_seq must be a non-negative integer"))?;
            Some(after)
        }
    };
    let offset = bounded_offset(params)?;
    let limit = bounded_limit(params, 100, MAX_EVENT_LIMIT)?;
    let page = message_page(state, session_id, after_seq, offset, limit, MAX_EVENT_BYTES)?;
    let count = page.messages.len();
    Ok(json!({
        "session_id": session_id,
        "events": page.messages,
        "count": count,
        "has_more": page.has_more,
        "next_after_seq": page.next_after_seq,
        "after_seq": after_seq,
        "offset": offset,
        "limit": limit,
        "max_bytes": MAX_EVENT_BYTES,
    }))
}

fn session_events_stats(state: &RuntimeState, session_id: &SessionId) -> RpcResult {
    let metadata = stored_session(state, session_id)?;
    let page = message_page(
        state,
        session_id,
        None,
        0,
        MAX_STATS_MESSAGES,
        SESSION_HISTORY_MAX_BYTES,
    )?;
    let mut roles = BTreeMap::new();
    let mut content_bytes = 0_usize;
    let mut tool_calls = 0_usize;
    let mut first_created_at = None;
    let mut last_created_at = None;
    for message in &page.messages {
        *roles.entry(role_name(message.role)).or_insert(0_usize) += 1;
        content_bytes = content_bytes.saturating_add(message.content.len());
        tool_calls = tool_calls.saturating_add(message.tool_calls.len());
        if first_created_at.is_none() {
            first_created_at = Some(message.created_at);
        }
        last_created_at = Some(message.created_at);
    }
    Ok(json!({
        "session_id": session_id,
        "stored_events": metadata.message_count,
        "scanned_events": page.messages.len(),
        "truncated": page.has_more || metadata.message_count > page.messages.len(),
        "scope": "oldest bounded transcript page",
        "roles": roles,
        "content_bytes": content_bytes,
        "estimated_tokens": content_bytes.saturating_add(3) / 4,
        "tool_calls": tool_calls,
        "first_created_at": first_created_at,
        "last_created_at": last_created_at,
        "next_after_seq": page.next_after_seq,
    }))
}

#[derive(Default)]
struct UsageTotals {
    sessions: usize,
    messages: usize,
    usage: TokenUsage,
}

impl UsageTotals {
    fn add(&mut self, session: &SessionMetadata) {
        self.sessions = self.sessions.saturating_add(1);
        self.messages = self.messages.saturating_add(session.message_count);
        self.usage.add_assign(session.usage);
    }

    fn to_json(&self) -> Value {
        json!({
            "sessions": self.sessions,
            "messages": self.messages,
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_tokens": self.usage.cache_read_tokens,
            "cache_write_tokens": self.usage.cache_write_tokens,
            "reasoning_tokens": self.usage.reasoning_tokens,
            "total_tokens": self.usage.total(),
        })
    }
}

fn collect_visible_sessions<T, E>(
    mut list_page: impl FnMut(usize, usize) -> Result<Vec<T>, E>,
    mut visible: impl FnMut(&T) -> bool,
) -> Result<(Vec<T>, bool), E> {
    let mut sessions = Vec::new();
    let mut offset = 0_usize;
    while offset < MAX_AGGREGATE_SCAN_ROWS {
        let limit = AGGREGATE_PAGE_SIZE.min(MAX_AGGREGATE_SCAN_ROWS - offset);
        let page = list_page(limit, offset)?;
        let page_len = page.len();
        for session in page {
            if !visible(&session) {
                continue;
            }
            if sessions.len() == MAX_AGGREGATE_SESSIONS {
                return Ok((sessions, true));
            }
            sessions.push(session);
        }
        offset = offset.saturating_add(page_len);
        if page_len < limit {
            return Ok((sessions, false));
        }
    }
    let truncated = !list_page(1, offset)?.is_empty();
    Ok((sessions, truncated))
}

fn aggregate_sessions(
    state: &RuntimeState,
    conn_id: u64,
) -> Result<(Vec<SessionMetadata>, bool), (i64, String)> {
    collect_visible_sessions(
        |limit, offset| {
            state
                .store
                .list_sessions(limit, offset)
                .map_err(|error| internal_error(&error))
        },
        |session| visible_session(state, conn_id, session.id.as_str()),
    )
}

fn usage_bars(state: &RuntimeState, conn_id: u64, params: &Map<String, Value>) -> RpcResult {
    let group = bounded_string(params, "group", 16)?.unwrap_or("platform");
    if !matches!(group, "platform" | "model") {
        return Err(invalid("group must be platform or model"));
    }
    let (sessions, truncated) = aggregate_sessions(state, conn_id)?;
    let scanned = sessions.len();
    let mut groups: BTreeMap<String, UsageTotals> = BTreeMap::new();
    for session in &sessions {
        let label = if group == "model" {
            &session.model
        } else {
            &session.platform
        };
        groups.entry(label.clone()).or_default().add(session);
    }
    let mut bars: Vec<(String, UsageTotals)> = groups.into_iter().collect();
    bars.sort_by(|left, right| {
        right
            .1
            .usage
            .total()
            .cmp(&left.1.usage.total())
            .then_with(|| left.0.cmp(&right.0))
    });
    let bars: Vec<Value> = bars
        .into_iter()
        .map(|(label, totals)| {
            let mut value = totals.to_json();
            value["label"] = Value::String(label);
            value
        })
        .collect();
    Ok(json!({
        "group": group,
        "bars": bars,
        "scanned_sessions": scanned,
        "truncated": truncated,
        "scope": "visible root sessions",
    }))
}

#[allow(clippy::cast_precision_loss)]
fn ratio(num: u64, denom: usize) -> f64 {
    if denom == 0 {
        0.0
    } else {
        num as f64 / denom as f64
    }
}

fn insights(state: &RuntimeState, conn_id: u64) -> RpcResult {
    let (sessions, truncated) = aggregate_sessions(state, conn_id)?;
    let scanned = sessions.len();
    let mut totals = UsageTotals::default();
    let mut platforms = BTreeSet::new();
    let mut models = BTreeSet::new();
    for session in &sessions {
        totals.add(session);
        platforms.insert(session.platform.clone());
        models.insert(session.model.clone());
    }
    let average_messages = ratio(totals.messages as u64, totals.sessions);
    let average_tokens = ratio(totals.usage.total(), totals.sessions);
    let active_delegations = delegation_values(state, conn_id, None).len();
    Ok(json!({
        "totals": totals.to_json(),
        "average_messages_per_session": average_messages,
        "average_tokens_per_session": average_tokens,
        "platforms": platforms,
        "models": models,
        "active_delegations": active_delegations,
        "most_recent_session": sessions.first(),
        "scanned_sessions": scanned,
        "truncated": truncated,
        "scope": "visible root sessions",
    }))
}

fn skill_json(values: &[(String, String, Option<String>)]) -> Vec<Value> {
    values
        .iter()
        .map(|(name, description, category)| {
            json!({
                "name": name,
                "description": description,
                "category": category,
            })
        })
        .collect()
}

async fn reload_skills(state: &Arc<RuntimeState>) -> RpcResult {
    let agent = Arc::clone(&state.agent);
    let count = run_blocking_storage(&state.storage_permits, move || agent.reload_skills())
        .await
        .map_err(|error| internal_error(&error))?;
    Ok(json!({"reloaded": true, "count": count}))
}

async fn skills_manage(
    state: &Arc<RuntimeState>,
    params: &Map<String, Value>,
    reload_only: bool,
) -> RpcResult {
    if reload_only {
        if params.contains_key("action") && bounded_string(params, "action", 16)? != Some("reload")
        {
            return Err(invalid("skills.reload only accepts action reload"));
        }
        return reload_skills(state).await;
    }
    let action = bounded_string(params, "action", 16)?.unwrap_or("list");
    match action {
        "list" => {
            let skills = skill_values(state)?;
            let count = skills.len();
            Ok(json!({"skills": skill_json(&skills), "count": count, "action": "list"}))
        }
        "view" => {
            let name = bounded_string(params, "name", 128)?
                .or(bounded_string(params, "skill", 128)?)
                .ok_or_else(|| invalid("skills.manage view requires name"))?;
            let skills = skill_values(state)?;
            let found = skills.iter().find(|(skill, _, _)| skill == name);
            Ok(json!({
                "action": "view",
                "name": name,
                "found": found.is_some(),
                "skill": found.map(|skill| skill_json(std::slice::from_ref(skill)).into_iter().next()),
            }))
        }
        "reload" => reload_skills(state).await,
        _ => Err(invalid("skills action must be list, view, or reload")),
    }
}

async fn resume_session(
    state: &Arc<RuntimeState>,
    connection: &mut WsConnectionState,
    session_id: SessionId,
) -> RpcResult {
    let store = Arc::clone(&state.store);
    let lookup = session_id.clone();
    let metadata = run_blocking_storage(&state.storage_permits, move || store.get_session(&lookup))
        .await
        .map_err(|error| internal_error(&error))?
        .ok_or_else(|| (NOT_FOUND, "Session not found".to_owned()))?;
    let newly_claimed = connection.claim(&session_id)?;
    Ok(json!({
        "session_id": session_id,
        "resumed": true,
        "claimed": newly_claimed,
        "owned_by_connection": true,
        "metadata": metadata,
    }))
}

fn catalog_page<T>(values: Vec<T>, offset: usize, limit: usize) -> (Vec<T>, usize, bool) {
    let total_count = values.len();
    let page: Vec<_> = values.into_iter().skip(offset).take(limit).collect();
    let truncated = offset.saturating_add(page.len()) < total_count;
    (page, total_count, truncated)
}

async fn cron_manage(state: &Arc<RuntimeState>, params: &Map<String, Value>) -> RpcResult {
    let action = bounded_string(params, "action", 16)?.unwrap_or("list");
    if !matches!(action, "list" | "pause" | "resume" | "delete") {
        return Err(invalid(
            "cron action must be list, pause, resume, or delete",
        ));
    }
    if action == "list" {
        let limit = bounded_limit(params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES)?;
        let offset = bounded_offset(params)?;
        let cron = Arc::clone(&state.cron);
        let jobs = run_blocking_storage(&state.storage_permits, move || cron.list_jobs())
            .await
            .map_err(|error| internal_error(&error))?;
        let (page, total_count, truncated) = catalog_page(jobs, offset, limit);
        let count = page.len();
        return Ok(json!({
            "action": "list",
            "jobs": page,
            "count": count,
            "total_count": total_count,
            "truncated": truncated,
        }));
    }
    let job_id = bounded_string(params, "job_id", MAX_JOB_ID_BYTES)?
        .or(bounded_string(params, "id", MAX_JOB_ID_BYTES)?)
        .ok_or_else(|| invalid("cron.manage requires job_id"))?
        .to_owned();
    let cron = Arc::clone(&state.cron);
    let operation = job_id.clone();
    if action == "delete" {
        let deleted =
            run_blocking_storage(&state.storage_permits, move || cron.delete_job(&operation))
                .await
                .map_err(|error| match error {
                    HermesError::NotFound(_) => (NOT_FOUND, "Cron job not found".to_owned()),
                    other => internal_error(&other),
                })?;
        return Ok(json!({
            "action": action,
            "job_id": job_id,
            "deleted": deleted,
        }));
    }
    let enabled = action == "resume";
    let updated = run_blocking_storage(&state.storage_permits, move || {
        cron.set_enabled(&operation, enabled)
    })
    .await
    .map_err(|error| match error {
        HermesError::NotFound(_) => (NOT_FOUND, "Cron job not found".to_owned()),
        other => internal_error(&other),
    })?;
    Ok(json!({
        "action": action,
        "job": updated,
        "enabled": enabled,
    }))
}

fn dispatch_ws_rpc_read_core(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> RpcResult {
    match method {
        "ping" => Ok(json!({"ok": true, "pong": true})),
        "gateway.capabilities" => Ok(capabilities(state)),
        "client.capabilities" => client_capabilities(object),
        "setup.status" | "setup.runtime_check" | "verification.status" => {
            Ok(readiness_result(state, method))
        }
        "config.show" => Ok(runtime_config_summary(state)),
        "config.get" => {
            let key =
                bounded_string(object, "key", 128)?.ok_or_else(|| invalid("key is required"))?;
            let lowered = key.to_ascii_lowercase();
            if [
                "key",
                "token",
                "secret",
                "password",
                "credential",
                "bearer",
                "cookie",
            ]
            .iter()
            .any(|needle| lowered.contains(needle))
            {
                return Err(invalid("secret-like config keys are not available"));
            }
            let summary = runtime_config_summary(state);
            let pointer = format!("/{}", key.split('.').collect::<Vec<_>>().join("/"));
            let value = summary
                .pointer(&pointer)
                .cloned()
                .ok_or_else(|| invalid("config key is not in the redacted allowlist"))?;
            Ok(json!({"key": key, "value": value, "redacted": true}))
        }
        "model.options" => {
            let summary = runtime_config_summary(state);
            Ok(json!({
                "current": summary.get("model"),
                "active": summary.get("model"),
                "available": summary.get("available_models"),
                "fallbacks": summary.get("fallbacks"),
            }))
        }
        "commands.catalog" => commands_catalog(state),
        "complete.slash" => complete_slash(state, object),
        "i18n.languages" => Ok(json!({
            "languages": SUPPORTED_LOCALES,
            "current": state.agent.hermes_config().map_or("en", |config| config.display.language.as_str()),
        })),
        "i18n.catalog" => i18n_catalog(state, object),
        "agents.list" => {
            let delegates = delegation_values(state, conn_id, None);
            let mut agents = vec![json!({
                "id": "hermes",
                "kind": "root",
                "active": true,
                "model": state.agent.current_model(),
            })];
            agents.extend(delegates.iter().map(|delegate| {
                json!({
                    "id": delegate.get("child_session_id"),
                    "kind": "subagent",
                    "active": !delegate.get("cancelled").and_then(Value::as_bool).unwrap_or(false),
                    "parent": delegate.get("parent_session_id"),
                })
            }));
            let count = agents.len();
            Ok(json!({"agents": agents, "count": count}))
        }
        "tools.list" => {
            let tools = tools_list(state);
            let count = tools.len();
            Ok(json!({"tools": tools, "count": count}))
        }
        "tools.show" => {
            let name = bounded_string(object, "name", 128)?
                .or(bounded_string(object, "tool", 128)?)
                .ok_or_else(|| invalid("tools.show requires name"))?;
            let tool = tools_list(state)
                .into_iter()
                .find(|tool| tool.get("name").and_then(Value::as_str) == Some(name));
            let definition = state
                .agent
                .tool_definitions()
                .into_iter()
                .find(|(tool, _, _)| tool == name);
            Ok(json!({
                "name": name,
                "found": tool.is_some(),
                "tool": tool,
                "parameters": definition.map(|(_, _, parameters)| parameters),
            }))
        }
        "toolsets.list" => {
            let toolsets = toolset_values(state);
            let count = toolsets.len();
            Ok(json!({"toolsets": toolsets, "count": count}))
        }
        _ => dispatch_ws_rpc_read_sessions(method, object, state, conn_id),
    }
}

fn dispatch_ws_rpc_read_sessions(
    method: &str,
    object: &Map<String, Value>,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> RpcResult {
    match method {
        "plugins.list" => Ok(json!({
            "supported": false,
            "configured": false,
            "plugins": [],
            "count": 0,
        })),
        "mcp.servers.list" | "mcp.servers.status" => {
            let only = bounded_string(object, "name", 128)?;
            let config = crate::ws_rpc_ops::config_for_read(state)?;
            if let Some(name) = only
                && !config.mcp_servers.contains_key(name)
            {
                return Err((NOT_FOUND, "MCP server not found".to_owned()));
            }
            let servers = mcp_server_values(&config, only, method == "mcp.servers.status");
            let count = servers.len();
            let total_count = only.map_or(config.mcp_servers.len(), |_| count);
            Ok(json!({
                "servers": servers,
                "count": count,
                "total_count": total_count,
                "truncated": total_count > count,
                "configured": state.agent.hermes_config().is_some(),
                "redacted": true,
            }))
        }
        "profiles.list" => profiles_list(state),
        "profiles.describe" => profile_describe(state, object),
        "process.list" => {
            let requested = requested_session(object, false)?;
            let mut processes: Vec<Value> = state
                .agent
                .process_status_snapshots()
                .into_iter()
                .filter(|process| {
                    let session = process
                        .get("session_id")
                        .and_then(Value::as_str)
                        .unwrap_or_default();
                    requested
                        .as_ref()
                        .is_none_or(|requested| session == requested.as_str())
                        && visible_session(state, conn_id, session)
                })
                .take(MAX_CATALOG_ENTRIES.saturating_add(1))
                .collect();
            let truncated = processes.len() > MAX_CATALOG_ENTRIES;
            processes.truncate(MAX_CATALOG_ENTRIES);
            let count = processes.len();
            Ok(json!({"processes": processes, "count": count, "truncated": truncated}))
        }
        "delegation.status" => {
            let requested = requested_session(object, false)?;
            let delegations = delegation_values(state, conn_id, requested.as_ref());
            let snapshot = state.agent.delegation_status_snapshot();
            Ok(json!({
                "supported": snapshot.is_some(),
                "active": delegations.len(),
                "max_concurrent_global": snapshot.as_ref().and_then(|value| value.get("max_concurrent_global")),
                "max_concurrent_per_parent": snapshot.as_ref().and_then(|value| value.get("max_concurrent_per_parent")),
                "delegations": delegations,
            }))
        }
        "subagent.list" | "subagent.roster" => {
            let requested = requested_session(object, false)?;
            let roster = subagent_roster(state, conn_id, requested.as_ref())?;
            if method == "subagent.list" {
                let ids: Vec<Value> = roster
                    .get("subagents")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(|entry| entry.get("child_session_id").cloned())
                    .collect();
                let count = ids.len();
                Ok(json!({"subagents": ids, "count": count}))
            } else {
                Ok(roster)
            }
        }
        "session.usage" => session_usage(state, &required_session(object)?),
        "session.context_breakdown" => session_context_breakdown(state, &required_session(object)?),
        "session.events.since" => session_events_since(state, &required_session(object)?, object),
        "session.events.stats" => session_events_stats(state, &required_session(object)?),
        "session.control.read" => {
            let session_id = required_session(object)?;
            stored_session(state, &session_id)?;
            let (active, cancellation_requested, shutting_down) =
                state.controls.ws_control_status(&session_id);
            Ok(json!({
                "session_id": session_id,
                "active_turn": active,
                "active": active,
                "cancellation_requested": cancellation_requested,
                "can_cancel": active && !cancellation_requested && !shutting_down,
                "shutting_down": shutting_down,
            }))
        }
        "usage.bars" => usage_bars(state, conn_id, object),
        "insights.get" => insights(state, conn_id),
        _ => crate::ws_rpc_ops::dispatch_read(method, object, state, conn_id)
            .unwrap_or(Ok(Value::Null)),
    }
}

pub(crate) fn handle_ws_rpc_read(
    value: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_ws_rpc_read_method(method) {
        return None;
    }
    let id = response_id(value);
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    let result = (|| {
        ensure_ws_request_ownership(method, params, state, conn_id)?;
        let object = params_object(params)?;
        dispatch_ws_rpc_read_core(method, object, state, conn_id)
    })();
    Some(finish_response(state, id, result))
}

pub(crate) async fn handle_ws_rpc_read_async(
    value: &Value,
    state: &Arc<RuntimeState>,
    conn_id: u64,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_async_ws_rpc_read_method(method) {
        return None;
    }
    let id = response_id(value);
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    let result = async {
        ensure_ws_request_ownership(method, params, state, conn_id)?;
        let object = params_object(params)?;
        crate::ws_rpc_ops::dispatch_async_read(method, object, state, conn_id)
            .await
            .unwrap_or_else(|| {
                Err((
                    INTERNAL_ERROR,
                    "asynchronous read method is unavailable".to_owned(),
                ))
            })
    }
    .await;
    Some(finish_response(state, id, result))
}

pub(crate) async fn handle_ws_rpc_write(
    value: &Value,
    state: &Arc<RuntimeState>,
    connection: &mut WsConnectionState,
) -> Option<Value> {
    let method = value.get("method")?.as_str()?;
    if !is_ws_rpc_write_method(method) {
        return None;
    }
    let id = response_id(value);
    let empty_params = json!({});
    let params = value.get("params").unwrap_or(&empty_params);
    let result = async {
        ensure_ws_request_ownership(method, params, state, connection.conn_id)?;
        let object = params_object(params)?;
        match method {
            "skills.manage" => skills_manage(state, object, false).await,
            "skills.reload" => skills_manage(state, object, true).await,
            "session.resume" => resume_session(state, connection, required_session(object)?).await,
            "cron.manage" => cron_manage(state, object).await,
            _ => crate::ws_rpc_ops::dispatch_write(method, object, state, connection.conn_id)
                .await
                .unwrap_or_else(|| Err((METHOD_NOT_FOUND, "Method not found".to_owned()))),
        }
    }
    .await;
    Some(finish_response(state, id, result))
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult<T> = Result<T, (i64, String)>;

    fn collect_test_sessions(
        rows: &[usize],
        visible: impl FnMut(&usize) -> bool,
    ) -> TestResult<(Vec<usize>, bool)> {
        collect_visible_sessions(
            |limit, offset| {
                Ok::<Vec<usize>, (i64, String)>(
                    rows.iter().skip(offset).take(limit).copied().collect(),
                )
            },
            visible,
        )
    }

    #[test]
    fn cron_catalog_pages_are_bounded_and_report_total_count() -> TestResult<()> {
        let jobs: Vec<usize> = (0..10).collect();
        let (page, total_count, truncated) = catalog_page(jobs.clone(), 3, 4);
        assert_eq!(page, vec![3, 4, 5, 6]);
        assert_eq!(page.len(), 4);
        assert_eq!(total_count, 10);
        assert!(truncated);

        let (last_page, _, truncated) = catalog_page(jobs.clone(), 8, MAX_CATALOG_ENTRIES);
        assert_eq!(last_page, vec![8, 9]);
        assert!(!truncated);

        let (empty_page, _, truncated) = catalog_page(jobs, 100_000, MAX_CATALOG_ENTRIES);
        assert_eq!(empty_page, Vec::<usize>::new());
        assert!(!truncated);

        let mut params = Map::new();
        params.insert("limit".to_owned(), json!(MAX_CATALOG_ENTRIES * 2));
        params.insert("offset".to_owned(), json!(7));
        assert_eq!(
            bounded_limit(&params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES)?,
            MAX_CATALOG_ENTRIES
        );
        assert_eq!(bounded_offset(&params)?, 7);
        params.insert("limit".to_owned(), json!(0));
        assert!(matches!(
            bounded_limit(&params, MAX_CATALOG_ENTRIES, MAX_CATALOG_ENTRIES),
            Err((INVALID_PARAMS, _))
        ));
        Ok(())
    }

    #[test]
    fn aggregate_scans_beyond_hidden_newer_rows() -> TestResult<()> {
        let rows: Vec<usize> = (0..MAX_AGGREGATE_SESSIONS + 2).collect();
        let (sessions, truncated) =
            collect_test_sessions(&rows, |row| *row == MAX_AGGREGATE_SESSIONS + 1)?;
        assert_eq!(sessions, vec![MAX_AGGREGATE_SESSIONS + 1]);
        assert!(!truncated);
        Ok(())
    }

    #[test]
    fn aggregate_distinguishes_exact_visible_limit_from_overflow() -> TestResult<()> {
        let rows: Vec<usize> = (0..MAX_AGGREGATE_SESSIONS).collect();
        let (sessions, truncated) = collect_test_sessions(&rows, |_| true)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(!truncated);

        let rows: Vec<usize> = (0..=MAX_AGGREGATE_SESSIONS).collect();
        let (sessions, truncated) =
            collect_test_sessions(&rows, |row| *row < MAX_AGGREGATE_SESSIONS)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(!truncated);

        let (sessions, truncated) = collect_test_sessions(&rows, |_| true)?;
        assert_eq!(sessions.len(), MAX_AGGREGATE_SESSIONS);
        assert!(truncated);
        Ok(())
    }

    #[test]
    fn aggregate_reports_only_unscanned_rows_at_the_scan_ceiling() -> TestResult<()> {
        let rows = vec![0; MAX_AGGREGATE_SCAN_ROWS];
        let (sessions, truncated) = collect_test_sessions(&rows, |_| false)?;
        assert_eq!(sessions, Vec::<usize>::new());
        assert!(!truncated);

        let rows = vec![0; MAX_AGGREGATE_SCAN_ROWS + 1];
        let (sessions, truncated) = collect_test_sessions(&rows, |_| false)?;
        assert_eq!(sessions, Vec::<usize>::new());
        assert!(truncated);
        Ok(())
    }

    #[test]
    fn locale_validation_preserves_regional_forms_and_rejects_unsafe_or_unknown_values() {
        for (requested, normalized) in [
            ("en", "en"),
            ("en-US", "en"),
            ("fr", "fr"),
            ("fr_FR", "fr"),
            ("zh-Hans", "zh"),
            ("zh-Hant-TW", "zh-hant"),
        ] {
            assert_eq!(
                normalized_locale(requested).as_deref(),
                Ok(normalized),
                "locale {requested}"
            );
        }
        for requested in [
            "../../etc/passwd",
            "en.yaml",
            "en/US",
            "日本語",
            "unknown",
            "123",
            "-",
            "_",
        ] {
            assert!(
                matches!(normalized_locale(requested), Err((INVALID_PARAMS, _))),
                "locale {requested}"
            );
        }
    }
}
