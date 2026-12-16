//! Planning, persistent state, skills, clarification, and delegation tools.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult, SessionId};
use hermes_skills::SkillFrontmatter;
use hermes_storage::{CronJobRecord, MemoryScope};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::trait_def::{Tool, ToolContext, ToolResult};

const DEFAULT_SEARCH_LIMIT: usize = 20;
const MAX_SEARCH_LIMIT: usize = 100;
const MAX_MEMORY_KEY_BYTES: usize = 128;
const MAX_MEMORY_CONTENT_BYTES: usize = 4_096;
const MAX_MEMORY_TAGS: usize = 16;
const MAX_MEMORY_TAG_BYTES: usize = 48;

/// One item in the in-memory planning checklist.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    /// Stable, process-local item identifier.
    pub id: u64,
    /// Checklist item text.
    pub text: String,
    /// Whether the item has been completed.
    pub done: bool,
}

type SessionChecklistMap = HashMap<SessionId, (u64, Vec<TodoItem>)>;

/// Session-scoped task checklists shared by clones of the tool.
#[derive(Debug, Clone)]
pub struct TodoTool {
    sessions: Arc<Mutex<SessionChecklistMap>>,
}

impl Default for TodoTool {
    fn default() -> Self {
        Self::new()
    }
}

impl TodoTool {
    /// Construct empty session checklists with 1-based item identifiers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn sessions(&self) -> HermesResult<MutexGuard<'_, SessionChecklistMap>> {
        self.sessions
            .lock()
            .map_err(|_| HermesError::Tool("todo checklist mutex is poisoned".to_owned()))
    }
}

#[async_trait]
impl Tool for TodoTool {
    fn name(&self) -> &str {
        "todo"
    }

    fn description(&self) -> &str {
        "Add, list, toggle, or clear items in a session-local planning checklist."
    }

    fn toolset(&self) -> &str {
        "planning"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "toggle", "clear"]},
                "text": {"type": "string"},
                "id": {"type": "integer", "minimum": 1}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match action(&args)? {
            "add" => {
                let text = required_any_string(&args, &["text", "item", "task"])?;
                let mut sessions = self.sessions()?;
                let (next_id, items) = sessions
                    .entry(ctx.session_id.clone())
                    .or_insert_with(|| (1, Vec::new()));
                let id = *next_id;
                *next_id = next_id.checked_add(1).ok_or_else(|| {
                    HermesError::Tool("todo item identifier space exhausted".to_owned())
                })?;
                let item = TodoItem {
                    id,
                    text: text.to_owned(),
                    done: false,
                };
                items.push(item.clone());
                json_output(json!({"action": "add", "item": item}))
            }
            "list" => {
                let sessions = self.sessions()?;
                let items = sessions
                    .get(&ctx.session_id)
                    .map_or_else(Vec::new, |(_, items)| items.clone());
                json_output(json!({"action": "list", "items": items, "count": items.len()}))
            }
            "toggle" => {
                let id = args.get("id").and_then(Value::as_u64).ok_or_else(|| {
                    HermesError::Validation("toggle requires a positive integer 'id'".to_owned())
                })?;
                let mut sessions = self.sessions()?;
                let Some((_, items)) = sessions.get_mut(&ctx.session_id) else {
                    return Err(HermesError::NotFound(format!("todo item {id}")));
                };
                let item = items
                    .iter_mut()
                    .find(|item| item.id == id)
                    .ok_or_else(|| HermesError::NotFound(format!("todo item {id}")))?;
                item.done = !item.done;
                json_output(json!({"action": "toggle", "item": item}))
            }
            "clear" => {
                let removed = self
                    .sessions()?
                    .remove(&ctx.session_id)
                    .map_or(0, |(_, items)| items.len());
                json_output(json!({"action": "clear", "removed": removed, "items": []}))
            }
            other => Err(unsupported_action("todo", other)),
        }
    }
}

/// Persistent memory operations backed by the tool context's state store.
#[derive(Debug, Clone, Default)]
pub struct MemoryTool;

impl MemoryTool {
    /// Construct a persistent memory tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for MemoryTool {
    fn name(&self) -> &str {
        "memory"
    }

    fn description(&self) -> &str {
        "List, upsert, delete, or search durable agent and user memories."
    }

    fn toolset(&self) -> &str {
        "memory"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "upsert", "delete", "search"]},
                "scope": {"type": "string", "enum": ["agent", "user"], "default": "agent"},
                "key": {"type": "string"},
                "content": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_SEARCH_LIMIT}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        if !ctx.store.memory_enabled() {
            return Err(HermesError::Tool(
                "persistent memory is disabled by configuration".to_owned(),
            ));
        }
        match action(&args)? {
            "list" => {
                let scope = optional_scope(&args)?;
                let entries = ctx.store.list_memory(scope)?;
                json_output(json!({"action": "list", "entries": entries, "count": entries.len()}))
            }
            "upsert" => {
                let scope = optional_scope(&args)?.unwrap_or(MemoryScope::Agent);
                let raw_key = raw_required_string(&args, "key")?;
                validate_memory_key(raw_key)?;
                let key = raw_key.trim();
                let raw_content = raw_required_string(&args, "content")?;
                validate_memory_content(raw_content)?;
                let content = raw_content.trim();
                let tags = validated_memory_tags(args.get("tags"))?;
                let entry = ctx.store.upsert_memory_bounded(
                    scope,
                    key,
                    content,
                    &tags,
                    ctx.store.memory_max_entries(),
                )?;
                json_output(json!({"action": "upsert", "entry": entry}))
            }
            "delete" => {
                let scope = optional_scope(&args)?.unwrap_or(MemoryScope::Agent);
                let raw_key = raw_required_string(&args, "key")?;
                validate_memory_key(raw_key)?;
                let key = raw_key.trim();
                let deleted = ctx.store.delete_memory(scope, key)?;
                json_output(
                    json!({"action": "delete", "scope": scope, "key": key, "deleted": deleted}),
                )
            }
            "search" => {
                let query = required_string(&args, "query")?;
                let limit = search_limit(&args)?;
                let entries = ctx.store.search_memory(query, limit)?;
                json_output(
                    json!({"action": "search", "query": query, "entries": entries, "count": entries.len()}),
                )
            }
            other => Err(unsupported_action("memory", other)),
        }
    }
}

/// FTS5-backed transcript search through the state store.
#[derive(Debug, Clone, Default)]
pub struct SessionSearchTool;

impl SessionSearchTool {
    /// Construct a transcript search tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for SessionSearchTool {
    fn name(&self) -> &str {
        "session_search"
    }

    fn description(&self) -> &str {
        "Search the current session transcript with SQLite FTS5 and return ranked excerpts."
    }

    fn toolset(&self) -> &str {
        "memory"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_SEARCH_LIMIT}
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = required_string(&args, "query")?;
        let limit = search_limit(&args)?;
        let hits = ctx.store.search_session(&ctx.session_id, query, limit)?;
        json_output(json!({"query": query, "hits": hits, "count": hits.len()}))
    }
}

/// Discover and manage agentskills.io-compatible skills.
#[derive(Debug, Clone, Default)]
pub struct SkillsTool;

impl SkillsTool {
    /// Construct a skill lifecycle tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for SkillsTool {
    fn name(&self) -> &str {
        "skills"
    }

    fn description(&self) -> &str {
        "List, search, inspect, create, patch, or remove user and discovered skills."
    }

    fn toolset(&self) -> &str {
        "skills"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "search", "get", "create", "patch", "remove"]},
                "name": {"type": "string"},
                "query": {"type": "string"},
                "frontmatter": {"type": "object"},
                "description": {"type": "string"},
                "body": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "category": {"type": "string"}
            },
            "required": ["action"],
            "additionalProperties": true
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && matches!(action, "create" | "patch" | "remove" | "install") {
            return Err(HermesError::Security(format!(
                "subagents cannot modify global skills with '{action}'"
            )));
        }
        match action {
            "list" => {
                let skills = ctx.skills.discover()?;
                json_output(json!({"action": "list", "skills": skills, "count": skills.len()}))
            }
            "search" => {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                let skills = ctx.skills.search(query)?;
                json_output(
                    json!({"action": "search", "query": query, "skills": skills, "count": skills.len()}),
                )
            }
            "get" => {
                let name = required_string(&args, "name")?;
                let result = ctx.skills.get(name)?;
                match result {
                    Some((record, body)) => json_output(json!({
                        "action": "get", "found": true, "skill": record, "body": body
                    })),
                    None => json_output(json!({"action": "get", "found": false, "name": name})),
                }
            }
            "create" => {
                let frontmatter_value = args
                    .get("frontmatter")
                    .cloned()
                    .unwrap_or_else(|| args.clone());
                let frontmatter: SkillFrontmatter = serde_json::from_value(frontmatter_value)
                    .map_err(|error| {
                        HermesError::Validation(format!("invalid skill frontmatter: {error}"))
                    })?;
                let body = args.get("body").and_then(Value::as_str).unwrap_or("");
                let skill = ctx.skills.create(&frontmatter, body)?;
                json_output(json!({"action": "create", "skill": skill}))
            }
            "patch" => {
                let name = required_string(&args, "name")?;
                let old_text = required_string(&args, "old_text")?;
                let new_text = args
                    .get("new_text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        HermesError::Validation("'new_text' must be a string".to_owned())
                    })?;
                let skill = ctx.skills.patch(name, old_text, new_text)?;
                json_output(json!({"action": "patch", "skill": skill}))
            }
            "remove" => {
                let name = required_string(&args, "name")?;
                let removed = ctx.skills.remove(name)?;
                json_output(json!({"action": "remove", "name": name, "removed": removed}))
            }
            other => Err(unsupported_action("skills", other)),
        }
    }
}

/// Load a complete skill rulebook without preview or result-budget truncation.
#[derive(Debug, Clone, Default)]
pub struct SkillViewTool;

impl SkillViewTool {
    /// Construct a whole-skill loading tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for SkillViewTool {
    fn name(&self) -> &str {
        "skill_view"
    }

    fn description(&self) -> &str {
        "Load the complete body and metadata of one skill by its declared name."
    }

    fn toolset(&self) -> &str {
        "skills"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {"type": "string", "minLength": 1}
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let name = required_string(&args, "name")?;
        match ctx.skills.get(name)? {
            Some((skill, body)) => json_output(json!({
                "success": true,
                "name": skill.name,
                "skill": skill,
                "content": body,
                "truncated": false
            })),
            None => json_output(json!({
                "success": false,
                "name": name,
                "error": "skill not found"
            })),
        }
    }
}

/// Create, list, and delete durable cron job definitions.
#[derive(Debug, Clone, Default)]
pub struct CronTool;

impl CronTool {
    /// Construct a cron management tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for CronTool {
    fn name(&self) -> &str {
        "cronjob"
    }

    fn description(&self) -> &str {
        "List, create, or delete durable cron jobs."
    }

    fn toolset(&self) -> &str {
        "cron"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create", "delete"]},
                "id": {"type": "string"},
                "name": {"type": "string"},
                "schedule": {"type": "string", "description": "Five-field cron expression, @ macro, interval, or supported natural-language schedule"},
                "prompt": {"type": "string"},
                "platform": {"type": "string", "default": "cli"},
                "target": {"type": "string"},
                "enabled": {"type": "boolean", "default": true},
                "next_run_at": {"type": "string", "format": "date-time"}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match action(&args)? {
            "list" => {
                let jobs = ctx
                    .store
                    .list_cron_jobs()?
                    .into_iter()
                    .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
                    .collect::<Vec<_>>();
                json_output(json!({"action": "list", "jobs": jobs, "count": jobs.len()}))
            }
            "create" => {
                if args.get("id").is_some_and(|value| !value.is_null()) {
                    return Err(HermesError::Validation(
                        "'id' is assigned by the server and cannot be supplied".to_owned(),
                    ));
                }
                if args
                    .get("target")
                    .is_some_and(|value| !value.is_null() && !value.is_string())
                {
                    return Err(HermesError::Validation(
                        "'target' must be a string matching the current session".to_owned(),
                    ));
                }
                if args
                    .get("next_run_at")
                    .is_some_and(|value| !value.is_null() && !value.is_string())
                {
                    return Err(HermesError::Validation(
                        "'next_run_at' must be an RFC 3339 string".to_owned(),
                    ));
                }
                if optional_string(&args, "target")
                    .is_some_and(|target| target != ctx.session_id.as_str())
                {
                    return Err(HermesError::Validation(
                        "'target' must match the current session".to_owned(),
                    ));
                }
                let name = required_string(&args, "name")?;
                let schedule =
                    hermes_cron::parse_schedule_input(required_string(&args, "schedule")?)?;
                let parsed_expr = hermes_cron::CronExpr::parse(&schedule)?;
                let now = Utc::now();
                let prompt = required_string(&args, "prompt")?;
                let id = format!("cron-{}", Uuid::new_v4());
                let platform = optional_string(&args, "platform").unwrap_or("cli");
                let next_run_at = optional_string(&args, "next_run_at")
                    .map(|raw| {
                        DateTime::parse_from_rfc3339(raw)
                            .map(|value| value.with_timezone(&Utc))
                            .map_err(|error| {
                                HermesError::Validation(format!(
                                    "'next_run_at' must be RFC 3339: {error}"
                                ))
                            })
                    })
                    .transpose()?
                    .or_else(|| parsed_expr.next_after(now));
                if next_run_at.is_some_and(|run_at| run_at < now) {
                    return Err(HermesError::Validation(
                        "'next_run_at' must not be in the past".to_owned(),
                    ));
                }
                let job = CronJobRecord {
                    id,
                    name: name.to_owned(),
                    schedule,
                    prompt: prompt.to_owned(),
                    platform: platform.to_owned(),
                    target: Some(ctx.session_id.as_str().to_owned()),
                    enabled: args.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                    next_run_at,
                    last_run_at: None,
                    last_status: None,
                    created_at: now,
                };
                ctx.store.upsert_cron_job(&job)?;
                json_output(json!({"action": "create", "job": job}))
            }
            "delete" => {
                let id = required_string(&args, "id")?;
                ctx.store
                    .get_cron_job(id)?
                    .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
                    .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))?;
                let deleted = ctx.store.delete_cron_job(id)?;
                json_output(json!({"action": "delete", "id": id, "deleted": deleted}))
            }
            other => Err(unsupported_action("cronjob", other)),
        }
    }
}

/// Emit a structured question for a user clarification interaction.
#[derive(Debug, Clone, Default)]
pub struct ClarifyTool;

impl ClarifyTool {
    /// Construct a clarification tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for ClarifyTool {
    fn name(&self) -> &str {
        "clarify"
    }

    fn description(&self) -> &str {
        "Return a structured question and optional choices when user input is needed."
    }

    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
                "context": {"type": "string"}
            },
            "required": ["question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        let question = required_string(&args, "question")?;
        let options = string_array(args.get("options"))?;
        json_output(json!({
            "type": "clarification",
            "question": question,
            "options": options,
            "context": optional_string(&args, "context"),
        }))
    }
}

/// Delegate a task to a configured subagent runner, subject to a depth cap.
#[derive(Debug, Clone, Default)]
pub struct DelegateTaskTool;

impl DelegateTaskTool {
    /// Construct a delegation tool.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl Tool for DelegateTaskTool {
    fn name(&self) -> &str {
        "delegate_task"
    }

    fn description(&self) -> &str {
        "Delegate a bounded subtask to a subagent, or return a structured delegation intent."
    }

    fn toolset(&self) -> &str {
        "delegation"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "context": {"description": "Optional JSON context for the subagent"}
            },
            "required": ["task"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        if ctx.delegation_depth >= ctx.max_delegation_depth {
            return Err(HermesError::Tool(format!(
                "delegation depth cap reached: current {} maximum {}",
                ctx.delegation_depth, ctx.max_delegation_depth
            )));
        }
        let task = required_string(&args, "task")?;
        let next_depth = ctx
            .delegation_depth
            .checked_add(1)
            .ok_or_else(|| HermesError::Tool("delegation depth overflow".to_owned()))?;
        if let Some(runner) = ctx.subagent_runner.as_ref() {
            let label = args
                .get("role")
                .or_else(|| args.get("label"))
                .and_then(Value::as_str)
                .map_or_else(|| format!("subagent-d{next_depth}"), str::to_owned);
            let result = runner(task.to_owned(), label).await?;
            return json_output(json!({
                "delegated": true,
                "task": task,
                "depth": next_depth,
                "result": result,
            }));
        }
        json_output(json!({
            "delegated": false,
            "depth": next_depth,
            "intent": {
                "task": task,
                "context": args.get("context").cloned().unwrap_or(Value::Null),
            },
            "guidance": "No subagent runner is configured; an orchestrator may execute this intent at the indicated depth."
        }))
    }
}

fn action(args: &Value) -> HermesResult<&str> {
    required_string(args, "action")
}

fn raw_required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn required_any_string<'a>(args: &'a Value, keys: &[&str]) -> HermesResult<&'a str> {
    keys.iter()
        .find_map(|key| {
            args.get(*key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
        })
        .ok_or_else(|| HermesError::Validation(format!("'{}' must be a non-empty string", keys[0])))
}

fn optional_string<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

fn validate_memory_key(key: &str) -> HermesResult<()> {
    validate_memory_inline_text("key", key, MAX_MEMORY_KEY_BYTES)
}

fn validate_memory_content(content: &str) -> HermesResult<()> {
    if content.len() > MAX_MEMORY_CONTENT_BYTES {
        return Err(HermesError::Validation(format!(
            "memory content must not exceed {MAX_MEMORY_CONTENT_BYTES} bytes"
        )));
    }
    if content.chars().any(|character| {
        (character.is_control() && character != '\n' && character != '\t')
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(
            "memory content contains a forbidden control or line-break character".to_owned(),
        ));
    }
    Ok(())
}

fn validated_memory_tags(value: Option<&Value>) -> HermesResult<Vec<String>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("expected an array of non-empty strings".to_owned())
    })?;
    if values.len() > MAX_MEMORY_TAGS {
        return Err(HermesError::Validation(format!(
            "memory tags must not contain more than {MAX_MEMORY_TAGS} entries"
        )));
    }
    let mut tags = Vec::with_capacity(values.len());
    for item in values {
        let raw = item.as_str().ok_or_else(|| {
            HermesError::Validation("expected every array item to be a non-empty string".to_owned())
        })?;
        validate_memory_inline_text("tag", raw, MAX_MEMORY_TAG_BYTES)?;
        tags.push(raw.trim().to_owned());
    }
    Ok(tags)
}

fn validate_memory_inline_text(field: &str, value: &str, max_bytes: usize) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "memory {field} must not be empty"
        )));
    }
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "memory {field} must not exceed {max_bytes} bytes"
        )));
    }
    if value.chars().any(|character| {
        character.is_control()
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(format!(
            "memory {field} contains a forbidden control or line-break character"
        )));
    }
    Ok(())
}

fn is_unicode_line_break(character: char) -> bool {
    matches!(character, '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn is_dangerous_invisible(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

fn optional_scope(args: &Value) -> HermesResult<Option<MemoryScope>> {
    optional_string(args, "scope")
        .map(|raw| {
            MemoryScope::parse(raw)
                .ok_or_else(|| HermesError::Validation(format!("unsupported memory scope '{raw}'")))
        })
        .transpose()
}

fn search_limit(args: &Value) -> HermesResult<usize> {
    let raw = args
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_SEARCH_LIMIT as u64);
    let limit = usize::try_from(raw)
        .map_err(|_| HermesError::Validation("search limit is too large".to_owned()))?;
    if limit > MAX_SEARCH_LIMIT {
        return Err(HermesError::Validation(format!(
            "search limit must not exceed {MAX_SEARCH_LIMIT}"
        )));
    }
    Ok(limit)
}

fn string_array(value: Option<&Value>) -> HermesResult<Vec<String>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("expected an array of non-empty strings".to_owned())
    })?;
    values
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    HermesError::Validation(
                        "expected every array item to be a non-empty string".to_owned(),
                    )
                })
        })
        .collect()
}

fn unsupported_action(tool: &str, action: &str) -> HermesError {
    HermesError::Validation(format!("unsupported {tool} action '{action}'"))
}

fn json_output(value: Value) -> HermesResult<ToolResult> {
    let text = serde_json::to_string_pretty(&value)
        .map_err(|error| HermesError::Serialization(error.to_string()))?;
    Ok(ToolResult {
        output: text,
        is_error: false,
        metadata: value,
    })
}
