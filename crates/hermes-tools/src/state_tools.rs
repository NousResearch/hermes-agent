//! Planning, persistent state, skills, clarification, and delegation tools.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SessionId, validate_subagent_schema_definition};
use hermes_security::Redactor;
use hermes_skills::SkillFrontmatter;
use hermes_storage::{
    CronJobRecord, CronRunRecord, MemoryScope, SenderScope, SessionOrigin, StateStore,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, UtcOffset};
use tokio::task::JoinSet;
use uuid::Uuid;

use crate::trait_def::{Tool, ToolContext, ToolResult};

const DEFAULT_SEARCH_LIMIT: usize = 20;
const MAX_SEARCH_LIMIT: usize = 100;
const MAX_SEARCH_QUERY_BYTES: usize = 512;
const MAX_SESSION_ID_ARG_BYTES: usize = 256;
const DEFAULT_MEMORY_LIST_LIMIT: usize = 50;
const MAX_MEMORY_LIST_LIMIT: usize = 100;
const MAX_MEMORY_KEY_BYTES: usize = 128;
const MAX_MEMORY_CONTENT_BYTES: usize = 4_096;
const MAX_MEMORY_TAGS: usize = 16;
const MAX_MEMORY_TAG_BYTES: usize = 48;
const MAX_STRING_ARRAY_ITEMS: usize = 64;
const MAX_STRING_ARRAY_ITEM_BYTES: usize = 256;
const MAX_TODO_SESSIONS: usize = 256;
const MAX_TODO_ITEMS_PER_SESSION: usize = 128;
const MAX_TODO_TEXT_BYTES: usize = 1_024;
const MAX_CRON_JOBS_PER_SESSION: usize = 64;
const MAX_CRON_NAME_BYTES: usize = 128;
const MAX_CRON_SCHEDULE_BYTES: usize = 256;
const MAX_CRON_PROMPT_BYTES: usize = 8_192;
const MAX_CRON_PLATFORM_BYTES: usize = 64;
const MAX_SKILL_VIEW_BYTES: usize = 128 * 1024;
const MAX_DELEGATE_TASK_BYTES: usize = 16 * 1024;
const MAX_DELEGATE_CONTEXT_BYTES: usize = 16 * 1024;
const MAX_DELEGATE_LABEL_BYTES: usize = 64;
const MAX_PARALLEL_DELEGATE_TASKS: usize = 8;
const MAX_DELEGATE_CHILDREN_PER_SESSION: usize = 16;
const MAX_DELEGATE_SESSIONS: usize = 256;
const DELEGATE_CAPPED_TTL: Duration = Duration::from_hours(24);
const MAX_PARENT_WALK_HOPS: usize = 64;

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

#[derive(Debug)]
struct SessionChecklist {
    next_id: u64,
    last_touched: u64,
    items: Vec<TodoItem>,
}

#[derive(Debug, Default)]
struct TodoStore {
    tick: u64,
    sessions: HashMap<SessionId, SessionChecklist>,
}

impl TodoStore {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn evict_oldest_if_full(&mut self, incoming: &SessionId) {
        if self.sessions.contains_key(incoming) || self.sessions.len() < MAX_TODO_SESSIONS {
            return;
        }
        let oldest = self
            .sessions
            .iter()
            .min_by(|(left_id, left), (right_id, right)| {
                left.last_touched
                    .cmp(&right.last_touched)
                    .then_with(|| left_id.as_str().cmp(right_id.as_str()))
            })
            .map(|(id, _)| id.clone());
        if let Some(id) = oldest {
            self.sessions.remove(&id);
        }
    }
}

/// Bounded, session-scoped task checklists shared by clones of the tool.
#[derive(Debug, Clone)]
pub struct TodoTool {
    sessions: Arc<Mutex<TodoStore>>,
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
            sessions: Arc::new(Mutex::new(TodoStore::default())),
        }
    }

    /// Remove and discard any checklist stored for `session_id`, returning
    /// `true` when an entry was removed.
    pub fn evict_session(&self, session_id: &SessionId) -> bool {
        self.sessions
            .lock()
            .is_ok_and(|mut store| store.sessions.remove(session_id).is_some())
    }

    fn sessions(&self) -> HermesResult<MutexGuard<'_, TodoStore>> {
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
                "text": {"type": "string", "maxLength": MAX_TODO_TEXT_BYTES},
                "id": {"type": "integer", "minimum": 1}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        match action(&args)? {
            "add" => {
                let raw_text = raw_required_any_string(&args, &["text", "item", "task"])?;
                validate_inline_text("todo", "text", raw_text, MAX_TODO_TEXT_BYTES)?;
                let text = raw_text.trim();
                let mut store = self.sessions()?;
                store.evict_oldest_if_full(&ctx.session_id);
                let touched = store.next_tick();
                let checklist = store
                    .sessions
                    .entry(ctx.session_id.clone())
                    .or_insert_with(|| SessionChecklist {
                        next_id: 1,
                        last_touched: touched,
                        items: Vec::new(),
                    });
                checklist.last_touched = touched;
                if checklist.items.len() >= MAX_TODO_ITEMS_PER_SESSION {
                    return Err(HermesError::Validation(format!(
                        "todo list cannot exceed {MAX_TODO_ITEMS_PER_SESSION} items per session"
                    )));
                }
                let id = checklist.next_id;
                checklist.next_id = checklist.next_id.checked_add(1).ok_or_else(|| {
                    HermesError::Tool("todo item identifier space exhausted".to_owned())
                })?;
                let item = TodoItem {
                    id,
                    text: text.to_owned(),
                    done: false,
                };
                checklist.items.push(item.clone());
                json_output(json!({"action": "add", "item": item}))
            }
            "list" => {
                let mut store = self.sessions()?;
                let items = if store.sessions.contains_key(&ctx.session_id) {
                    let touched = store.next_tick();
                    store
                        .sessions
                        .get_mut(&ctx.session_id)
                        .map_or_else(Vec::new, |checklist| {
                            checklist.last_touched = touched;
                            checklist.items.clone()
                        })
                } else {
                    Vec::new()
                };
                json_output(json!({"action": "list", "items": items, "count": items.len()}))
            }
            "toggle" => {
                let id = args
                    .get("id")
                    .and_then(Value::as_u64)
                    .filter(|value| *value >= 1)
                    .ok_or_else(|| {
                        HermesError::Validation(
                            "toggle requires a positive integer 'id'".to_owned(),
                        )
                    })?;
                let mut store = self.sessions()?;
                let touched = store.next_tick();
                let Some(checklist) = store.sessions.get_mut(&ctx.session_id) else {
                    return Err(HermesError::NotFound(format!("todo item {id}")));
                };
                checklist.last_touched = touched;
                let item = checklist
                    .items
                    .iter_mut()
                    .find(|item| item.id == id)
                    .ok_or_else(|| HermesError::NotFound(format!("todo item {id}")))?;
                item.done = !item.done;
                json_output(json!({"action": "toggle", "item": item}))
            }
            "clear" => {
                let removed = self
                    .sessions()?
                    .sessions
                    .remove(&ctx.session_id)
                    .map_or(0, |checklist| checklist.items.len());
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
                "query": {"type": "string", "maxLength": MAX_SEARCH_QUERY_BYTES},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_MEMORY_LIST_LIMIT},
                "offset": {"type": "integer", "minimum": 0}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && matches!(action, "upsert" | "delete") {
            return Err(HermesError::Security(format!(
                "subagents cannot modify persistent memory with '{action}'"
            )));
        }
        if !ctx.store.memory_enabled() {
            return Err(HermesError::Tool(
                "persistent memory is disabled by configuration".to_owned(),
            ));
        }
        match action {
            "list" => {
                let scope = optional_scope(&args)?;
                let limit = optional_usize(
                    &args,
                    "limit",
                    DEFAULT_MEMORY_LIST_LIMIT,
                    MAX_MEMORY_LIST_LIMIT,
                )?;
                let offset = optional_usize(&args, "offset", 0, usize::MAX)?;
                let all_entries = ctx.store.list_memory(scope)?;
                let total = all_entries.len();
                let entries: Vec<_> = all_entries.into_iter().skip(offset).take(limit).collect();
                let truncated = offset.saturating_add(entries.len()) < total;
                json_output(json!({
                    "action": "list",
                    "entries": entries,
                    "count": entries.len(),
                    "total": total,
                    "offset": offset,
                    "limit": limit,
                    "truncated": truncated,
                }))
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
                let query = validated_search_query(&args)?;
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

/// How much recall the caller keeps under `group_sessions.recall_scope`.
///
/// A config that cannot be read fails closed: it reads as the sender scope
/// with no operators, so a broken config never reopens shared group recall.
enum RecallConfig {
    /// `group_sessions.recall_scope: shared` (default): unlimited recall.
    Shared,
    /// `group_sessions.recall_scope: sender`, with its operator list.
    Sender { operators: Vec<String> },
}

enum CallerTurnOrigin {
    Found {
        platform: String,
        origin: SessionOrigin,
    },
    UnattributedLocal,
    FailClosed,
}

const fn deny_all_sender_scope() -> SenderScope {
    SenderScope {
        source: String::new(),
        user_id: String::new(),
        chat_id: String::new(),
        include_dms: false,
    }
}

/// The recall limit for this caller, or `None` only for an unattributed local
/// session. Messaging callers are always constrained to their stored sender and
/// platform, including direct messages and every failure case.
fn sender_recall_scope(ctx: &ToolContext, operators: &[String]) -> Option<SenderScope> {
    match caller_turn_origin(ctx) {
        CallerTurnOrigin::UnattributedLocal => None,
        CallerTurnOrigin::FailClosed => Some(deny_all_sender_scope()),
        CallerTurnOrigin::Found { platform, origin } => {
            let Some(chat_type) = origin
                .chat_type
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            else {
                return Some(deny_all_sender_scope());
            };
            let Some(user_id) = origin
                .user_id
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned)
            else {
                return Some(deny_all_sender_scope());
            };
            let is_dm = chat_type.eq_ignore_ascii_case("dm");
            let include_dms = is_dm
                || operators
                    .iter()
                    .any(|operator| operator.trim() == format!("{platform}:{user_id}"));
            Some(SenderScope {
                source: platform,
                user_id,
                chat_id: origin.chat_id.unwrap_or_default(),
                include_dms,
            })
        }
    }
}

/// Resolve the live turn's chat origin without converting incomplete or broken
/// lineage into unlimited recall.
fn caller_turn_origin(ctx: &ToolContext) -> CallerTurnOrigin {
    let mut current = ctx.session_id.clone();
    let mut visited = HashSet::new();
    visited.insert(current.as_str().to_owned());
    for _ in 0..MAX_PARENT_WALK_HOPS {
        let Ok(Some(meta)) = ctx.store.get_session(&current) else {
            return CallerTurnOrigin::FailClosed;
        };
        let Ok(Some(origin)) = ctx.store.get_session_origin(&current) else {
            return CallerTurnOrigin::FailClosed;
        };
        if origin
            .chat_type
            .as_deref()
            .is_some_and(|chat_type| !chat_type.trim().is_empty())
        {
            let attributed = origin
                .user_id
                .as_deref()
                .is_some_and(|user_id| !user_id.trim().is_empty());
            return if attributed && !meta.platform.trim().is_empty() {
                CallerTurnOrigin::Found {
                    platform: meta.platform,
                    origin,
                }
            } else {
                CallerTurnOrigin::FailClosed
            };
        }
        let Some(parent) = meta.parent_session_id else {
            return if is_local_recall_platform(&meta.platform) {
                CallerTurnOrigin::UnattributedLocal
            } else {
                CallerTurnOrigin::FailClosed
            };
        };
        if !visited.insert(parent.as_str().to_owned()) {
            return CallerTurnOrigin::FailClosed;
        }
        current = parent;
    }
    CallerTurnOrigin::FailClosed
}

fn is_local_recall_platform(platform: &str) -> bool {
    matches!(platform.trim(), "cli" | "tui" | "desktop" | "test")
}

/// Load the effective recall config from the caller's profile home.
///
/// An absent config file is the default (shared recall). An unreadable or
/// unparseable one must not silently drop an established
/// `recall_scope: sender`: it reads as the sender scope with no operators.
fn recall_config(ctx: &ToolContext) -> RecallConfig {
    match hermes_core::HermesConfig::load(&ctx.hermes_home.config_file()) {
        Ok(config) => {
            let operators = &config.group_sessions.recall_operators;
            if operators.len() > hermes_core::config::MAX_RECALL_OPERATORS
                || operators
                    .iter()
                    .any(|operator| operator.len() > hermes_core::config::MAX_RECALL_OPERATOR_BYTES)
            {
                tracing::warn!(
                    "session_search: recall operator limits exceeded; scoping recall to the sender"
                );
                return RecallConfig::Sender {
                    operators: Vec::new(),
                };
            }
            if config.group_sessions.recall_scope == hermes_core::RecallScope::Sender {
                RecallConfig::Sender {
                    operators: config.group_sessions.recall_operators,
                }
            } else {
                RecallConfig::Shared
            }
        }
        Err(error) => {
            tracing::warn!(
                error = %error,
                "session_search: config.yaml unreadable; scoping group recall to the sender"
            );
            RecallConfig::Sender {
                operators: Vec::new(),
            }
        }
    }
}

/// The stored `(platform, origin)` pair for one session row, when it exists.
fn session_row_origin(ctx: &ToolContext, session_id: &str) -> Option<(String, SessionOrigin)> {
    let id = SessionId(session_id.to_owned());
    let meta = ctx.store.get_session(&id).ok()??;
    let origin = ctx.store.get_session_origin(&id).ok()??;
    Some((meta.platform, origin))
}

/// Whether `session_id`'s stored row is inside `scope` (`None` = always true).
fn session_in_scope(ctx: &ToolContext, scope: Option<&SenderScope>, session_id: &str) -> bool {
    let Some(scope) = scope else {
        return true;
    };
    session_row_origin(ctx, session_id).is_some_and(|(platform, origin)| {
        scope.admits(
            Some(platform.as_str()),
            origin.user_id.as_deref(),
            origin.chat_id.as_deref(),
            origin.chat_type.as_deref(),
        )
    })
}

/// The validated optional `session_id` argument (present and non-blank, or absent).
fn optional_session_id(args: &Value) -> HermesResult<Option<String>> {
    let Some(raw) = args.get("session_id").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let raw = raw
        .as_str()
        .ok_or_else(|| HermesError::Validation("'session_id' must be a string".to_owned()))?;
    validate_inline_text(
        "session_search",
        "session_id",
        raw,
        MAX_SESSION_ID_ARG_BYTES,
    )?;
    Ok(Some(raw.trim().to_owned()))
}

/// The validated optional `query` argument: absent means browse, present must
/// be non-blank and bounded like a required one.
fn optional_search_query(args: &Value) -> HermesResult<Option<String>> {
    if args.get("query").is_none_or(Value::is_null) {
        return Ok(None);
    }
    validated_search_query(args).map(|query| Some(query.to_owned()))
}

fn session_not_found(session_id: &str) -> ToolResult {
    ToolResult {
        output: format!("session_id not found: {session_id}"),
        is_error: true,
        metadata: json!({"error": "session_not_found", "session_id": session_id}),
    }
}

#[async_trait]
impl Tool for SessionSearchTool {
    fn name(&self) -> &str {
        "session_search"
    }

    fn description(&self) -> &str {
        "Search the current session transcript with SQLite FTS5, search another \
         session by id, or list recent sessions for recall."
    }

    fn toolset(&self) -> &str {
        "memory"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": MAX_SEARCH_QUERY_BYTES},
                "session_id": {"type": "string", "maxLength": MAX_SESSION_ID_ARG_BYTES},
                "limit": {"type": "integer", "minimum": 0, "maximum": MAX_SEARCH_LIMIT}
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = optional_search_query(&args)?;
        let session_id = optional_session_id(&args)?;
        let limit = search_limit(&args)?;
        let scope = match recall_config(ctx) {
            RecallConfig::Shared => None,
            RecallConfig::Sender { operators } => sender_recall_scope(ctx, &operators),
        };
        if let Some(session_id) = session_id.as_deref() {
            // An out-of-scope session reads as a miss, not a refusal.
            if !session_in_scope(ctx, scope.as_ref(), session_id) {
                return Ok(session_not_found(session_id));
            }
            if let Some(query) = query.as_deref() {
                let hits =
                    ctx.store
                        .search_session(&SessionId(session_id.to_owned()), query, limit)?;
                return json_output(json!({
                    "query": query,
                    "session_id": session_id,
                    "hits": hits,
                    "count": hits.len()
                }));
            }
            // Read shape: the session's stored summary.
            let Some(session) = ctx.store.get_session(&SessionId(session_id.to_owned()))? else {
                return Ok(session_not_found(session_id));
            };
            return json_output(json!({
                "action": "get",
                "session": {
                    "session_id": session.id,
                    "title": session.title,
                    "platform": session.platform,
                    "message_count": session.message_count,
                    "updated_at": session.updated_at
                }
            }));
        }
        if let Some(query) = query.as_deref() {
            if scope.is_some() && !session_in_scope(ctx, scope.as_ref(), ctx.session_id.as_str()) {
                return json_output(json!({"query": query, "hits": [], "count": 0}));
            }
            let hits = ctx.store.search_session(&ctx.session_id, query, limit)?;
            return json_output(json!({"query": query, "hits": hits, "count": hits.len()}));
        }
        // Browse shape: recent sessions the caller may recall. The current
        // session's lineage root is already in the caller's live context, so it
        // never occupies a browse row (upstream skips current roots too).
        let sessions =
            ctx.store
                .list_sessions_scoped(limit.saturating_add(1), 0, scope.as_ref())?;
        let current_root = resolve_root_session_id(&ctx.store, &ctx.session_id).ok();
        let mut sessions: Vec<_> = sessions
            .into_iter()
            .filter(|session| Some(&session.id) != current_root.as_ref())
            .collect();
        sessions.truncate(limit);
        let count = sessions.len();
        json_output(json!({
            "action": "list",
            "sessions": sessions,
            "count": count
        }))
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
                let query = match raw_optional_string(&args, "query")? {
                    None | Some("") => "",
                    Some(raw) if raw.trim().is_empty() => {
                        if raw.len() > MAX_SEARCH_QUERY_BYTES {
                            return Err(HermesError::Validation(format!(
                                "skills query must not exceed {MAX_SEARCH_QUERY_BYTES} bytes"
                            )));
                        }
                        if raw.chars().any(|character| {
                            character.is_control()
                                || is_unicode_line_break(character)
                                || is_dangerous_invisible(character)
                        }) {
                            return Err(HermesError::Validation(
                                "skills query contains a forbidden control or line-break character"
                                    .to_owned(),
                            ));
                        }
                        ""
                    }
                    Some(raw) => {
                        validate_inline_text("skills", "query", raw, MAX_SEARCH_QUERY_BYTES)?;
                        raw.trim()
                    }
                };
                let skills = ctx.skills.search(query)?;
                json_output(
                    json!({"action": "search", "query": query, "skills": skills, "count": skills.len()}),
                )
            }
            "get" => {
                let name = required_string(&args, "name")?;
                let result = ctx.skills.get(name)?;
                match result {
                    Some((record, body)) => {
                        let (body, truncated) = bounded_skill_body(&body);
                        json_output(json!({
                            "action": "get",
                            "found": true,
                            "skill": record,
                            "body": body,
                            "truncated": truncated,
                        }))
                    }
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
                let body = raw_optional_string(&args, "body")?.unwrap_or("");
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

/// Load a skill rulebook by name, capped at 128 KiB on UTF-8 boundaries.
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
            Some((skill, body)) => {
                let (content, truncated) = bounded_skill_body(&body);
                json_output(json!({
                    "success": true,
                    "name": skill.name,
                    "skill": skill,
                    "content": content,
                    "truncated": truncated
                }))
            }
            None => json_output(json!({
                "success": false,
                "name": name,
                "error": "skill not found"
            })),
        }
    }
}

/// Callback that executes one cron job immediately through the active
/// scheduler, receiving the session's store and the job id.
///
/// The runner typically wraps [`hermes_cron::CronScheduler::run_now`] so a
/// manual run reuses the exact scheduled-execution path.
pub type CronManualRunner = Arc<
    dyn Fn(
            Arc<StateStore>,
            String,
        ) -> Pin<Box<dyn Future<Output = HermesResult<CronRunRecord>> + Send>>
        + Send
        + Sync,
>;

/// Maximum byte length of a cron job id accepted by the tool.
const MAX_CRON_ID_BYTES: usize = 128;

/// Maximum byte length of a cron job target accepted by the tool.
const MAX_CRON_TARGET_BYTES: usize = 512;

/// Default number of run history rows returned by the `runs` action.
const DEFAULT_CRON_RUNS_LIMIT: usize = 10;

/// Maximum number of run history rows returned by the `runs` action.
const MAX_CRON_RUNS_LIMIT: usize = 50;

/// Create, list, update, pause, resume, run, and delete durable cron jobs.
#[derive(Clone, Default)]
pub struct CronTool {
    runner: Option<CronManualRunner>,
}

impl std::fmt::Debug for CronTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CronTool").finish_non_exhaustive()
    }
}

impl CronTool {
    /// Construct a cron management tool without a manual-run runner.
    ///
    /// The `run` action fails closed until a runner is attached with
    /// [`CronTool::with_runner`].
    #[must_use]
    pub const fn new() -> Self {
        Self { runner: None }
    }

    /// Attach the runner used by the `run` action.
    #[must_use]
    pub fn with_runner(mut self, runner: CronManualRunner) -> Self {
        self.runner = Some(runner);
        self
    }

    /// List cron jobs owned by the current session.
    fn list(ctx: &ToolContext) -> HermesResult<ToolResult> {
        let jobs = ctx
            .store
            .list_cron_jobs()?
            .into_iter()
            .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
            .collect::<Vec<_>>();
        json_output(json!({"action": "list", "jobs": jobs, "count": jobs.len()}))
    }

    /// Create a new session-owned cron job.
    fn create(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        if args.get("id").is_some_and(|value| !value.is_null()) {
            return Err(HermesError::Validation(
                "'id' is assigned by the server and cannot be supplied".to_owned(),
            ));
        }
        if optional_string(args, "target")?.is_some_and(|target| target != ctx.session_id.as_str())
        {
            return Err(HermesError::Validation(
                "'target' must match the current session".to_owned(),
            ));
        }
        let raw_name = raw_required_string(args, "name")?;
        validate_inline_text("cron", "name", raw_name, MAX_CRON_NAME_BYTES)?;
        let name = raw_name.trim();
        let raw_schedule = raw_required_string(args, "schedule")?;
        validate_inline_text("cron", "schedule", raw_schedule, MAX_CRON_SCHEDULE_BYTES)?;
        let schedule = hermes_cron::parse_schedule_input(raw_schedule.trim())?;
        let parsed_expr = hermes_cron::CronExpr::parse(&schedule)?;
        let now = OffsetDateTime::now_utc();
        let next_occurrence = parsed_expr.next_after(now).ok_or_else(|| {
            HermesError::Validation(format!(
                "cron schedule '{schedule}' has no future occurrence"
            ))
        })?;
        let raw_prompt = raw_required_string(args, "prompt")?;
        validate_multiline_text("cron", "prompt", raw_prompt, MAX_CRON_PROMPT_BYTES)?;
        let prompt = raw_prompt.trim();
        let platform = match raw_optional_string(args, "platform")? {
            Some(raw_platform) => {
                validate_inline_text("cron", "platform", raw_platform, MAX_CRON_PLATFORM_BYTES)?;
                raw_platform.trim()
            }
            None => "cli",
        };
        let enabled = optional_bool(args, "enabled", true)?;
        let next_run_at = match optional_string(args, "next_run_at")? {
            Some(raw) => OffsetDateTime::parse(raw, &Rfc3339)
                .map(|value| value.to_offset(UtcOffset::UTC))
                .map_err(|error| {
                    HermesError::Validation(format!("'next_run_at' must be RFC 3339: {error}"))
                })?,
            None => next_occurrence,
        };
        if next_run_at < now {
            return Err(HermesError::Validation(
                "'next_run_at' must not be in the past".to_owned(),
            ));
        }
        let id = format!("cron-{}", Uuid::new_v4());
        let job = CronJobRecord {
            id,
            name: name.to_owned(),
            schedule,
            prompt: prompt.to_owned(),
            platform: platform.to_owned(),
            target: Some(ctx.session_id.as_str().to_owned()),
            enabled,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        ctx.store.upsert_cron_job_bounded(
            &job,
            hermes_storage::store::DEFAULT_MAX_CRON_JOBS,
            MAX_CRON_JOBS_PER_SESSION,
        )?;
        json_output(json!({"action": "create", "job": job}))
    }

    /// Apply a partial update to a session-owned cron job.
    fn update(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if args
            .get("next_run_at")
            .is_some_and(|value| !value.is_null())
        {
            return Err(HermesError::Validation(
                "'next_run_at' cannot be updated; adjust the schedule or use pause/resume"
                    .to_owned(),
            ));
        }
        let mut updated = job.clone();
        let mut changed = false;
        let mut schedule_changed = false;
        if let Some(raw_name) = raw_optional_string(args, "name")? {
            validate_inline_text("cron", "name", raw_name, MAX_CRON_NAME_BYTES)?;
            raw_name.trim().clone_into(&mut updated.name);
            changed = true;
        }
        if let Some(raw_schedule) = raw_optional_string(args, "schedule")? {
            validate_inline_text("cron", "schedule", raw_schedule, MAX_CRON_SCHEDULE_BYTES)?;
            updated.schedule = hermes_cron::parse_schedule_input(raw_schedule.trim())?;
            schedule_changed = true;
            changed = true;
        }
        if let Some(raw_prompt) = raw_optional_string(args, "prompt")? {
            if raw_prompt.trim().is_empty() {
                return Err(HermesError::Validation(
                    "'prompt' must not be empty".to_owned(),
                ));
            }
            validate_multiline_text("cron", "prompt", raw_prompt, MAX_CRON_PROMPT_BYTES)?;
            raw_prompt.trim().clone_into(&mut updated.prompt);
            changed = true;
        }
        if let Some(raw_platform) = raw_optional_string(args, "platform")? {
            validate_inline_text("cron", "platform", raw_platform, MAX_CRON_PLATFORM_BYTES)?;
            raw_platform.trim().clone_into(&mut updated.platform);
            changed = true;
        }
        if let Some(raw_target) = raw_optional_string(args, "target")? {
            validate_inline_text("cron", "target", raw_target, MAX_CRON_TARGET_BYTES)?;
            if raw_target != ctx.session_id.as_str() {
                return Err(HermesError::Validation(
                    "'target' must match the current session".to_owned(),
                ));
            }
            updated.target = Some(raw_target.to_owned());
            changed = true;
        }
        let enabled = optional_bool(args, "enabled", updated.enabled)?;
        if enabled != updated.enabled {
            updated.enabled = enabled;
            changed = true;
        }
        if !changed {
            return Err(HermesError::Validation(
                "update requires at least one field to change".to_owned(),
            ));
        }
        // Enabled jobs recompute their next occurrence after a schedule or
        // enable transition; disabled jobs keep no next occurrence.
        if updated.enabled {
            let expression = hermes_cron::CronExpr::parse(&updated.schedule)?;
            if schedule_changed || updated.next_run_at.is_none() {
                updated.next_run_at = Some(
                    expression
                        .next_after(OffsetDateTime::now_utc())
                        .ok_or_else(|| {
                            HermesError::Validation(format!(
                                "cron schedule '{}' has no future occurrence",
                                updated.schedule
                            ))
                        })?,
                );
            }
        } else {
            updated.next_run_at = None;
        }
        ctx.store.upsert_cron_job(&updated)?;
        json_output(json!({"action": "update", "job": updated}))
    }

    /// Pause a session-owned cron job, clearing its next occurrence.
    fn pause(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if !job.enabled {
            return json_output(json!({"action": "pause", "job": job, "changed": false}));
        }
        if !ctx.store.set_cron_job_enabled(&job.id, false, None)? {
            return Err(HermesError::NotFound(format!("cron job {}", job.id)));
        }
        let paused = load_cron_job(&job.id, ctx)?;
        json_output(json!({"action": "pause", "job": paused, "changed": true}))
    }

    /// Resume a session-owned cron job from a fresh future occurrence.
    fn resume(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        if job.enabled && job.next_run_at.is_some() {
            return json_output(json!({"action": "resume", "job": job, "changed": false}));
        }
        let expression = hermes_cron::CronExpr::parse(&job.schedule)?;
        let next_run_at = expression
            .next_after(OffsetDateTime::now_utc())
            .ok_or_else(|| {
                HermesError::Validation(format!(
                    "cron schedule '{}' has no future occurrence",
                    job.schedule
                ))
            })?;
        if !ctx
            .store
            .set_cron_job_enabled(&job.id, true, Some(next_run_at))?
        {
            return Err(HermesError::NotFound(format!("cron job {}", job.id)));
        }
        let resumed = load_cron_job(&job.id, ctx)?;
        json_output(json!({"action": "resume", "job": resumed, "changed": true}))
    }

    /// List a bounded window of recent runs for a session-owned cron job.
    fn runs(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        let limit = cron_runs_limit(args)?;
        let runs = ctx.store.list_cron_runs(&job.id, limit)?;
        json_output(json!({
            "action": "runs",
            "id": job.id,
            "runs": runs,
            "count": runs.len()
        }))
    }

    /// Execute a session-owned cron job immediately through the attached
    /// runner, reusing the scheduler execution path.
    async fn run(&self, args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let job = session_cron_job(args, ctx)?;
        let Some(runner) = self.runner.as_ref() else {
            return Err(HermesError::Tool(
                "manual cron run requires an active scheduler".to_owned(),
            ));
        };
        let run = runner(Arc::clone(&ctx.store), job.id.clone()).await?;
        json_output(json!({"action": "run", "id": job.id, "run": run}))
    }

    /// Delete a session-owned cron job.
    fn delete(args: &Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let id = required_cron_id(args)?;
        ctx.store
            .get_cron_job(id)?
            .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
            .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))?;
        let deleted = ctx.store.delete_cron_job(id)?;
        json_output(json!({"action": "delete", "id": id, "deleted": deleted}))
    }
}

#[async_trait]
impl Tool for CronTool {
    fn name(&self) -> &str {
        "cronjob"
    }

    fn description(&self) -> &str {
        "List, create, update, pause, resume, run, inspect runs of, or delete durable cron jobs."
    }

    fn toolset(&self) -> &str {
        "cron"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create", "update", "pause", "resume", "run", "runs", "delete"]},
                "id": {"type": "string", "maxLength": MAX_CRON_ID_BYTES, "description": "Job id (required for update, pause, resume, run, runs, and delete)"},
                "name": {"type": "string", "maxLength": MAX_CRON_NAME_BYTES},
                "schedule": {"type": "string", "maxLength": MAX_CRON_SCHEDULE_BYTES, "description": "Five-field cron expression, @ macro, interval, or supported natural-language schedule"},
                "prompt": {"type": "string", "maxLength": MAX_CRON_PROMPT_BYTES},
                "platform": {"type": "string", "default": "cli", "maxLength": MAX_CRON_PLATFORM_BYTES},
                "target": {"type": "string", "maxLength": MAX_CRON_TARGET_BYTES},
                "enabled": {"type": "boolean", "default": true},
                "next_run_at": {"type": "string", "format": "date-time"},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_CRON_RUNS_LIMIT, "default": DEFAULT_CRON_RUNS_LIMIT, "description": "Run history rows returned by the runs action"}
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let action = action(&args)?;
        if ctx.delegation_depth > 0 && is_mutating_cron_action(action) {
            return Err(HermesError::Security(format!(
                "subagents cannot modify cron jobs with '{action}'"
            )));
        }
        match action {
            "list" => Self::list(ctx),
            "create" => Self::create(&args, ctx),
            "update" => Self::update(&args, ctx),
            "pause" => Self::pause(&args, ctx),
            "resume" => Self::resume(&args, ctx),
            "run" => self.run(&args, ctx).await,
            "runs" => Self::runs(&args, ctx),
            "delete" => Self::delete(&args, ctx),
            other => Err(unsupported_action("cronjob", other)),
        }
    }
}

/// Cron actions that mutate job state and are therefore blocked for subagents.
fn is_mutating_cron_action(action: &str) -> bool {
    matches!(
        action,
        "create" | "update" | "pause" | "resume" | "run" | "delete"
    )
}

/// Read and validate the required `id` argument for a cron job action.
fn required_cron_id(args: &Value) -> HermesResult<&str> {
    let raw = required_string(args, "id")?;
    validate_inline_text("cron", "id", raw, MAX_CRON_ID_BYTES)?;
    Ok(raw)
}

/// Load the session-owned cron job named by the `id` argument.
fn session_cron_job(args: &Value, ctx: &ToolContext) -> HermesResult<CronJobRecord> {
    let id = required_cron_id(args)?;
    ctx.store
        .get_cron_job(id)?
        .filter(|job| job.target.as_deref() == Some(ctx.session_id.as_str()))
        .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))
}

/// Load a previously validated job by id.
fn load_cron_job(id: &str, ctx: &ToolContext) -> HermesResult<CronJobRecord> {
    ctx.store
        .get_cron_job(id)?
        .ok_or_else(|| HermesError::NotFound(format!("cron job {id}")))
}

/// Parse the bounded `limit` argument for the `runs` action (`1..=50`).
fn cron_runs_limit(args: &Value) -> HermesResult<usize> {
    let limit = optional_usize(args, "limit", DEFAULT_CRON_RUNS_LIMIT, MAX_CRON_RUNS_LIMIT)?;
    if limit == 0 {
        return Err(HermesError::Validation(
            "'limit' must be between 1 and 50".to_owned(),
        ));
    }
    Ok(limit)
}

const MAX_CLARIFY_QUESTION_BYTES: usize = 4_096;
const MAX_CLARIFY_CONTEXT_BYTES: usize = 16_384;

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
                "question": {"type": "string", "maxLength": MAX_CLARIFY_QUESTION_BYTES},
                "options": {"type": "array", "maxItems": MAX_STRING_ARRAY_ITEMS, "items": {"type": "string", "maxLength": MAX_STRING_ARRAY_ITEM_BYTES}},
                "context": {"type": "string", "maxLength": MAX_CLARIFY_CONTEXT_BYTES}
            },
            "required": ["question"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        let raw_question = raw_required_string(&args, "question")?;
        validate_multiline_text(
            "clarify",
            "question",
            raw_question,
            MAX_CLARIFY_QUESTION_BYTES,
        )?;
        let question = raw_question.trim();
        let options = string_array(args.get("options"))?;
        let context = match raw_optional_string(&args, "context")? {
            Some(raw) => {
                validate_multiline_text("clarify", "context", raw, MAX_CLARIFY_CONTEXT_BYTES)?;
                let trimmed = raw.trim();
                (!trimmed.is_empty()).then_some(trimmed)
            }
            None => None,
        };
        json_output(json!({
            "type": "clarification",
            "question": question,
            "options": options,
            "context": context,
        }))
    }
}

#[derive(Debug, Clone, Copy)]
struct DelegateEntry {
    tick: u64,
    count: usize,
    last_touched_at: Instant,
}

#[derive(Debug, Default)]
struct DelegateTracker {
    tick: u64,
    sessions: HashMap<SessionId, DelegateEntry>,
}

impl DelegateTracker {
    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn oldest_matching(&self, predicate: impl Fn(&DelegateEntry) -> bool) -> Option<SessionId> {
        self.sessions
            .iter()
            .filter(|(_, entry)| predicate(entry))
            .min_by(|(left_id, left), (right_id, right)| {
                left.tick
                    .cmp(&right.tick)
                    .then_with(|| left_id.as_str().cmp(right_id.as_str()))
            })
            .map(|(id, _)| id.clone())
    }

    fn record_child(&mut self, root_session_id: &SessionId) -> HermesResult<()> {
        self.record_child_at(root_session_id, Instant::now())
    }

    fn record_child_at(&mut self, root_session_id: &SessionId, now: Instant) -> HermesResult<()> {
        self.record_children_at(root_session_id, 1, now)
    }

    fn record_children(&mut self, root_session_id: &SessionId, count: usize) -> HermesResult<()> {
        self.record_children_at(root_session_id, count, Instant::now())
    }

    fn record_children_at(
        &mut self,
        root_session_id: &SessionId,
        count: usize,
        now: Instant,
    ) -> HermesResult<()> {
        if count == 0 {
            return Err(HermesError::Validation(
                "delegation batch must contain at least one task".to_owned(),
            ));
        }
        if count > MAX_DELEGATE_CHILDREN_PER_SESSION {
            return Err(delegate_fanout_cap_error());
        }
        let current = self
            .sessions
            .get(root_session_id)
            .map_or(0, |entry| entry.count);
        if current.saturating_add(count) > MAX_DELEGATE_CHILDREN_PER_SESSION {
            return Err(delegate_fanout_cap_error());
        }
        let updated_count = current
            .checked_add(count)
            .ok_or_else(delegate_fanout_cap_error)?;
        if !self.sessions.contains_key(root_session_id)
            && self.sessions.len() >= MAX_DELEGATE_SESSIONS
        {
            let victim = self
                .oldest_matching(|entry| entry.count < MAX_DELEGATE_CHILDREN_PER_SESSION)
                .or_else(|| {
                    self.oldest_matching(|entry| {
                        now.saturating_duration_since(entry.last_touched_at) >= DELEGATE_CAPPED_TTL
                    })
                })
                .ok_or_else(|| {
                    HermesError::Validation(
                        "delegation session tracker capacity reached".to_owned(),
                    )
                })?;
            self.sessions.remove(&victim);
        }
        let touched = self.next_tick();
        let entry = self
            .sessions
            .entry(root_session_id.clone())
            .or_insert(DelegateEntry {
                tick: touched,
                count: 0,
                last_touched_at: now,
            });
        entry.tick = touched;
        entry.count = updated_count;
        entry.last_touched_at = now;
        Ok(())
    }
}

fn delegate_fanout_cap_error() -> HermesError {
    HermesError::Tool(format!(
        "delegation fan-out cap reached: maximum \
         {MAX_DELEGATE_CHILDREN_PER_SESSION} subtasks per session"
    ))
}

/// Delegate one task or a parallel batch to a configured subagent runner,
/// subject to depth and per-session fan-out caps.
#[derive(Debug, Clone)]
pub struct DelegateTaskTool {
    tracker: Arc<Mutex<DelegateTracker>>,
}

impl Default for DelegateTaskTool {
    fn default() -> Self {
        Self::new()
    }
}

impl DelegateTaskTool {
    /// Construct a delegation tool with bounded per-session fan-out tracking.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tracker: Arc::new(Mutex::new(DelegateTracker::default())),
        }
    }

    /// Discard tracked delegation fan-out state for `session_id`, returning
    /// `true` when an entry was removed.
    pub fn evict_session(&self, session_id: &SessionId) -> bool {
        self.tracker
            .lock()
            .is_ok_and(|mut tracker| tracker.sessions.remove(session_id).is_some())
    }

    async fn execute_batch(
        &self,
        args: &Value,
        ctx: &ToolContext,
        next_depth: usize,
    ) -> HermesResult<ToolResult> {
        let values = args.get("tasks").and_then(Value::as_array).ok_or_else(|| {
            HermesError::Validation("delegation 'tasks' must be an array".to_owned())
        })?;
        if values.is_empty() {
            return Err(HermesError::Validation(
                "delegation 'tasks' array must not be empty".to_owned(),
            ));
        }
        if values.len() > MAX_PARALLEL_DELEGATE_TASKS {
            return Err(HermesError::Validation(format!(
                "delegation 'tasks' exceeds maximum of {MAX_PARALLEL_DELEGATE_TASKS} parallel tasks"
            )));
        }
        let items = values
            .iter()
            .enumerate()
            .map(|(index, value)| parse_delegate_item(value, Some(index), next_depth))
            .collect::<HermesResult<Vec<_>>>()?;
        let root_session_id = resolve_root_session_id(&ctx.store, &ctx.session_id)?;
        self.tracker
            .lock()
            .map_err(|_| HermesError::Tool("delegation tracker mutex is poisoned".to_owned()))?
            .record_children(&root_session_id, items.len())?;
        let Some(runner) = ctx.subagent_runner.as_ref() else {
            let intents = items
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    let mut intent = json!({
                        "index": index,
                        "task": item.task,
                        "label": item.label,
                        "context": item.context_value.clone().unwrap_or(Value::Null),
                    });
                    if item.output_schema.is_some() {
                        intent["has_output_schema"] = Value::Bool(true);
                    }
                    intent
                })
                .collect::<Vec<_>>();
            return json_output(json!({
                "delegated": false,
                "depth": next_depth,
                "count": items.len(),
                "intents": intents,
                "guidance": concat!(
                    "No subagent runner is configured; an orchestrator may execute these ",
                    "intents at the indicated depth."
                )
            }));
        };
        let slots = run_delegate_batch(&items, runner).await?;
        delegate_batch_output(&items, slots, ctx, next_depth)
    }
}

#[async_trait]
impl Tool for DelegateTaskTool {
    fn name(&self) -> &str {
        "delegate_task"
    }

    fn description(&self) -> &str {
        "Delegate bounded subtasks serially or in parallel, or return structured intents."
    }

    fn toolset(&self) -> &str {
        "delegation"
    }

    fn parameters_schema(&self) -> Value {
        let bounded_label = |description| {
            json!({
                "type": "string",
                "maxLength": MAX_DELEGATE_LABEL_BYTES,
                "description": description
            })
        };
        let item = json!({
            "type": "object",
            "properties": {
                "task": {"type": "string", "maxLength": MAX_DELEGATE_TASK_BYTES},
                "context": {"description": "Optional JSON context for the subagent"},
                "role": bounded_label("Optional subagent role label"),
                "label": bounded_label("Optional alias for the subagent label"),
                "output_schema": {
                    "type": "object",
                    "description": concat!(
                        "Optional JSON Schema enforced against the delegated subagent's ",
                        "final response."
                    )
                }
            },
            "required": ["task"],
            "additionalProperties": false
        });
        let mut properties = item["properties"].clone();
        properties["tasks"] = json!({
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_PARALLEL_DELEGATE_TASKS,
            "items": item
        });
        json!({
            "type": "object",
            "properties": properties,
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let Some(obj) = args.as_object() else {
            return Err(HermesError::Validation(
                "delegation arguments must be a JSON object".to_owned(),
            ));
        };
        if obj.keys().any(|key| {
            !matches!(
                key.as_str(),
                "task" | "tasks" | "context" | "role" | "label" | "output_schema"
            )
        }) {
            return Err(HermesError::Validation(
                "unknown delegation argument".to_owned(),
            ));
        }
        let has_task = obj.get("task").is_some_and(|value| !value.is_null());
        let has_tasks = obj.get("tasks").is_some_and(|value| !value.is_null());
        if has_task && has_tasks {
            return Err(HermesError::Validation(
                "specify either 'task' or 'tasks', not both".to_owned(),
            ));
        }
        if !has_task && !has_tasks {
            return Err(HermesError::Validation(
                "missing required 'task' or 'tasks' field".to_owned(),
            ));
        }
        if has_tasks
            && (obj.contains_key("output_schema")
                || ["context", "role", "label"]
                    .iter()
                    .any(|key| obj.get(*key).is_some_and(|value| !value.is_null())))
        {
            return Err(HermesError::Validation(
                "top-level 'context', 'role', 'label', and 'output_schema' cannot be combined with 'tasks'"
                    .to_owned(),
            ));
        }
        if ctx.delegation_depth >= ctx.max_delegation_depth {
            return Err(HermesError::Tool(format!(
                "delegation depth cap reached: current {} maximum {}",
                ctx.delegation_depth, ctx.max_delegation_depth
            )));
        }
        let next_depth = ctx
            .delegation_depth
            .checked_add(1)
            .ok_or_else(|| HermesError::Tool("delegation depth overflow".to_owned()))?;
        if has_tasks {
            return self.execute_batch(&args, ctx, next_depth).await;
        }
        let item = parse_delegate_item(&args, None, next_depth)?;
        let root_session_id = resolve_root_session_id(&ctx.store, &ctx.session_id)?;
        self.tracker
            .lock()
            .map_err(|_| HermesError::Tool("delegation tracker mutex is poisoned".to_owned()))?
            .record_child(&root_session_id)?;
        if let Some(runner) = ctx.subagent_runner.as_ref() {
            let result = runner(
                item.prompt(),
                item.label.clone(),
                item.output_schema.clone(),
            )
            .await?;
            let (result, structured_output) = delegate_result_payload(
                &result,
                item.output_schema.is_some(),
                ctx.secrets.as_ref(),
            )?;
            let mut output = json!({
                "delegated": true,
                "task": item.task,
                "label": item.label,
                "depth": next_depth,
                "result": result,
            });
            if let Some(structured_output) = structured_output {
                output["structured_output"] = structured_output;
            }
            return json_output(output);
        }
        let mut intent = json!({
            "task": item.task,
            "label": item.label,
            "context": item.context_value.unwrap_or(Value::Null),
        });
        if item.output_schema.is_some() {
            intent["has_output_schema"] = Value::Bool(true);
        }
        json_output(json!({
            "delegated": false,
            "depth": next_depth,
            "intent": intent,
            "guidance": concat!(
                "No subagent runner is configured; an orchestrator may execute this ",
                "intent at the indicated depth."
            )
        }))
    }
}

struct ParsedDelegateItem {
    task: String,
    label: String,
    context_value: Option<Value>,
    context_json: Option<String>,
    output_schema: Option<Arc<Value>>,
}

impl ParsedDelegateItem {
    fn prompt(&self) -> String {
        match self.context_json.as_ref() {
            Some(context) => format!(
                "{}\n\n<delegation_context>\n{context}\n</delegation_context>",
                self.task
            ),
            None => self.task.clone(),
        }
    }
}

fn optional_delegate_label(value: &Value, key: &str) -> HermesResult<Option<String>> {
    let Some(raw) = raw_optional_string(value, key)? else {
        return Ok(None);
    };
    validate_inline_text("delegation", key, raw, MAX_DELEGATE_LABEL_BYTES)?;
    Ok(Some(raw.trim().to_owned()))
}

fn parse_delegate_output_schema(value: &Value) -> HermesResult<Option<Arc<Value>>> {
    let Some(schema) = value.get("output_schema") else {
        return Ok(None);
    };
    if !schema.is_object() {
        return Err(HermesError::Validation(
            "delegate_task 'output_schema' must be a JSON object".to_owned(),
        ));
    }
    validate_subagent_schema_definition(schema)?;
    Ok(Some(Arc::new(schema.clone())))
}

fn parse_delegate_item(
    value: &Value,
    index: Option<usize>,
    next_depth: usize,
) -> HermesResult<ParsedDelegateItem> {
    let object = value.as_object().ok_or_else(|| {
        HermesError::Validation("delegation task items must be JSON objects".to_owned())
    })?;
    if index.is_some()
        && object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "task" | "context" | "role" | "label" | "output_schema"
            )
        })
    {
        return Err(HermesError::Validation(
            "unknown delegation task field".to_owned(),
        ));
    }
    let raw_task = raw_required_string(value, "task")?;
    validate_multiline_text("delegation", "task", raw_task, MAX_DELEGATE_TASK_BYTES)?;
    let role = optional_delegate_label(value, "role")?;
    let label_override = optional_delegate_label(value, "label")?;
    let output_schema = parse_delegate_output_schema(value)?;
    let context_value = value
        .get("context")
        .filter(|value| !value.is_null())
        .cloned();
    let context_json = match context_value.as_ref() {
        Some(value) => {
            let compact = crate::bounded_compact_json(
                value,
                MAX_DELEGATE_CONTEXT_BYTES,
                "delegation context",
            )
            .map_err(|error| HermesError::Validation(error.to_string()))?;
            Some(escape_delegation_context_json(&compact)?)
        }
        None => None,
    };
    let label = role.or(label_override).unwrap_or_else(|| {
        index.map_or_else(
            || format!("subagent-d{next_depth}"),
            |index| format!("subagent-d{next_depth}-{}", index + 1),
        )
    });
    Ok(ParsedDelegateItem {
        task: raw_task.trim().to_owned(),
        label,
        context_value,
        context_json,
        output_schema,
    })
}

async fn run_delegate_batch(
    items: &[ParsedDelegateItem],
    runner: &crate::trait_def::SubagentCallback,
) -> HermesResult<Vec<Option<HermesResult<String>>>> {
    let mut tasks = JoinSet::new();
    let mut task_indices = HashMap::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let runner = Arc::clone(runner);
        let prompt = item.prompt();
        let label = item.label.clone();
        let output_schema = item.output_schema.clone();
        let abort_handle =
            tasks.spawn(async move { (index, runner(prompt, label, output_schema).await) });
        task_indices.insert(abort_handle.id(), index);
    }
    let mut slots: Vec<Option<HermesResult<String>>> = (0..items.len()).map(|_| None).collect();
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((_, Err(HermesError::Cancelled(reason)))) => {
                // Dropping `tasks` aborts all remaining sibling subagent tasks.
                return Err(HermesError::Cancelled(reason));
            }
            Ok((index, outcome)) => {
                if let Some(slot) = slots.get_mut(index) {
                    *slot = Some(outcome);
                }
            }
            Err(join_error) if join_error.is_cancelled() => {
                return Err(HermesError::Cancelled(
                    "delegated subagent task cancelled".to_owned(),
                ));
            }
            Err(join_error) => {
                if let Some(slot) = task_indices
                    .remove(&join_error.id())
                    .and_then(|index| slots.get_mut(index))
                {
                    *slot = Some(Err(HermesError::Tool(
                        "delegated subagent task panicked".to_owned(),
                    )));
                }
            }
        }
    }
    Ok(slots)
}

fn delegate_batch_output(
    items: &[ParsedDelegateItem],
    slots: Vec<Option<HermesResult<String>>>,
    ctx: &ToolContext,
    next_depth: usize,
) -> HermesResult<ToolResult> {
    let mut results = Vec::with_capacity(items.len());
    let mut succeeded = 0_usize;
    for (index, (item, outcome)) in items.iter().zip(slots).enumerate() {
        let (ok, payload_key, payload, structured_output) = match outcome {
            Some(Ok(output)) => match delegate_result_payload(
                &output,
                item.output_schema.is_some(),
                ctx.secrets.as_ref(),
            ) {
                Ok((redacted, structured_output)) => {
                    (true, "result", json!(redacted), structured_output)
                }
                Err(error) => (false, "error", json!(error.to_string()), None),
            },
            Some(Err(HermesError::Cancelled(reason))) => {
                return Err(HermesError::Cancelled(reason));
            }
            Some(Err(error)) => {
                let redacted =
                    Redactor::redact_text(&error.to_string(), Some(ctx.secrets.as_ref()));
                (false, "error", json!(redacted), None)
            }
            None => (
                false,
                "error",
                json!("delegated subagent did not report a result"),
                None,
            ),
        };
        succeeded += usize::from(ok);
        let mut result = json!({
            "index": index, "task": item.task, "label": item.label,
            "ok": ok, (payload_key): payload
        });
        if let Some(structured_output) = structured_output {
            result["structured_output"] = structured_output;
        }
        results.push(result);
    }
    json_output(json!({
        "delegated": true,
        "depth": next_depth,
        "count": items.len(),
        "succeeded": succeeded,
        "failed": items.len().saturating_sub(succeeded),
        "results": results,
    }))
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

fn raw_required_any_string<'a>(args: &'a Value, keys: &[&str]) -> HermesResult<&'a str> {
    for key in keys {
        if let Some(value) = args.get(*key)
            && !value.is_null()
        {
            let text = value.as_str().ok_or_else(|| {
                HermesError::Validation(format!("'{key}' must be a non-empty string"))
            })?;
            if text.trim().is_empty() {
                return Err(HermesError::Validation(format!(
                    "'{key}' must be a non-empty string"
                )));
            }
            return Ok(text);
        }
    }
    Err(HermesError::Validation(format!(
        "'{}' must be a non-empty string",
        keys[0]
    )))
}

fn raw_optional_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.as_str())),
        Some(_) => Err(HermesError::Validation(format!("'{key}' must be a string"))),
    }
}

fn optional_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    Ok(raw_optional_string(args, key)?
        .map(str::trim)
        .filter(|value| !value.is_empty()))
}

fn optional_bool(args: &Value, key: &str, default: bool) -> HermesResult<bool> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be a boolean"
        ))),
    }
}

fn optional_usize(args: &Value, key: &str, default: usize, max: usize) -> HermesResult<usize> {
    let raw = match args.get(key) {
        None | Some(Value::Null) => return Ok(default),
        Some(value) => value.as_u64().ok_or_else(|| {
            HermesError::Validation(format!("'{key}' must be a non-negative integer"))
        })?,
    };
    let parsed = usize::try_from(raw)
        .map_err(|_| HermesError::Validation(format!("'{key}' is too large")))?;
    if parsed > max {
        return Err(HermesError::Validation(format!(
            "'{key}' must not exceed {max}"
        )));
    }
    Ok(parsed)
}

fn validated_search_query(args: &Value) -> HermesResult<&str> {
    let raw = raw_required_string(args, "query")?;
    validate_inline_text("search", "query", raw, MAX_SEARCH_QUERY_BYTES)?;
    Ok(raw.trim())
}

fn validate_memory_key(key: &str) -> HermesResult<()> {
    validate_inline_text("memory", "key", key, MAX_MEMORY_KEY_BYTES)
}

fn validate_memory_content(content: &str) -> HermesResult<()> {
    validate_multiline_text("memory", "content", content, MAX_MEMORY_CONTENT_BYTES)
}

fn validate_multiline_text(
    domain: &str,
    field: &str,
    value: &str,
    max_bytes: usize,
) -> HermesResult<()> {
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not exceed {max_bytes} bytes"
        )));
    }
    if value.chars().any(|character| {
        (character.is_control() && character != '\n' && character != '\t')
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(format!(
            "{domain} {field} contains a forbidden control or line-break character"
        )));
    }
    Ok(())
}

fn validated_memory_tags(value: Option<&Value>) -> HermesResult<Vec<String>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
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
        validate_inline_text("memory", "tag", raw, MAX_MEMORY_TAG_BYTES)?;
        tags.push(raw.trim().to_owned());
    }
    Ok(tags)
}

fn validate_inline_text(
    domain: &str,
    field: &str,
    value: &str,
    max_bytes: usize,
) -> HermesResult<()> {
    if value.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not be empty"
        )));
    }
    if value.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "{domain} {field} must not exceed {max_bytes} bytes"
        )));
    }
    if value.chars().any(|character| {
        character.is_control()
            || is_unicode_line_break(character)
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(format!(
            "{domain} {field} contains a forbidden control or line-break character"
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
    optional_string(args, "scope")?
        .map(|raw| {
            MemoryScope::parse(raw)
                .ok_or_else(|| HermesError::Validation(format!("unsupported memory scope '{raw}'")))
        })
        .transpose()
}

fn search_limit(args: &Value) -> HermesResult<usize> {
    optional_usize(args, "limit", DEFAULT_SEARCH_LIMIT, MAX_SEARCH_LIMIT)
}

fn string_array(value: Option<&Value>) -> HermesResult<Vec<String>> {
    let Some(value) = value.filter(|value| !value.is_null()) else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("expected an array of non-empty strings".to_owned())
    })?;
    if values.len() > MAX_STRING_ARRAY_ITEMS {
        return Err(HermesError::Validation(format!(
            "string array must not contain more than {MAX_STRING_ARRAY_ITEMS} entries"
        )));
    }
    values
        .iter()
        .map(|value| {
            let raw = value.as_str().ok_or_else(|| {
                HermesError::Validation(
                    "expected every array item to be a non-empty string".to_owned(),
                )
            })?;
            validate_inline_text("tool", "option", raw, MAX_STRING_ARRAY_ITEM_BYTES)?;
            Ok(raw.trim().to_owned())
        })
        .collect()
}

fn bounded_skill_body(body: &str) -> (&str, bool) {
    if body.len() > MAX_SKILL_VIEW_BYTES {
        (truncate_to_char_boundary(body, MAX_SKILL_VIEW_BYTES), true)
    } else {
        (body, false)
    }
}

fn resolve_root_session_id(
    store: &hermes_storage::StateStore,
    session_id: &SessionId,
) -> HermesResult<SessionId> {
    let mut current = session_id.clone();
    let mut visited = HashSet::new();
    visited.insert(current.as_str().to_owned());
    for _ in 0..MAX_PARENT_WALK_HOPS {
        let Some(meta) = store.get_session(&current)? else {
            return Ok(current);
        };
        let Some(parent) = meta.parent_session_id else {
            return Ok(current);
        };
        if !visited.insert(parent.as_str().to_owned()) {
            return Err(HermesError::Validation(
                "delegation session lineage contains a cycle".to_owned(),
            ));
        }
        current = parent;
    }
    if store
        .get_session(&current)?
        .is_some_and(|meta| meta.parent_session_id.is_some())
    {
        return Err(HermesError::Validation(format!(
            "delegation session lineage exceeds {MAX_PARENT_WALK_HOPS} hops"
        )));
    }
    Ok(current)
}

fn escape_delegation_context_json(compact_json: &str) -> HermesResult<String> {
    let mut escaped = String::with_capacity(compact_json.len().min(MAX_DELEGATE_CONTEXT_BYTES));
    let mut utf16 = [0_u16; 2];
    for character in compact_json.chars() {
        if character == '<' {
            if escaped.len().saturating_add(6) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            escaped.push_str("\\u003c");
        } else if is_dangerous_invisible(character) || is_unicode_line_break(character) {
            let encoded = character.encode_utf16(&mut utf16);
            if escaped.len().saturating_add(encoded.len() * 6) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            for unit in encoded {
                let _ = write!(escaped, "\\u{unit:04x}");
            }
        } else {
            if escaped.len().saturating_add(character.len_utf8()) > MAX_DELEGATE_CONTEXT_BYTES {
                return Err(HermesError::Validation(format!(
                    "delegation context exceeds the {MAX_DELEGATE_CONTEXT_BYTES}-byte limit after escaping"
                )));
            }
            escaped.push(character);
        }
    }
    Ok(escaped)
}

fn truncate_to_char_boundary(value: &str, max_bytes: usize) -> &str {
    if value.len() <= max_bytes {
        return value;
    }
    let mut end = max_bytes;
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

fn unsupported_action(tool: &str, action: &str) -> HermesError {
    HermesError::Validation(format!("unsupported {tool} action '{action}'"))
}

/// Parse and key-redact structured delegation output before serializing its result string.
fn delegate_result_payload(
    output: &str,
    output_schema_requested: bool,
    secrets: &hermes_core::SecretScope,
) -> HermesResult<(String, Option<Value>)> {
    if !output_schema_requested {
        return Ok((Redactor::redact_text(output, Some(secrets)), None));
    }
    let mut structured = serde_json::from_str::<Value>(output).map_err(|_| {
        HermesError::Tool(
            "delegate_task runner returned non-JSON output while an output_schema was requested"
                .to_owned(),
        )
    })?;
    crate::registry::redact_json_value(&mut structured, Some(secrets));
    let redacted = serde_json::to_string(&structured).map_err(|_| {
        HermesError::Tool("delegate_task structured output could not be serialized".to_owned())
    })?;
    Ok((redacted, Some(structured)))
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod delegate_tracker_tests {
    use super::*;

    #[test]
    fn expired_capped_entry_is_evicted_only_after_ttl() {
        let mut tracker = DelegateTracker::default();
        let start = Instant::now();
        let second_wave = start + Duration::from_secs(60);

        // Cap session 0 at `start` and sessions 1..256 at `start + 60s`.
        let s0 = SessionId("root-0".to_owned());
        for _ in 0..MAX_DELEGATE_CHILDREN_PER_SESSION {
            tracker.record_child_at(&s0, start).unwrap();
        }
        for i in 1..MAX_DELEGATE_SESSIONS {
            let sid = SessionId(format!("root-{i}"));
            for _ in 0..MAX_DELEGATE_CHILDREN_PER_SESSION {
                tracker.record_child_at(&sid, second_wave).unwrap();
            }
        }

        // Just before 24h TTL expires, all 256 capped entries remain protected.
        let before_expiry = start + DELEGATE_CAPPED_TTL.saturating_sub(Duration::from_secs(1));
        let newcomer = SessionId("root-256".to_owned());
        assert!(matches!(
            tracker.record_child_at(&newcomer, before_expiry),
            Err(HermesError::Validation(_))
        ));
        assert!(tracker.sessions.contains_key(&s0));

        // A rejected retry from s0 does not extend its TTL.
        assert!(tracker.record_child_at(&s0, before_expiry).is_err());

        // At 24h TTL for s0 (while root-1..255 are still unexpired), s0 is evicted
        // for newcomer, and a second newcomer is rejected.
        let at_expiry = start + DELEGATE_CAPPED_TTL;
        tracker.record_child_at(&newcomer, at_expiry).unwrap();
        assert!(!tracker.sessions.contains_key(&s0));
        assert!(tracker.sessions.contains_key(&newcomer));
        assert!(matches!(
            tracker.record_child_at(&SessionId("root-1".to_owned()), at_expiry),
            Err(HermesError::Tool(_))
        ));
        assert_eq!(tracker.sessions.len(), MAX_DELEGATE_SESSIONS);
        // Cap newcomer too so all 256 are again unexpired capped entries.
        for _ in 1..MAX_DELEGATE_CHILDREN_PER_SESSION {
            tracker.record_child_at(&newcomer, at_expiry).unwrap();
        }
        assert!(matches!(
            tracker.record_child_at(&SessionId("root-257".to_owned()), at_expiry),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn batch_reservation_is_atomic_at_caps() {
        let mut tracker = DelegateTracker::default();
        let now = Instant::now();
        let root = SessionId("root-0".to_owned());
        tracker.record_children_at(&root, 14, now).unwrap();
        for index in 1..MAX_DELEGATE_SESSIONS {
            let session = SessionId(format!("root-{index}"));
            tracker.record_children_at(&session, 1, now).unwrap();
        }
        let oldest = SessionId("root-1".to_owned());
        let tick = tracker.tick;

        assert!(tracker.record_children_at(&root, 3, now).is_err());
        assert!(tracker.record_children_at(&root, 0, now).is_err());
        assert_eq!(
            tracker.sessions.get(&root).map(|entry| entry.count),
            Some(14)
        );
        let newcomer = SessionId("newcomer".to_owned());
        assert!(tracker.record_children_at(&newcomer, 17, now).is_err());
        assert_eq!(tracker.sessions.len(), MAX_DELEGATE_SESSIONS);
        assert!(tracker.sessions.contains_key(&oldest));
        assert!(!tracker.sessions.contains_key(&newcomer));
        assert_eq!(tracker.tick, tick);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod state_tool_security_tests {
    use std::path::Path;
    use std::sync::Arc;

    use super::*;

    fn test_context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    async fn delegated(tool: &DelegateTaskTool, args: Value, ctx: &ToolContext) -> Value {
        tool.execute(args, ctx).await.unwrap().metadata
    }

    #[tokio::test]
    async fn subagents_cannot_mutate_memory_or_cron_jobs() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.delegation_depth = 1;

        let memory = MemoryTool::new();
        for action_name in ["upsert", "delete"] {
            let error = memory
                .execute(json!({"action": action_name}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
            assert!(error.to_string().contains(action_name));
        }
        let memories = memory
            .execute(json!({"action": "list"}), &ctx)
            .await
            .unwrap();
        assert_eq!(memories.metadata["action"], "list");

        let cron = CronTool::new();
        for action_name in ["create", "delete"] {
            let error = cron
                .execute(json!({"action": action_name}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
            assert!(error.to_string().contains(action_name));
        }
        let jobs = cron.execute(json!({"action": "list"}), &ctx).await.unwrap();
        assert_eq!(jobs.metadata["action"], "list");
    }

    #[tokio::test]
    async fn clarify_rejects_oversized_and_control_character_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = ClarifyTool::new();

        for args in [
            json!({"question": "q".repeat(MAX_CLARIFY_QUESTION_BYTES + 1)}),
            json!({
                "question": "q?",
                "context": "c".repeat(MAX_CLARIFY_CONTEXT_BYTES + 1)
            }),
            json!({"question": "bad\0question"}),
        ] {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{args}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn delegate_batch_rejects_invalid_input_without_reserving_slots() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let schema = tool.parameters_schema();
        assert_eq!(
            schema["properties"]["tasks"]["maxItems"],
            MAX_PARALLEL_DELEGATE_TASKS
        );
        assert!(schema.get("required").is_none());
        let too_many = (0..9)
            .map(|index| json!({"task": format!("task-{index}")}))
            .collect::<Vec<_>>();
        let invalid = [
            json!({"task": "one", "tasks": [{"task": "two"}]}),
            json!({}),
            json!([]),
            json!({"tasks": []}),
            json!({"tasks": {}}),
            json!({"tasks": too_many}),
            json!({"tasks": ["not an object"]}),
            json!({"tasks": [{"task": "ok", "unknown": true}]}),
            json!({"tasks": [{"task": "ok"}, {"task": "bad", "role": 1}]}),
            json!({"tasks": [{"task": "ok"}], "role": "reviewer"}),
            json!({"tasks": [{"task": "ok"}], "label": "custom"}),
            json!({"tasks": [{"task": "ok"}], "context": {"file": "a.rs"}}),
            json!({"tasks": [{"task": "ok"}], "unknown": true}),
        ];
        for args in invalid {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{args}: {error}"
            );
        }
        assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
    }

    #[tokio::test]
    async fn delegate_batch_runs_in_parallel_and_restores_result_order() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.subagent_runner = Some(Arc::new(|prompt, label, _schema| {
            Box::pin(async move {
                let delay = if prompt == "first" { 30 } else { 0 };
                tokio::time::sleep(Duration::from_millis(delay)).await;
                if prompt == "third" {
                    return Err(HermesError::Tool("boom sk-secret-token-12345".to_owned()));
                }
                Ok(format!("done-{label}"))
            })
        }));
        let tool = DelegateTaskTool::new();
        let args = json!({"tasks": [
            {"task": "first"},
            {"task": "second", "label": "custom"},
            {"task": "third"}
        ]});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(value["delegated"], true);
        assert_eq!(value["count"], 3);
        assert_eq!(value["succeeded"], 2);
        assert_eq!(value["failed"], 1);
        let results = value["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        for (index, result) in results.iter().enumerate() {
            assert_eq!(result["index"], index);
        }
        assert_eq!(results[0]["label"], "subagent-d1-1");
        assert_eq!(results[1]["label"], "custom");
        assert_eq!(results[2]["label"], "subagent-d1-3");
        assert_eq!(results[2]["ok"], false);
        let error = results[2]["error"].as_str().unwrap();
        assert!(!error.contains("sk-secret-token-12345"), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
    }

    #[tokio::test]
    async fn delegate_batch_without_runner_returns_ordered_intents() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let args = json!({"tasks": [
            {"task": "first", "context": {"file": "a.rs"}},
            {"task": "second"}
        ]});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(value["delegated"], false);
        assert_eq!(value["count"], 2);
        assert_eq!(
            value["intents"],
            json!([
                {
                    "index": 0, "task": "first", "label": "subagent-d1-1",
                    "context": {"file": "a.rs"}
                },
                {"index": 1, "task": "second", "label": "subagent-d1-2", "context": null}
            ])
        );
    }

    #[tokio::test]
    async fn delegate_single_task_preserves_legacy_json_shapes() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let args = json!({"task": "Inspect code", "context": {"file": "lib.rs"}});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(
            value,
            json!({
                "delegated": false,
                "depth": 1,
                "intent": {
                    "task": "Inspect code",
                    "label": "subagent-d1",
                    "context": {"file": "lib.rs"}
                },
                "guidance": concat!(
                    "No subagent runner is configured; an orchestrator may execute this ",
                    "intent at the indicated depth."
                )
            })
        );
        ctx.subagent_runner = Some(Arc::new(|_prompt, _label, _schema| {
            Box::pin(async { Ok("done".to_owned()) })
        }));
        let args = json!({"task": "Run checks", "role": "reviewer"});
        let value = delegated(&tool, args, &ctx).await;
        assert_eq!(
            value,
            json!({
                "delegated": true,
                "task": "Run checks",
                "label": "reviewer",
                "depth": 1,
                "result": "done"
            })
        );
    }

    #[tokio::test]
    async fn delegate_single_task_forwards_output_schema() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let parameters = tool.parameters_schema();
        assert_eq!(parameters["properties"]["output_schema"]["type"], "object");
        assert_eq!(
            parameters["properties"]["tasks"]["items"]["properties"]["output_schema"]["type"],
            "object"
        );

        let schema = json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        });
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        ctx.subagent_runner = Some(Arc::new(move |_prompt, _label, output_schema| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                sink.lock().unwrap().push(output_schema);
                Ok(r#"{"answer":"done"}"#.to_owned())
            })
        }));
        let value = delegated(
            &tool,
            json!({"task": "structured", "output_schema": schema.clone()}),
            &ctx,
        )
        .await;
        assert_eq!(value["result"], r#"{"answer":"done"}"#);
        assert_eq!(value["structured_output"]["answer"], "done");
        let forwarded = captured.lock().unwrap();
        assert_eq!(forwarded.len(), 1);
        assert_eq!(forwarded[0].as_deref(), Some(&schema));
    }

    #[tokio::test]
    async fn delegate_batch_forwards_each_output_schema() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let schema = json!({"type": "object", "required": ["id"]});
        let captured = Arc::new(Mutex::new(Vec::<(String, Option<Arc<Value>>)>::new()));
        let sink = Arc::clone(&captured);
        ctx.subagent_runner = Some(Arc::new(move |prompt, _label, output_schema| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                let output_schema_requested = output_schema.is_some();
                sink.lock().unwrap().push((prompt, output_schema));
                if output_schema_requested {
                    Ok(r#"{"id":"done"}"#.to_owned())
                } else {
                    Ok("done".to_owned())
                }
            })
        }));
        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [
                {"task": "with-schema", "output_schema": schema.clone()},
                {"task": "without-schema"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 2);
        let expected = [
            ("with-schema".to_owned(), Some(Arc::new(schema))),
            ("without-schema".to_owned(), None),
        ];
        let mut forwarded = captured.lock().unwrap();
        forwarded.sort_by(|left, right| left.0.cmp(&right.0));
        assert_eq!(forwarded.as_slice(), expected.as_slice());
    }

    #[tokio::test]
    async fn delegate_schema_requested_non_json_runner_output_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        ctx.subagent_runner = Some(Arc::new(|_prompt, _label, _schema| {
            Box::pin(async { Ok("done".to_owned()) })
        }));
        let schema = json!({"type": "object"});
        let error = DelegateTaskTool::new()
            .execute(json!({"task": "single", "output_schema": schema}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(
                error,
                HermesError::Tool(ref message)
                    if message == "delegate_task runner returned non-JSON output while an output_schema was requested"
            ),
            "{error}"
        );

        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [
                {"task": "structured", "output_schema": {"type": "object"}},
                {"task": "plain"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 1);
        assert_eq!(value["failed"], 1);
        assert_eq!(value["results"][0]["ok"], false);
        assert_eq!(value["results"][1]["ok"], true);
        assert!(
            value["results"][0]["error"]
                .as_str()
                .unwrap()
                .contains("non-JSON output")
        );
        assert!(value["results"][0].get("structured_output").is_none());
    }

    #[tokio::test]
    async fn delegate_model_output_is_key_redacted_valid_json() {
        let directory = tempfile::tempdir().unwrap();
        let schema = json!({
            "type": "object",
            "properties": {"secret": {"type": "string"}},
            "required": ["secret"]
        });
        for secret in ["abc", "[REDACTED]"] {
            let mut ctx = test_context(directory.path());
            let response = json!({"secret": secret}).to_string();
            ctx.subagent_runner = Some(Arc::new(move |_prompt, _label, _schema| {
                let response = response.clone();
                Box::pin(async move { Ok(response) })
            }));
            let mut registry = crate::registry::ToolRegistry::new();
            registry.register(Arc::new(DelegateTaskTool::new()));
            let result = registry
                .execute(
                    "delegate_task",
                    json!({"task": "structured", "output_schema": schema.clone()}),
                    &ctx,
                )
                .await
                .unwrap();
            let parsed: Value = serde_json::from_str(&result.output).unwrap();
            assert_eq!(parsed["structured_output"]["secret"], "[REDACTED]");
            assert!(!result.output.contains("abc"), "{}", result.output);
            assert_eq!(parsed, result.metadata);
        }
    }

    #[tokio::test]
    async fn delegate_rejects_invalid_output_schemas_upfront() {
        let directory = tempfile::tempdir().unwrap();
        let mut ctx = test_context(directory.path());
        let calls = Arc::new(Mutex::new(0_usize));
        let sink = Arc::clone(&calls);
        ctx.subagent_runner = Some(Arc::new(move |_, _, _| {
            let sink = Arc::clone(&sink);
            Box::pin(async move {
                *sink.lock().unwrap() += 1;
                Ok("unused".to_owned())
            })
        }));
        let tool = DelegateTaskTool::new();

        for invalid_schema in [
            Value::Null,
            json!(true),
            json!("string"),
            json!(123),
            json!([]),
        ] {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema.clone()}),
                json!({"tasks": [{"task": "bad", "output_schema": invalid_schema}]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert_eq!(
                    error.to_string(),
                    "validation error: delegate_task 'output_schema' must be a JSON object"
                );
            }
        }

        let oversized_bytes = json!({
            "type": "object",
            "properties": (0..32)
                .map(|index| (
                    format!("field-{index}"),
                    json!({
                        "type": "string",
                        "description": "x".repeat(hermes_core::MAX_OUTPUT_SCHEMA_STRING_BYTES)
                    })
                ))
                .collect::<serde_json::Map<_, _>>()
        });
        let mut deep_schema = json!({"type": "null"});
        for _ in 0..=hermes_core::MAX_OUTPUT_SCHEMA_DEPTH {
            deep_schema = json!({"type": "array", "items": deep_schema});
        }
        let invalid_schemas = [
            json!({"oneOf": [{"type": "string"}]}),
            json!({"description": "s".repeat(hermes_core::MAX_OUTPUT_SCHEMA_STRING_BYTES + 1)}),
            json!({"properties": {
                ("k".repeat(hermes_core::MAX_OUTPUT_SCHEMA_KEY_BYTES + 1)): {"type": "string"}
            }}),
            oversized_bytes.clone(),
            deep_schema,
            json!({"enum": [vec![Value::Null; hermes_core::MAX_OUTPUT_SCHEMA_NODES]]}),
        ];
        for invalid_schema in &invalid_schemas {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema}),
                json!({"tasks": [{"task": "bad", "output_schema": invalid_schema}]}),
                json!({"tasks": [
                    {"task": "valid sibling must not run"},
                    {"task": "bad", "output_schema": invalid_schema}
                ]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert!(matches!(error, HermesError::Validation(_)), "{error}");
                assert_eq!(*calls.lock().unwrap(), 0);
                assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
            }
        }

        ctx.subagent_runner = None;
        for invalid_schema in &invalid_schemas {
            for args in [
                json!({"task": "bad", "output_schema": invalid_schema}),
                json!({"tasks": [
                    {"task": "valid sibling"},
                    {"task": "bad", "output_schema": invalid_schema}
                ]}),
            ] {
                let error = tool.execute(args, &ctx).await.unwrap_err();
                assert!(matches!(error, HermesError::Validation(_)), "{error}");
                assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
            }
        }

        let error = tool
            .execute(
                json!({"tasks": [{"task": "ok"}], "output_schema": {"type": "object"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("cannot be combined with 'tasks'")
        );
        assert_eq!(*calls.lock().unwrap(), 0);
        assert_eq!(tool.tracker.lock().unwrap().sessions.len(), 0);
    }

    #[tokio::test]
    async fn delegate_without_runner_marks_only_schema_intents() {
        let directory = tempfile::tempdir().unwrap();
        let ctx = test_context(directory.path());
        let tool = DelegateTaskTool::new();
        let single = delegated(
            &tool,
            json!({"task": "single", "output_schema": {"type": "object"}}),
            &ctx,
        )
        .await;
        assert_eq!(
            single["intent"],
            json!({
                "task": "single",
                "label": "subagent-d1",
                "context": null,
                "has_output_schema": true
            })
        );

        let batch = delegated(
            &tool,
            json!({"tasks": [
                {"task": "first", "output_schema": {"type": "object"}},
                {"task": "second"}
            ]}),
            &ctx,
        )
        .await;
        assert_eq!(
            batch["intents"],
            json!([
                {
                    "index": 0,
                    "task": "first",
                    "label": "subagent-d1-1",
                    "context": null,
                    "has_output_schema": true
                },
                {
                    "index": 1,
                    "task": "second",
                    "label": "subagent-d1-2",
                    "context": null
                }
            ])
        );
    }

    #[tokio::test]
    async fn delegate_batch_propagates_cancellation_isolates_panics_and_checks_edges() {
        const QUOTED_SECRET: &str = "opaque\"batch\"secret-1234";

        let directory = tempfile::tempdir().unwrap();
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets.set("DELEGATE_QUOTED", QUOTED_SECRET).unwrap();
        let mut ctx = test_context(directory.path());
        ctx.secrets = Arc::new(secrets);

        // Unknown top-level and item keys return static errors without echoing key names.
        let bad_arg = DelegateTaskTool::new()
            .execute(json!({"task": "ok", "secret_key_name": 1}), &ctx)
            .await
            .unwrap_err();
        assert_eq!(
            bad_arg.to_string(),
            "validation error: unknown delegation argument"
        );
        let bad_field = DelegateTaskTool::new()
            .execute(
                json!({"tasks": [{"task": "ok", "secret_field_name": 1}]}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert_eq!(
            bad_field.to_string(),
            "validation error: unknown delegation task field"
        );

        // Explicit `null` sibling fields: `{"task": null, "tasks": [...]}` succeeds; both null fails.
        let tool = DelegateTaskTool::new();
        let with_null = delegated(
            &tool,
            json!({"task": null, "tasks": [{"task": "ok"}]}),
            &ctx,
        )
        .await;
        assert_eq!(with_null["delegated"], false);
        assert_eq!(with_null["count"], 1);
        let both_null = tool
            .execute(json!({"task": null, "tasks": null}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(both_null, HermesError::Validation(_)));

        // Depth-cap rejection on a batch does not reserve tracker slots.
        let depth_tool = DelegateTaskTool::new();
        let mut deep_ctx = test_context(directory.path());
        deep_ctx.delegation_depth = deep_ctx.max_delegation_depth;
        let depth_err = depth_tool
            .execute(json!({"tasks": [{"task": "a"}, {"task": "b"}]}), &deep_ctx)
            .await
            .unwrap_err();
        assert!(matches!(depth_err, HermesError::Tool(_)));
        assert_eq!(depth_tool.tracker.lock().unwrap().sessions.len(), 0);

        // Cancellation in one slot returns `Err(Cancelled)` promptly without waiting on slow sibling.
        ctx.subagent_runner = Some(Arc::new(|prompt, _label, _schema| {
            Box::pin(async move {
                if prompt == "cancel" {
                    return Err(HermesError::Cancelled("parent stopped".to_owned()));
                }
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok("late".to_owned())
            })
        }));
        let cancelled = tokio::time::timeout(
            Duration::from_secs(2),
            DelegateTaskTool::new().execute(
                json!({"tasks": [{"task": "slow"}, {"task": "cancel"}]}),
                &ctx,
            ),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(cancelled, HermesError::Cancelled(ref reason) if reason == "parent stopped"),
            "{cancelled:?}"
        );

        // Panicking slot 1 maps to index 1 while slots 0 and 2 succeed; `Ok` output is redacted pre-JSON.
        ctx.subagent_runner = Some(Arc::new(|prompt, label, _schema| {
            Box::pin(async move {
                assert_ne!(prompt, "panic", "scripted subagent panic");
                if prompt == "zero" {
                    return Ok(format!("leaked {QUOTED_SECRET} here"));
                }
                Ok(format!("ok-{label}"))
            })
        }));
        let value = delegated(
            &DelegateTaskTool::new(),
            json!({"tasks": [{"task": "zero"}, {"task": "panic"}, {"task": "two"}]}),
            &ctx,
        )
        .await;
        assert_eq!(value["succeeded"], 2);
        assert_eq!(value["failed"], 1);
        let results = value["results"].as_array().unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0]["index"], 0);
        assert_eq!(results[0]["ok"], true);
        assert_eq!(results[0]["result"], "leaked [REDACTED] here");
        assert_eq!(results[1]["index"], 1);
        assert_eq!(results[1]["ok"], false);
        assert!(
            results[1]["error"]
                .as_str()
                .unwrap()
                .contains("delegated subagent task panicked")
        );
        assert_eq!(results[2]["index"], 2);
        assert_eq!(results[2]["ok"], true);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod cron_tool_tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_cron::{CronScheduler, JobDispatchResult, JobExecutor, JobFuture, MissedRunPolicy};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;

    fn test_context(root: &Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    fn decoded(result: HermesResult<ToolResult>) -> Value {
        serde_json::from_str(&result.unwrap().output).unwrap()
    }

    /// Executor that completes every manual run successfully.
    struct StubJobExecutor;

    impl JobExecutor for StubJobExecutor {
        fn execute(&self, _job: CronJobRecord) -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "manual run complete".to_owned(),
                })
            })
        }
    }

    /// Runner that executes jobs through a real scheduler backed by the
    /// session's store, reusing the scheduled-execution path.
    fn scheduler_runner() -> CronManualRunner {
        Arc::new(move |store: Arc<StateStore>, job_id: String| {
            Box::pin(async move {
                let scheduler = CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
                    .map_err(|error| HermesError::Tool(error.to_string()))?
                    .with_executor(Arc::new(StubJobExecutor));
                scheduler.run_now(&job_id).await
            })
        })
    }

    async fn create_test_job(ctx: &ToolContext) -> Value {
        decoded(
            CronTool::new()
                .execute(
                    json!({
                        "action": "create",
                        "name": "Brief",
                        "schedule": "0 8 * * *",
                        "prompt": "Summarize"
                    }),
                    ctx,
                )
                .await,
        )
    }

    #[tokio::test]
    async fn pause_and_resume_toggle_enabled_and_next_occurrence() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new();
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let paused = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused["action"], "pause");
        assert_eq!(paused["changed"], true);
        assert_eq!(paused["job"]["enabled"], false);
        assert_eq!(paused["job"]["next_run_at"], Value::Null);

        // Pausing an already-paused job is an idempotent no-op.
        let paused_again = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused_again["changed"], false);

        let resumed = decoded(
            tool.execute(json!({"action": "resume", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(resumed["action"], "resume");
        assert_eq!(resumed["changed"], true);
        assert_eq!(resumed["job"]["enabled"], true);
        assert!(resumed["job"]["next_run_at"].is_string());

        // Resuming an enabled job with a pending occurrence is a no-op.
        let resumed_again = decoded(
            tool.execute(json!({"action": "resume", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(resumed_again["changed"], false);

        // Unknown ids are not found.
        let error = tool
            .execute(json!({"action": "pause", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");
    }

    #[tokio::test]
    async fn update_changes_only_provided_fields() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new();
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let updated = decoded(
            tool.execute(
                json!({
                    "action": "update",
                    "id": job_id,
                    "name": "Renamed",
                    "schedule": "daily at 09:30",
                    "prompt": "New prompt",
                    "platform": "telegram"
                }),
                &ctx,
            )
            .await,
        );
        assert_eq!(updated["action"], "update");
        assert_eq!(updated["job"]["name"], "Renamed");
        assert_eq!(updated["job"]["schedule"], "30 9 * * *");
        assert_eq!(updated["job"]["prompt"], "New prompt");
        assert_eq!(updated["job"]["platform"], "telegram");
        assert_eq!(updated["job"]["enabled"], true);
        assert!(updated["job"]["next_run_at"].is_string());
        let kept_next_run = updated["job"]["next_run_at"].clone();

        // Updating other fields keeps an enabled job's occurrence intact.
        let untouched = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "prompt": "Again"}),
                &ctx,
            )
            .await,
        );
        assert_eq!(untouched["job"]["next_run_at"], kept_next_run);

        // Update with no fields to change is rejected.
        let error = tool
            .execute(json!({"action": "update", "id": job_id}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");

        // Invalid schedules are rejected without persisting.
        let before = ctx.store.get_cron_job(&job_id).unwrap().unwrap();
        let error = tool
            .execute(
                json!({"action": "update", "id": job_id, "schedule": "99 99 * * *"}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
        let after = ctx.store.get_cron_job(&job_id).unwrap().unwrap();
        assert_eq!(after.schedule, before.schedule);

        // Empty prompts, foreign targets, backdated next_run_at, and
        // non-boolean enabled flags are rejected.
        for bad in [
            json!({"action": "update", "id": job_id, "prompt": "   "}),
            json!({"action": "update", "id": job_id, "target": "sess-other"}),
            json!({"action": "update", "id": job_id, "next_run_at": "2030-01-01T00:00:00Z"}),
            json!({"action": "update", "id": job_id, "enabled": "yes"}),
            json!({"action": "update", "id": "cron-missing", "prompt": "p"}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_) | HermesError::NotFound(_)),
                "{bad}: {error:?}"
            );
        }

        // Disabling through update clears the occurrence; re-enabling
        // recomputes a fresh one.
        let disabled = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "enabled": false}),
                &ctx,
            )
            .await,
        );
        assert_eq!(disabled["job"]["enabled"], false);
        assert_eq!(disabled["job"]["next_run_at"], Value::Null);
        let enabled = decoded(
            tool.execute(
                json!({"action": "update", "id": job_id, "enabled": true}),
                &ctx,
            )
            .await,
        );
        assert_eq!(enabled["job"]["enabled"], true);
        assert!(enabled["job"]["next_run_at"].is_string());
    }

    #[tokio::test]
    async fn runs_lists_bounded_recent_history() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let tool = CronTool::new().with_runner(scheduler_runner());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        let error = tool
            .execute(json!({"action": "runs", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        for _ in 0..3 {
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await
                .unwrap();
        }
        let listed = decoded(
            tool.execute(json!({"action": "runs", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(listed["action"], "runs");
        assert_eq!(listed["count"], 3);
        assert_eq!(listed["runs"].as_array().unwrap().len(), 3);

        let limited = decoded(
            tool.execute(json!({"action": "runs", "id": job_id, "limit": 2}), &ctx)
                .await,
        );
        assert_eq!(limited["count"], 2);

        for bad in [0_usize, MAX_CRON_RUNS_LIMIT + 1] {
            let error = tool
                .execute(json!({"action": "runs", "id": job_id, "limit": bad}), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "limit {bad}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn run_requires_attached_scheduler_and_executes_through_it() {
        let directory = TempDir::new().unwrap();
        let ctx = test_context(directory.path());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();

        // Without a runner the action fails closed.
        let error = CronTool::new()
            .execute(json!({"action": "run", "id": job_id}), &ctx)
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Tool(ref message) if message == "manual cron run requires an active scheduler"),
            "unexpected error: {error:?}"
        );

        // With a runner the manual run goes through the scheduler path.
        let tool = CronTool::new().with_runner(scheduler_runner());
        let run = decoded(
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(run["action"], "run");
        assert_eq!(run["id"], job_id);
        assert_eq!(run["run"]["status"], "success");
        assert_eq!(run["run"]["summary"], "manual run complete");
        assert_eq!(run["run"]["job_id"], job_id);
        let history = ctx.store.list_cron_runs(&job_id, 10).unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].summary, "manual run complete");

        // Unknown ids surface the scheduler's not-found error.
        let error = tool
            .execute(json!({"action": "run", "id": "cron-missing"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        // Manual runs also work for paused jobs.
        decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &ctx)
                .await,
        );
        let paused_run = decoded(
            tool.execute(json!({"action": "run", "id": job_id}), &ctx)
                .await,
        );
        assert_eq!(paused_run["run"]["status"], "success");
    }

    #[tokio::test]
    async fn subagents_cannot_use_mutating_cron_actions() {
        let directory = TempDir::new().unwrap();
        let mut ctx = test_context(directory.path());
        let tool = CronTool::new().with_runner(scheduler_runner());
        let job_id = create_test_job(&ctx).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        ctx.delegation_depth = 1;

        for action_name in ["create", "update", "pause", "resume", "run", "delete"] {
            let error = tool
                .execute(
                    json!({
                        "action": action_name,
                        "id": job_id,
                        "name": "x",
                        "schedule": "* * * * *",
                        "prompt": "p"
                    }),
                    &ctx,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{action_name}: {error}"
            );
        }

        // Read-only actions stay available to subagents.
        let listed = tool.execute(json!({"action": "list"}), &ctx).await.unwrap();
        assert_eq!(listed.metadata["action"], "list");
        let runs_listed = tool
            .execute(json!({"action": "runs", "id": job_id}), &ctx)
            .await;
        assert!(runs_listed.is_ok(), "{runs_listed:?}");
    }

    #[tokio::test]
    async fn mutating_actions_are_scoped_to_the_owning_session() {
        let directory = TempDir::new().unwrap();
        let owner = test_context(directory.path());
        let mut stranger = test_context(directory.path());
        stranger.store = Arc::clone(&owner.store);
        let job_id = create_test_job(&owner).await["job"]["id"]
            .as_str()
            .unwrap()
            .to_owned();
        let tool = CronTool::new().with_runner(scheduler_runner());

        for args in [
            json!({"action": "update", "id": job_id, "prompt": "hijack"}),
            json!({"action": "pause", "id": job_id}),
            json!({"action": "resume", "id": job_id}),
            json!({"action": "runs", "id": job_id}),
            json!({"action": "run", "id": job_id}),
            json!({"action": "delete", "id": job_id}),
        ] {
            let error = tool.execute(args.clone(), &stranger).await.unwrap_err();
            assert!(
                matches!(error, HermesError::NotFound(_)),
                "{args}: {error:?}"
            );
        }

        // The owner still sees and mutates the job.
        let paused = decoded(
            tool.execute(json!({"action": "pause", "id": job_id}), &owner)
                .await,
        );
        assert_eq!(paused["changed"], true);
    }
}
