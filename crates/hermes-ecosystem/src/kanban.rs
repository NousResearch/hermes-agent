//! Persistent JSON-backed Kanban board store and [`hermes_tools::Tool`] adapter.

use std::fmt;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult, SecretScope, ensure_private_dir};
use hermes_security::Redactor;
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::support::{atomic_write_private, read_to_string_bounded, reject_symlink};

/// Current Kanban board persistence schema version.
pub const KANBAN_SCHEMA_VERSION: u32 = 1;

const MAX_BOARD_FILE_BYTES: usize = 2 * 1024 * 1024;
const MAX_CARDS: usize = 256;
const MAX_TITLE_CHARS: usize = 200;
const MAX_DESCRIPTION_CHARS: usize = 8_192;
const MAX_ASSIGNEE_CHARS: usize = 128;
const MAX_LABELS_PER_CARD: usize = 16;
const MAX_LABEL_CHARS: usize = 64;
const MAX_LIST_OUTPUT_BYTES: usize = 128 * 1024;

/// Workflow column of a Kanban card.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum KanbanColumn {
    /// Queued work not yet started.
    #[default]
    Backlog,
    /// Work currently in progress.
    InProgress,
    /// Completed implementation awaiting verification or review.
    Review,
    /// Finished and accepted work.
    Done,
}

impl KanbanColumn {
    /// Stable snake_case name of this column.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Backlog => "backlog",
            Self::InProgress => "in_progress",
            Self::Review => "review",
            Self::Done => "done",
        }
    }
}

impl fmt::Display for KanbanColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KanbanColumn {
    type Err = HermesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "backlog" => Ok(Self::Backlog),
            "in_progress" | "in-progress" | "inprogress" => Ok(Self::InProgress),
            "review" => Ok(Self::Review),
            "done" => Ok(Self::Done),
            other => Err(HermesError::Validation(format!(
                "invalid kanban column '{other}' (expected backlog, in_progress, review, or done)"
            ))),
        }
    }
}

/// Priority tier of a Kanban card.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum KanbanPriority {
    /// Low-urgency item.
    Low,
    /// Standard priority item.
    #[default]
    Medium,
    /// High-priority item.
    High,
    /// Urgent / blocking item.
    Critical,
}

impl KanbanPriority {
    /// Stable snake_case name of this priority.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

impl fmt::Display for KanbanPriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KanbanPriority {
    type Err = HermesError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "critical" => Ok(Self::Critical),
            other => Err(HermesError::Validation(format!(
                "invalid kanban priority '{other}' (expected low, medium, high, or critical)"
            ))),
        }
    }
}

/// Individual task card stored on a [`KanbanBoard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanCard {
    /// Stable unique card identifier (UUID v4).
    pub id: String,
    /// Short card summary.
    pub title: String,
    /// Detailed task description.
    #[serde(default)]
    pub description: String,
    /// Current workflow column.
    pub column: KanbanColumn,
    /// Priority tier.
    pub priority: KanbanPriority,
    /// Optional assignee handle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignee: Option<String>,
    /// Free-form categorization labels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<String>,
    /// UTC creation timestamp.
    pub created_at: DateTime<Utc>,
    /// UTC timestamp of the most recent update or column move.
    pub updated_at: DateTime<Utc>,
}

/// Partial mutation payload applied by [`KanbanStore::update_card`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KanbanCardPatch {
    /// Replacement card title, if provided.
    pub title: Option<String>,
    /// Replacement card description, if provided.
    pub description: Option<String>,
    /// Replacement workflow column, if provided.
    pub column: Option<KanbanColumn>,
    /// Replacement priority tier, if provided.
    pub priority: Option<KanbanPriority>,
    /// Replacement assignee (`Some(None)` clears the assignee, `None` leaves it unchanged).
    pub assignee: Option<Option<String>>,
    /// Replacement label list, if provided.
    pub labels: Option<Vec<String>>,
}

/// Persistent Kanban board document serialized to JSON.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanBoard {
    /// Board schema version.
    #[serde(default = "default_kanban_schema_version")]
    pub schema_version: u32,
    /// Board display name.
    #[serde(default = "default_board_name")]
    pub name: String,
    /// Ordered list of cards on this board.
    #[serde(default)]
    pub cards: Vec<KanbanCard>,
}

const fn default_kanban_schema_version() -> u32 {
    KANBAN_SCHEMA_VERSION
}

fn default_board_name() -> String {
    "default".to_owned()
}

impl Default for KanbanBoard {
    fn default() -> Self {
        Self {
            schema_version: KANBAN_SCHEMA_VERSION,
            name: default_board_name(),
            cards: Vec::new(),
        }
    }
}

/// Thread-safe persistent JSON-backed Kanban board with atomic `0600` writes.
#[derive(Debug, Clone)]
pub struct KanbanStore {
    path: PathBuf,
    board: Arc<Mutex<KanbanBoard>>,
}

impl KanbanStore {
    /// Open or initialize a persistent Kanban board at `path`.
    ///
    /// Refuses symlink targets. If the file does not exist yet, starts with an empty board
    /// and creates the file atomically on the first mutation.
    pub fn open(path: impl Into<PathBuf>) -> HermesResult<Self> {
        let path = path.into();
        let board = load_board_from_disk(&path)?;
        let _serialized = serialize_board(&board)?;
        Ok(Self {
            path,
            board: Arc::new(Mutex::new(board)),
        })
    }

    /// Backing JSON file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return a snapshot clone of the current board state.
    pub fn board(&self) -> HermesResult<KanbanBoard> {
        let guard = self.lock_board()?;
        Ok(guard.clone())
    }

    /// Create a new card on the board and persist atomically with `0600` permissions.
    pub fn create_card(
        &self,
        title: impl Into<String>,
        description: impl Into<String>,
        column: KanbanColumn,
        priority: KanbanPriority,
        assignee: Option<String>,
        labels: Vec<String>,
    ) -> HermesResult<KanbanCard> {
        let title = title.into().trim().to_owned();
        if title.is_empty() {
            return Err(HermesError::Validation(
                "kanban card title must not be empty".to_owned(),
            ));
        }
        let now = Utc::now();
        let card = KanbanCard {
            id: Uuid::new_v4().to_string(),
            title,
            description: description.into(),
            column,
            priority,
            assignee: assignee
                .map(|a| a.trim().to_owned())
                .filter(|a| !a.is_empty()),
            labels: sanitize_labels(labels),
            created_at: now,
            updated_at: now,
        };
        validate_card(&card)?;
        self.mutate_locked(|next| {
            next.cards.push(card.clone());
            Ok(card)
        })
    }

    /// Move an existing card to `column` and persist atomically.
    pub fn move_card(&self, id: &str, column: KanbanColumn) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let card = next
                .cards
                .iter_mut()
                .find(|card| card.id == id)
                .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;
            card.column = column;
            card.updated_at = Utc::now();
            Ok(card.clone())
        })
    }

    /// Apply a [`KanbanCardPatch`] to an existing card and persist atomically.
    pub fn update_card(&self, id: &str, patch: KanbanCardPatch) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let card = next
                .cards
                .iter_mut()
                .find(|card| card.id == id)
                .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;

            if let Some(title) = patch.title {
                let trimmed = title.trim();
                if trimmed.is_empty() {
                    return Err(HermesError::Validation(
                        "kanban card title must not be empty".to_owned(),
                    ));
                }
                trimmed.clone_into(&mut card.title);
            }
            if let Some(description) = patch.description {
                card.description = description;
            }
            if let Some(column) = patch.column {
                card.column = column;
            }
            if let Some(priority) = patch.priority {
                card.priority = priority;
            }
            if let Some(assignee_opt) = patch.assignee {
                card.assignee = assignee_opt
                    .map(|a| a.trim().to_owned())
                    .filter(|a| !a.is_empty());
            }
            if let Some(labels) = patch.labels {
                card.labels = sanitize_labels(labels);
            }
            card.updated_at = Utc::now();
            Ok(card.clone())
        })
    }

    /// Delete a card by ID, returning the removed card, and persist atomically.
    pub fn delete_card(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let pos = next
                .cards
                .iter()
                .position(|card| card.id == id)
                .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;
            Ok(next.cards.remove(pos))
        })
    }

    /// Retrieve one card by ID if present.
    pub fn get_card(&self, id: &str) -> HermesResult<Option<KanbanCard>> {
        let board = self.lock_board()?;
        Ok(board.cards.iter().find(|card| card.id == id).cloned())
    }

    /// Return all cards currently on the board.
    pub fn list_cards(&self) -> HermesResult<Vec<KanbanCard>> {
        let board = self.lock_board()?;
        Ok(board.cards.clone())
    }

    /// Return all cards currently residing in `column`.
    pub fn filter_by_column(&self, column: KanbanColumn) -> HermesResult<Vec<KanbanCard>> {
        let board = self.lock_board()?;
        Ok(board
            .cards
            .iter()
            .filter(|card| card.column == column)
            .cloned()
            .collect())
    }

    fn lock_board(&self) -> HermesResult<MutexGuard<'_, KanbanBoard>> {
        self.board
            .lock()
            .map_err(|_| HermesError::Storage("kanban board mutex poisoned".to_owned()))
    }

    fn mutate_locked<T, F>(&self, mutate: F) -> HermesResult<T>
    where
        F: FnOnce(&mut KanbanBoard) -> HermesResult<T>,
    {
        let mut guard = self.lock_board()?;
        let _lock_file = lock_file(&self.path)?;
        let mut next = load_board_from_disk(&self.path)?;
        let outcome = mutate(&mut next)?;
        validate_board(&next)?;
        let bytes = serialize_board(&next)?;
        atomic_write_private(&self.path, &bytes)?;
        *guard = next;
        Ok(outcome)
    }

    #[cfg(test)]
    fn persist_locked(&self, board: &KanbanBoard) -> HermesResult<()> {
        validate_board(board)?;
        let bytes = serialize_board(board)?;
        let _lock_file = lock_file(&self.path)?;
        atomic_write_private(&self.path, &bytes)
    }
}

fn load_board_from_disk(path: &Path) -> HermesResult<KanbanBoard> {
    reject_symlink(path)?;
    let board = match read_to_string_bounded(path, MAX_BOARD_FILE_BYTES, "kanban board") {
        Ok(raw) => serde_json::from_str::<KanbanBoard>(&raw)?,
        Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => {
            KanbanBoard::default()
        }
        Err(error) => return Err(error),
    };
    validate_board(&board)?;
    Ok(board)
}

fn sanitize_labels(labels: Vec<String>) -> Vec<String> {
    labels
        .into_iter()
        .map(|label| label.trim().to_owned())
        .filter(|label| !label.is_empty())
        .collect()
}

fn validate_board(board: &KanbanBoard) -> HermesResult<()> {
    if board.cards.len() > MAX_CARDS {
        return Err(HermesError::Validation(format!(
            "kanban board contains {} cards, exceeding the {MAX_CARDS}-card limit",
            board.cards.len()
        )));
    }
    for card in &board.cards {
        validate_card(card)?;
    }
    Ok(())
}

fn validate_card(card: &KanbanCard) -> HermesResult<()> {
    validate_chars("title", &card.title, MAX_TITLE_CHARS)?;
    validate_chars("description", &card.description, MAX_DESCRIPTION_CHARS)?;
    if let Some(assignee) = card.assignee.as_deref() {
        validate_chars("assignee", assignee, MAX_ASSIGNEE_CHARS)?;
    }
    if card.labels.len() > MAX_LABELS_PER_CARD {
        return Err(HermesError::Validation(format!(
            "kanban card contains {} labels, exceeding the {MAX_LABELS_PER_CARD}-label limit",
            card.labels.len()
        )));
    }
    for label in &card.labels {
        validate_chars("label", label, MAX_LABEL_CHARS)?;
    }
    Ok(())
}

fn validate_chars(field: &str, value: &str, max_chars: usize) -> HermesResult<()> {
    let actual = value.chars().count();
    if actual > max_chars {
        return Err(HermesError::Validation(format!(
            "kanban card {field} contains {actual} characters, exceeding the {max_chars}-character limit"
        )));
    }
    Ok(())
}

fn serialize_board(board: &KanbanBoard) -> HermesResult<Vec<u8>> {
    let bytes = serde_json::to_vec_pretty(board)?;
    if bytes.len() > MAX_BOARD_FILE_BYTES {
        return Err(HermesError::Validation(format!(
            "serialized kanban board contains {} bytes, exceeding the {MAX_BOARD_FILE_BYTES}-byte limit",
            bytes.len()
        )));
    }
    Ok(bytes)
}

fn board_lock_path(path: &Path) -> (PathBuf, PathBuf) {
    let parent = path.parent().map_or_else(PathBuf::new, Path::to_path_buf);
    let file_name = path.file_name().unwrap_or(path.as_os_str());
    let digest = Redactor::sha256_hex(file_name.as_encoded_bytes());
    let lock_path = parent.join(format!(".kanban-{digest}.lock"));
    (parent, lock_path)
}

fn lock_file(path: &Path) -> HermesResult<File> {
    let (parent, lock_path) = board_lock_path(path);
    if !parent.as_os_str().is_empty() {
        ensure_private_dir(&parent)?;
    }
    reject_symlink(&lock_path)?;
    let file = open_lock_file(&lock_path)?;
    let link_metadata = std::fs::symlink_metadata(&lock_path)?;
    if link_metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink kanban lock file '{}'",
            lock_path.display()
        )));
    }
    if !link_metadata.is_file() || !file.metadata()?.is_file() {
        return Err(HermesError::Security(format!(
            "kanban lock file '{}' is not a regular file",
            lock_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        if link_metadata.dev() != metadata.dev() || link_metadata.ino() != metadata.ino() {
            return Err(HermesError::Security(format!(
                "kanban lock file '{}' changed during open",
                lock_path.display()
            )));
        }
    }
    file.lock()?;
    Ok(file)
}

#[cfg(unix)]
fn open_lock_file(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(crate::support::unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_lock_file(path: &Path) -> std::io::Result<File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

/// Hermes [`Tool`] exposing persistent Kanban CRUD operations (`list`, `create`, `move`,
/// `update`, `delete`) under toolset `"kanban"`.
#[derive(Debug, Clone)]
pub struct KanbanTool {
    store: KanbanStore,
}

impl KanbanTool {
    /// Construct a [`KanbanTool`] backed by an existing [`KanbanStore`].
    pub const fn new(store: KanbanStore) -> Self {
        Self { store }
    }

    /// Open a persistent board file and construct a [`KanbanTool`] over it.
    pub fn open(path: impl Into<PathBuf>) -> HermesResult<Self> {
        Ok(Self::new(KanbanStore::open(path)?))
    }

    /// Access the underlying [`KanbanStore`].
    pub const fn store(&self) -> &KanbanStore {
        &self.store
    }

    /// Execute one JSON Kanban action directly (also invoked by [`Tool::execute`]).
    pub fn execute_action(&self, args: &Value) -> HermesResult<ToolResult> {
        self.execute_action_inner(args, None)
    }

    fn execute_action_inner(
        &self,
        args: &Value,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
        let action = required_str(args, "action")?;
        match action {
            "list" => {
                let cards = if let Some(col_raw) = optional_str(args, "column")? {
                    let col = KanbanColumn::from_str(col_raw)?;
                    self.store.filter_by_column(col)?
                } else {
                    self.store.list_cards()?
                };
                let redacted: Vec<KanbanCard> = cards
                    .into_iter()
                    .map(|card| redact_card(card, secrets))
                    .collect();
                list_tool_result(&redacted)
            }
            "create" => {
                let title = required_str(args, "title")?;
                let description = optional_str(args, "description")?.unwrap_or("");
                let column = match optional_str(args, "column")? {
                    Some(raw) => KanbanColumn::from_str(raw)?,
                    None => KanbanColumn::Backlog,
                };
                let priority = match optional_str(args, "priority")? {
                    Some(raw) => KanbanPriority::from_str(raw)?,
                    None => KanbanPriority::Medium,
                };
                let assignee = optional_str(args, "assignee")?.map(str::to_owned);
                let labels = optional_string_list(args, "labels")?.unwrap_or_default();
                let card = self.store.create_card(
                    title,
                    description,
                    column,
                    priority,
                    assignee,
                    labels,
                )?;
                card_tool_result("create", card, secrets)
            }
            "move" => {
                let id = required_str(args, "id")?;
                let col_raw = required_str(args, "column")?;
                let column = KanbanColumn::from_str(col_raw)?;
                let card = self.store.move_card(id, column)?;
                card_tool_result("move", card, secrets)
            }
            "update" => {
                let id = required_str(args, "id")?;
                let title = optional_str(args, "title")?.map(str::to_owned);
                let description = optional_str(args, "description")?.map(str::to_owned);
                let column = match optional_str(args, "column")? {
                    Some(raw) => Some(KanbanColumn::from_str(raw)?),
                    None => None,
                };
                let priority = match optional_str(args, "priority")? {
                    Some(raw) => Some(KanbanPriority::from_str(raw)?),
                    None => None,
                };
                let assignee = match args.get("assignee") {
                    None => None,
                    Some(Value::Null) => Some(None),
                    Some(Value::String(val)) => Some(Some(val.clone())),
                    Some(_) => {
                        return Err(HermesError::Validation(
                            "'assignee' must be a string or null".to_owned(),
                        ));
                    }
                };
                let labels = optional_string_list(args, "labels")?;
                let card = self.store.update_card(
                    id,
                    KanbanCardPatch {
                        title,
                        description,
                        column,
                        priority,
                        assignee,
                        labels,
                    },
                )?;
                card_tool_result("update", card, secrets)
            }
            "delete" => {
                let id = required_str(args, "id")?;
                let card = self.store.delete_card(id)?;
                card_tool_result("delete", card, secrets)
            }
            other => Err(HermesError::Validation(format!(
                "unsupported kanban action '{other}' (expected list, create, move, update, or delete)"
            ))),
        }
    }

    async fn execute_with_secrets(
        &self,
        args: Value,
        secrets: Arc<SecretScope>,
    ) -> HermesResult<ToolResult> {
        let tool = self.clone();
        tokio::task::spawn_blocking(move || {
            tool.execute_action_inner(&args, Some(secrets.as_ref()))
        })
        .await
        .map_err(|error| HermesError::Tool(format!("kanban task failed: {error}")))?
    }
}

#[async_trait]
#[allow(clippy::unnecessary_literal_bound)]
impl Tool for KanbanTool {
    fn name(&self) -> &str {
        "kanban"
    }

    fn description(&self) -> &str {
        "Manage tasks on a persistent Kanban board (list, create, move, update, or delete cards)."
    }

    fn toolset(&self) -> &str {
        "kanban"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "create", "move", "update", "delete"]
                },
                "id": {"type": "string", "description": "Card UUID for move, update, or delete"},
                "title": {"type": "string", "description": "Card title"},
                "description": {"type": "string", "description": "Card details"},
                "column": {
                    "type": "string",
                    "enum": ["backlog", "in_progress", "review", "done"]
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"]
                },
                "assignee": {"type": ["string", "null"]},
                "labels": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        self.execute_with_secrets(args, Arc::clone(&ctx.secrets))
            .await
    }
}

fn required_str<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn optional_str<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(val)) => Ok(Some(val.as_str())),
        Some(_) => Err(HermesError::Validation(format!("'{key}' must be a string"))),
    }
}

fn optional_string_list(args: &Value, key: &str) -> HermesResult<Option<Vec<String>>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err(HermesError::Validation(format!(
                        "every element of '{key}' must be a string"
                    )));
                };
                out.push(text.to_owned());
            }
            Ok(Some(out))
        }
        Some(_) => Err(HermesError::Validation(format!(
            "'{key}' must be an array of strings"
        ))),
    }
}

fn list_json(cards: &[KanbanCard], total_cards: usize, truncated: bool) -> Value {
    if truncated {
        json!({
            "action": "list",
            "cards": cards,
            "count": cards.len(),
            "truncated": true,
            "total_cards": total_cards,
        })
    } else {
        json!({
            "action": "list",
            "cards": cards,
            "count": cards.len(),
        })
    }
}

fn redact_card(mut card: KanbanCard, secrets: Option<&SecretScope>) -> KanbanCard {
    card.id = Redactor::redact_text(&card.id, secrets);
    card.title = Redactor::redact_text(&card.title, secrets);
    card.description = Redactor::redact_text(&card.description, secrets);
    if let Some(assignee) = card.assignee.as_mut() {
        *assignee = Redactor::redact_text(assignee, secrets);
    }
    for label in &mut card.labels {
        *label = Redactor::redact_text(label, secrets);
    }
    card
}

fn card_tool_result(
    action: &str,
    card: KanbanCard,
    secrets: Option<&SecretScope>,
) -> HermesResult<ToolResult> {
    let card = redact_card(card, secrets);
    json_tool_result(json!({
        "action": action,
        "card": card,
    }))
}

fn list_tool_result(cards: &[KanbanCard]) -> HermesResult<ToolResult> {
    let total_cards = cards.len();
    let full_value = list_json(cards, total_cards, false);
    let full_output = serde_json::to_string(&full_value)?;
    if full_output.len() <= MAX_LIST_OUTPUT_BYTES {
        return Ok(ToolResult {
            output: full_output,
            is_error: false,
            metadata: full_value,
        });
    }

    let mut low = 0_usize;
    let mut high = total_cards.saturating_sub(1);
    let mut best = None;
    while low <= high {
        let mid = low + (high - low) / 2;
        let value = list_json(&cards[..mid], total_cards, true);
        let output = serde_json::to_string(&value)?;
        if output.len() <= MAX_LIST_OUTPUT_BYTES {
            best = Some((value, output));
            low = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            high = mid - 1;
        }
    }

    if let Some((metadata, output)) = best {
        return Ok(ToolResult {
            output,
            is_error: false,
            metadata,
        });
    }
    json_tool_result(list_json(&[], total_cards, true))
}

fn json_tool_result(value: Value) -> HermesResult<ToolResult> {
    let output = serde_json::to_string(&value)?;
    if output.len() > MAX_LIST_OUTPUT_BYTES {
        return Err(HermesError::Validation(format!(
            "kanban tool output contains {} bytes, exceeding the {MAX_LIST_OUTPUT_BYTES}-byte limit",
            output.len()
        )));
    }
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;

    use hermes_core::{HermesError, SecretScope};
    use serde_json::{Value, json};
    use tempfile::tempdir;

    use super::*;

    fn fixture_card(index: usize) -> KanbanCard {
        let now = Utc::now();
        KanbanCard {
            id: format!("card-{index:03}"),
            title: format!("Card {index}"),
            description: String::new(),
            column: KanbanColumn::Backlog,
            priority: KanbanPriority::Medium,
            assignee: None,
            labels: Vec::new(),
            created_at: now,
            updated_at: now,
        }
    }

    fn fixture_board(card_count: usize) -> KanbanBoard {
        KanbanBoard {
            cards: (0..card_count).map(fixture_card).collect(),
            ..KanbanBoard::default()
        }
    }

    fn write_board(path: &Path, board: &KanbanBoard) {
        std::fs::write(path, serde_json::to_vec_pretty(board).unwrap()).unwrap();
    }

    #[allow(clippy::needless_pass_by_value)]
    fn assert_validation<T>(result: HermesResult<T>) {
        assert!(
            matches!(result, Err(HermesError::Validation(_))),
            "expected a kanban validation error"
        );
    }

    fn assert_rollback<F>(store: &KanbanStore, before: &KanbanBoard, operation: F)
    where
        F: FnOnce() -> HermesResult<()>,
    {
        std::fs::remove_file(store.path()).unwrap();
        std::fs::create_dir(store.path()).unwrap();
        assert!(operation().is_err(), "persist collision must fail");
        assert_eq!(&store.board().unwrap(), before);
        std::fs::remove_dir(store.path()).unwrap();
        store.persist_locked(before).unwrap();
    }

    #[test]
    fn create_and_update_enforce_field_caps() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();

        assert_validation(store.create_card(
            "é".repeat(MAX_TITLE_CHARS + 1),
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            Vec::new(),
        ));
        assert_validation(store.create_card(
            "valid",
            "x".repeat(MAX_DESCRIPTION_CHARS + 1),
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            Vec::new(),
        ));
        assert_validation(store.create_card(
            "valid",
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            Some("a".repeat(MAX_ASSIGNEE_CHARS + 1)),
            Vec::new(),
        ));
        assert_validation(store.create_card(
            "valid",
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            vec!["label".to_owned(); MAX_LABELS_PER_CARD + 1],
        ));
        assert_validation(store.create_card(
            "valid",
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            vec!["x".repeat(MAX_LABEL_CHARS + 1)],
        ));
        assert_eq!(store.board().unwrap().cards, Vec::new());

        let card = store
            .create_card(
                "valid",
                "description",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                Some("alice".to_owned()),
                vec!["label".to_owned()],
            )
            .unwrap();
        let before = store.board().unwrap();
        let patches = [
            KanbanCardPatch {
                title: Some("é".repeat(MAX_TITLE_CHARS + 1)),
                ..KanbanCardPatch::default()
            },
            KanbanCardPatch {
                description: Some("x".repeat(MAX_DESCRIPTION_CHARS + 1)),
                ..KanbanCardPatch::default()
            },
            KanbanCardPatch {
                assignee: Some(Some("a".repeat(MAX_ASSIGNEE_CHARS + 1))),
                ..KanbanCardPatch::default()
            },
            KanbanCardPatch {
                labels: Some(vec!["label".to_owned(); MAX_LABELS_PER_CARD + 1]),
                ..KanbanCardPatch::default()
            },
            KanbanCardPatch {
                labels: Some(vec!["x".repeat(MAX_LABEL_CHARS + 1)]),
                ..KanbanCardPatch::default()
            },
        ];
        for patch in patches {
            assert_validation(store.update_card(&card.id, patch));
            assert_eq!(store.board().unwrap(), before);
        }
    }

    #[test]
    fn card_count_cap_is_enforced_on_create_and_open() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        write_board(&path, &fixture_board(MAX_CARDS));
        let store = KanbanStore::open(&path).unwrap();
        assert_validation(store.create_card(
            "one too many",
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            Vec::new(),
        ));
        assert_eq!(store.board().unwrap().cards.len(), MAX_CARDS);

        write_board(&path, &fixture_board(MAX_CARDS + 1));
        assert_validation(KanbanStore::open(&path));
    }

    #[test]
    fn board_byte_cap_is_enforced_on_load_and_persist() {
        let dir = tempdir().unwrap();
        let oversized = dir.path().join("oversized.json");
        std::fs::write(&oversized, vec![b' '; MAX_BOARD_FILE_BYTES + 1]).unwrap();
        assert!(KanbanStore::open(&oversized).is_err());

        let store = KanbanStore::open(dir.path().join("persist.json")).unwrap();
        let board = KanbanBoard {
            name: "x".repeat(MAX_BOARD_FILE_BYTES),
            ..KanbanBoard::default()
        };
        assert_validation(store.persist_locked(&board));
        assert_eq!(store.board().unwrap(), KanbanBoard::default());
    }

    #[test]
    fn every_mutation_rolls_back_when_persistence_fails() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let card = store
            .create_card(
                "original",
                "original description",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();
        let before = store.board().unwrap();

        assert_rollback(&store, &before, || {
            store
                .create_card(
                    "new card",
                    "",
                    KanbanColumn::Backlog,
                    KanbanPriority::Medium,
                    None,
                    Vec::new(),
                )
                .map(|_| ())
        });
        assert_rollback(&store, &before, || {
            store.move_card(&card.id, KanbanColumn::Done).map(|_| ())
        });
        assert_rollback(&store, &before, || {
            store
                .update_card(
                    &card.id,
                    KanbanCardPatch {
                        title: Some("changed".to_owned()),
                        ..KanbanCardPatch::default()
                    },
                )
                .map(|_| ())
        });
        assert_rollback(&store, &before, || store.delete_card(&card.id).map(|_| ()));
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_symlink_board() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("target.json");
        write_board(&target, &KanbanBoard::default());
        let symlink = dir.path().join("kanban.json");
        std::os::unix::fs::symlink(target, &symlink).unwrap();
        assert!(matches!(
            KanbanStore::open(symlink),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn list_output_is_compact_valid_json_and_bounded() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let mut board = fixture_board(20);
        for card in &mut board.cards {
            card.description = "x".repeat(MAX_DESCRIPTION_CHARS);
        }
        write_board(&path, &board);
        let tool = KanbanTool::open(path).unwrap();
        let result = tool.execute_action(&json!({"action": "list"})).unwrap();
        assert!(result.output.len() <= MAX_LIST_OUTPUT_BYTES);
        assert!(!result.output.contains('\n'));

        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(parsed["action"], "list");
        assert_eq!(parsed["truncated"], true);
        assert_eq!(parsed["total_cards"], 20);
        let returned = parsed["count"].as_u64().unwrap();
        assert!(returned < 20);
        assert_eq!(
            u64::try_from(parsed["cards"].as_array().unwrap().len()).unwrap(),
            returned
        );
        assert_eq!(parsed, result.metadata);
    }

    #[tokio::test]
    async fn execution_path_redacts_registered_secret() {
        let dir = tempdir().unwrap();
        let tool = KanbanTool::open(dir.path().join("kanban.json")).unwrap();
        let secret = "hs10-secret-value";
        let quoted_secret = "hs10-secret-\"quoted\"\\value";
        let mut secrets = SecretScope::in_memory();
        secrets.set("KANBAN_TEST_SECRET", secret).unwrap();
        secrets.set("KANBAN_QUOTED_SECRET", quoted_secret).unwrap();
        let secrets = Arc::new(secrets);

        let result = tool
            .execute_with_secrets(
                json!({
                    "action": "create",
                    "title": secret,
                    "description": format!("secret = {secret} and {quoted_secret}"),
                    "assignee": quoted_secret,
                    "labels": [format!("tok-{secret}"), quoted_secret],
                }),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert!(!result.output.contains(secret));
        assert!(!result.output.contains("quoted"));
        assert!(result.output.contains("[REDACTED]"));
        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(parsed, result.metadata);
        let metadata_str = serde_json::to_string(&result.metadata).unwrap();
        assert!(!metadata_str.contains(secret));
        assert!(!metadata_str.contains("quoted"));

        let listed = tool
            .execute_with_secrets(json!({"action": "list"}), secrets)
            .await
            .unwrap();
        assert!(listed.output.len() <= MAX_LIST_OUTPUT_BYTES);
        assert!(!listed.output.contains(secret));
        assert!(!listed.output.contains("quoted"));
        let listed_parsed: Value = serde_json::from_str(&listed.output).unwrap();
        assert_eq!(listed_parsed, listed.metadata);
    }

    #[test]
    fn board_lock_path_hashes_basename_only() {
        let (_, bare) = board_lock_path(Path::new("kanban.json"));
        let (_, dot_rel) = board_lock_path(Path::new("./kanban.json"));
        let (_, abs) = board_lock_path(Path::new("/tmp/some/dir/kanban.json"));
        let (_, other) = board_lock_path(Path::new("/tmp/some/dir/other.json"));
        assert_eq!(bare.file_name(), dot_rel.file_name());
        assert_eq!(bare.file_name(), abs.file_name());
        assert_ne!(abs.file_name(), other.file_name());
    }

    #[test]
    fn separate_store_instances_reload_under_lock_without_lost_updates() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let store_a = KanbanStore::open(&path).unwrap();
        let store_b = KanbanStore::open(&path).unwrap();

        let task_1 = store_a
            .create_card(
                "task 1",
                "created by A",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();
        let task_2 = store_b
            .create_card(
                "task 2",
                "created by B",
                KanbanColumn::Backlog,
                KanbanPriority::High,
                None,
                Vec::new(),
            )
            .unwrap();

        let fresh = KanbanStore::open(&path).unwrap();
        let ids: Vec<String> = fresh
            .list_cards()
            .unwrap()
            .into_iter()
            .map(|card| card.id)
            .collect();
        assert_eq!(ids, vec![task_1.id.clone(), task_2.id.clone()]);
        assert_eq!(store_b.list_cards().unwrap().len(), 2);

        store_a
            .update_card(
                &task_2.id,
                KanbanCardPatch {
                    title: Some("task 2 updated".to_owned()),
                    ..KanbanCardPatch::default()
                },
            )
            .unwrap();
        store_a.move_card(&task_2.id, KanbanColumn::Done).unwrap();

        let removed = store_b.delete_card(&task_1.id).unwrap();
        assert_eq!(removed.id, task_1.id);
        assert!(matches!(
            store_a.delete_card(&task_1.id),
            Err(HermesError::NotFound(_))
        ));

        let final_cards = KanbanStore::open(&path).unwrap().list_cards().unwrap();
        assert_eq!(final_cards.len(), 1);
        assert_eq!(final_cards[0].id, task_2.id);
        assert_eq!(final_cards[0].title, "task 2 updated");
        assert_eq!(final_cards[0].column, KanbanColumn::Done);
    }

    #[cfg(unix)]
    #[test]
    fn mutation_rejects_symlink_swapped_after_open() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let store = KanbanStore::open(&path).unwrap();
        let target = dir.path().join("target.json");
        write_board(&target, &KanbanBoard::default());
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(matches!(
            store.create_card(
                "after swap",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            ),
            Err(HermesError::Security(_))
        ));
        assert_eq!(store.list_cards().unwrap().len(), 0);
    }
}
