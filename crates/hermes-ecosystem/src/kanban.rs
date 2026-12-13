//! Persistent JSON-backed Kanban board store and [`hermes_tools::Tool`] adapter.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult};
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;

use crate::support::{atomic_write_private, reject_symlink};

/// Current Kanban board persistence schema version.
pub const KANBAN_SCHEMA_VERSION: u32 = 1;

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
        reject_symlink(&path)?;
        let board = if path.exists() {
            let raw = std::fs::read_to_string(&path)?;
            serde_json::from_str::<KanbanBoard>(&raw)?
        } else {
            KanbanBoard::default()
        };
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
        let mut board = self.lock_board()?;
        board.cards.push(card.clone());
        self.persist_locked(&board)?;
        Ok(card)
    }

    /// Move an existing card to `column` and persist atomically.
    pub fn move_card(&self, id: &str, column: KanbanColumn) -> HermesResult<KanbanCard> {
        let mut board = self.lock_board()?;
        let card = board
            .cards
            .iter_mut()
            .find(|card| card.id == id)
            .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;
        card.column = column;
        card.updated_at = Utc::now();
        let updated = card.clone();
        self.persist_locked(&board)?;
        Ok(updated)
    }

    /// Apply a [`KanbanCardPatch`] to an existing card and persist atomically.
    pub fn update_card(&self, id: &str, patch: KanbanCardPatch) -> HermesResult<KanbanCard> {
        let mut board = self.lock_board()?;
        let card = board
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
        let updated = card.clone();
        self.persist_locked(&board)?;
        Ok(updated)
    }

    /// Delete a card by ID, returning the removed card, and persist atomically.
    pub fn delete_card(&self, id: &str) -> HermesResult<KanbanCard> {
        let mut board = self.lock_board()?;
        let pos = board
            .cards
            .iter()
            .position(|card| card.id == id)
            .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;
        let removed = board.cards.remove(pos);
        self.persist_locked(&board)?;
        Ok(removed)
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

    fn persist_locked(&self, board: &KanbanBoard) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(board)?;
        atomic_write_private(&self.path, &bytes)
    }
}

fn sanitize_labels(labels: Vec<String>) -> Vec<String> {
    labels
        .into_iter()
        .map(|label| label.trim().to_owned())
        .filter(|label| !label.is_empty())
        .collect()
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
        let action = required_str(args, "action")?;
        match action {
            "list" => {
                let cards = if let Some(col_raw) = optional_str(args, "column")? {
                    let col = KanbanColumn::from_str(col_raw)?;
                    self.store.filter_by_column(col)?
                } else {
                    self.store.list_cards()?
                };
                json_tool_result(json!({
                    "action": "list",
                    "cards": cards,
                    "count": cards.len(),
                }))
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
                json_tool_result(json!({
                    "action": "create",
                    "card": card,
                }))
            }
            "move" => {
                let id = required_str(args, "id")?;
                let col_raw = required_str(args, "column")?;
                let column = KanbanColumn::from_str(col_raw)?;
                let card = self.store.move_card(id, column)?;
                json_tool_result(json!({
                    "action": "move",
                    "card": card,
                }))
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
                json_tool_result(json!({
                    "action": "update",
                    "card": card,
                }))
            }
            "delete" => {
                let id = required_str(args, "id")?;
                let card = self.store.delete_card(id)?;
                json_tool_result(json!({
                    "action": "delete",
                    "card": card,
                }))
            }
            other => Err(HermesError::Validation(format!(
                "unsupported kanban action '{other}' (expected list, create, move, update, or delete)"
            ))),
        }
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

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        self.execute_action(&args)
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

fn json_tool_result(value: Value) -> HermesResult<ToolResult> {
    let output = serde_json::to_string_pretty(&value)?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}
