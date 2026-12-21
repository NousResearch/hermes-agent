//! Persistent JSON-backed Kanban board store and [`hermes_tools::Tool`] adapter.

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use time::OffsetDateTime;
use uuid::Uuid;

use crate::support::{
    acquire_exclusive_lock, atomic_write_private, read_to_string_bounded, reject_symlink,
};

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
const BLOCKED_LABEL: &str = "blocked";
const MAX_BLOCKED_REASON_BYTES: usize = 512;
const MAX_COMMENTS_PER_CARD: usize = 64;
const MAX_COMMENT_CHARS: usize = 2_000;
const MAX_COMMENT_AUTHOR_CHARS: usize = 128;
const MAX_LINKS_PER_CARD: usize = 32;
const MAX_LINKED_CARD_ID_CHARS: usize = 128;
const MAX_REVIEW_NOTE_CHARS: usize = 1_000;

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

/// One comment recorded on a [`KanbanCard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KanbanComment {
    /// Optional comment author handle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// Comment body text.
    pub body: String,
    /// UTC creation timestamp.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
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
    /// Optional explanation recorded when the card is marked blocked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    /// Optional reviewer note recorded when changes are requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_note: Option<String>,
    /// Comments appended to the card in chronological order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub comments: Vec<KanbanComment>,
    /// IDs of other cards linked from this card.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub linked_card_ids: Vec<String>,
    /// UTC timestamp of the most recent heartbeat.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "time::serde::rfc3339::option"
    )]
    pub last_heartbeat_at: Option<OffsetDateTime>,
    /// UTC creation timestamp.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// UTC timestamp of the most recent update or column move.
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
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
        let now = OffsetDateTime::now_utc();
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
            blocked_reason: None,
            review_note: None,
            comments: Vec::new(),
            linked_card_ids: Vec::new(),
            last_heartbeat_at: None,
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
            card.updated_at = OffsetDateTime::now_utc();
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
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Delete a card by ID, returning the removed card, and persist atomically.
    ///
    /// Removes the deleted ID from every sibling card's `linked_card_ids` list so the board never
    /// retains dangling links.
    pub fn delete_card(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let pos = next
                .cards
                .iter()
                .position(|card| card.id == id)
                .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))?;
            let removed = next.cards.remove(pos);
            for card in &mut next.cards {
                card.linked_card_ids
                    .retain(|linked_id| linked_id.as_str() != id);
            }
            Ok(removed)
        })
    }

    /// Move a card to [`KanbanColumn::Done`], clearing any blocked state and review note, and
    /// persist atomically.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`.
    pub fn complete_card(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            card.column = KanbanColumn::Done;
            card.labels.retain(|label| !is_blocked_label(label));
            card.blocked_reason = None;
            card.review_note = None;
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Move a card to [`KanbanColumn::Review`] and persist atomically.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`.
    pub fn request_review(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            card.column = KanbanColumn::Review;
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Move a card back to [`KanbanColumn::InProgress`] with an optional reviewer note.
    ///
    /// A whitespace-only `note` clears any previously recorded review note.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`, and
    /// [`HermesError::Validation`] when the note contains forbidden control characters or
    /// exceeds the review-note character limit.
    pub fn request_changes(&self, id: &str, note: Option<&str>) -> HermesResult<KanbanCard> {
        let review_note = normalize_optional_text("review_note", note, MAX_REVIEW_NOTE_CHARS)?;
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            card.column = KanbanColumn::InProgress;
            card.review_note = review_note;
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Append a [`KanbanComment`] to a card and persist atomically.
    ///
    /// The body and author are trimmed; a whitespace-only author is stored as absent.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`, and
    /// [`HermesError::Validation`] when the body is empty, either field contains forbidden
    /// control characters, a field exceeds its character limit, or the card already holds the
    /// maximum number of comments.
    pub fn add_comment(
        &self,
        id: &str,
        body: &str,
        author: Option<&str>,
    ) -> HermesResult<KanbanCard> {
        let body = normalize_comment_body(body)?;
        let author = normalize_comment_author(author)?;
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            if card.comments.len() >= MAX_COMMENTS_PER_CARD {
                return Err(HermesError::Validation(format!(
                    "kanban card '{}' already has {MAX_COMMENTS_PER_CARD} comments",
                    card.id
                )));
            }
            let now = OffsetDateTime::now_utc();
            card.comments.push(KanbanComment {
                author,
                body,
                created_at: now,
            });
            card.updated_at = now;
            Ok(card.clone())
        })
    }

    /// Record a heartbeat timestamp on a card and persist atomically.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`.
    pub fn heartbeat(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let now = OffsetDateTime::now_utc();
            let card = find_card_mut(next, id)?;
            card.last_heartbeat_at = Some(now);
            card.updated_at = now;
            Ok(card.clone())
        })
    }

    /// Add a unidirectional link from card `id` to `target_id` and persist atomically.
    ///
    /// Both cards must exist; linking is idempotent and self-links are rejected.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when either card is absent, and
    /// [`HermesError::Validation`] when `target_id` is blank, too long, contains forbidden
    /// control characters, points at the source card, or the source card already holds the
    /// maximum number of links.
    pub fn link_cards(&self, id: &str, target_id: &str) -> HermesResult<KanbanCard> {
        let target_id = target_id.trim();
        if target_id.is_empty() {
            return Err(HermesError::Validation(
                "kanban link target_id must not be empty".to_owned(),
            ));
        }
        validate_text_chars("linked_card_id", target_id, MAX_LINKED_CARD_ID_CHARS, false)?;
        let target_id = target_id.to_owned();
        self.mutate_locked(|next| {
            if !next.cards.iter().any(|card| card.id == target_id) {
                return Err(HermesError::NotFound(format!("kanban card '{target_id}'")));
            }
            let card = find_card_mut(next, id)?;
            if target_id == card.id {
                return Err(HermesError::Validation(format!(
                    "kanban card '{}' cannot link to itself",
                    card.id
                )));
            }
            if card.linked_card_ids.contains(&target_id) {
                return Ok(card.clone());
            }
            if card.linked_card_ids.len() >= MAX_LINKS_PER_CARD {
                return Err(HermesError::Validation(format!(
                    "kanban card '{}' already has {MAX_LINKS_PER_CARD} linked cards",
                    card.id
                )));
            }
            card.linked_card_ids.push(target_id);
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Mark a card blocked, recording an optional explanation, and persist atomically.
    ///
    /// Adds the `blocked` label idempotently; a whitespace-only `reason` is treated as absent.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`, and
    /// [`HermesError::Validation`] when the reason contains forbidden control characters or
    /// exceeds the 512-character limit, or when the card already carries the maximum number
    /// of labels without a `blocked` one.
    pub fn block_card(&self, id: &str, reason: Option<&str>) -> HermesResult<KanbanCard> {
        let blocked_reason = normalize_blocked_reason(reason)?;
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            if !card.labels.iter().any(|label| is_blocked_label(label)) {
                if card.labels.len() >= MAX_LABELS_PER_CARD {
                    return Err(HermesError::Validation(format!(
                        "kanban card '{id}' already has {} labels; cannot add '{BLOCKED_LABEL}'",
                        card.labels.len()
                    )));
                }
                card.labels.push(BLOCKED_LABEL.to_owned());
            }
            card.blocked_reason = blocked_reason;
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Clear a card's blocked state and persist atomically.
    ///
    /// Removes every case-insensitive `blocked` label and any recorded reason; idempotent for
    /// cards that are not currently blocked.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`.
    pub fn unblock_card(&self, id: &str) -> HermesResult<KanbanCard> {
        self.mutate_locked(|next| {
            let card = find_card_mut(next, id)?;
            card.labels.retain(|label| !is_blocked_label(label));
            card.blocked_reason = None;
            card.updated_at = OffsetDateTime::now_utc();
            Ok(card.clone())
        })
    }

    /// Retrieve one card by ID.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::NotFound`] when no card on the board matches `id`.
    pub fn get_card(&self, id: &str) -> HermesResult<KanbanCard> {
        let board = self.lock_board()?;
        board
            .cards
            .iter()
            .find(|card| card.id == id)
            .cloned()
            .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))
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

fn find_card_mut<'a>(board: &'a mut KanbanBoard, id: &str) -> HermesResult<&'a mut KanbanCard> {
    board
        .cards
        .iter_mut()
        .find(|card| card.id == id)
        .ok_or_else(|| HermesError::NotFound(format!("kanban card '{id}'")))
}

fn is_blocked_label(label: &str) -> bool {
    label.eq_ignore_ascii_case(BLOCKED_LABEL)
}

fn normalize_blocked_reason(reason: Option<&str>) -> HermesResult<Option<String>> {
    let Some(reason) = reason.map(str::trim).filter(|reason| !reason.is_empty()) else {
        return Ok(None);
    };
    validate_text_chars("blocked_reason", reason, MAX_BLOCKED_REASON_BYTES, false)?;
    Ok(Some(reason.to_owned()))
}

fn normalize_optional_text(
    field: &str,
    raw: Option<&str>,
    max_chars: usize,
) -> HermesResult<Option<String>> {
    let Some(value) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    validate_text_chars(field, value, max_chars, true)?;
    Ok(Some(value.to_owned()))
}

fn normalize_comment_body(body: &str) -> HermesResult<String> {
    let body = body.trim();
    if body.is_empty() {
        return Err(HermesError::Validation(
            "kanban comment body must not be empty".to_owned(),
        ));
    }
    validate_text_chars("comment body", body, MAX_COMMENT_CHARS, true)?;
    Ok(body.to_owned())
}

fn normalize_comment_author(author: Option<&str>) -> HermesResult<Option<String>> {
    let Some(author) = author.map(str::trim).filter(|author| !author.is_empty()) else {
        return Ok(None);
    };
    validate_text_chars("comment author", author, MAX_COMMENT_AUTHOR_CHARS, false)?;
    Ok(Some(author.to_owned()))
}

fn validate_text_chars(
    field: &str,
    value: &str,
    max_chars: usize,
    allow_newline: bool,
) -> HermesResult<()> {
    let forbidden = value.chars().any(|character| {
        let allowed_multiline = allow_newline && matches!(character, '\n' | '\r' | '\t');
        (character.is_control() || is_bidi_control(character)) && !allowed_multiline
    });
    if forbidden {
        return Err(HermesError::Validation(format!(
            "kanban card {field} must not contain control or bidirectional characters"
        )));
    }
    validate_chars(field, value, max_chars)
}

const fn is_bidi_control(character: char) -> bool {
    matches!(
        character,
        '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
    )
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
    validate_text_chars("title", &card.title, MAX_TITLE_CHARS, false)?;
    validate_text_chars(
        "description",
        &card.description,
        MAX_DESCRIPTION_CHARS,
        true,
    )?;
    if let Some(assignee) = card.assignee.as_deref() {
        validate_text_chars("assignee", assignee, MAX_ASSIGNEE_CHARS, false)?;
    }
    if let Some(blocked_reason) = card.blocked_reason.as_deref() {
        validate_text_chars(
            "blocked_reason",
            blocked_reason,
            MAX_BLOCKED_REASON_BYTES,
            false,
        )?;
    }
    validate_review_note(card.review_note.as_deref())?;
    validate_comments(&card.comments)?;
    validate_linked_card_ids(card)?;
    if card.labels.len() > MAX_LABELS_PER_CARD {
        return Err(HermesError::Validation(format!(
            "kanban card contains {} labels, exceeding the {MAX_LABELS_PER_CARD}-label limit",
            card.labels.len()
        )));
    }
    for label in &card.labels {
        validate_text_chars("label", label, MAX_LABEL_CHARS, false)?;
    }
    Ok(())
}

fn validate_review_note(review_note: Option<&str>) -> HermesResult<()> {
    let Some(review_note) = review_note else {
        return Ok(());
    };
    if review_note.trim().is_empty() {
        return Err(HermesError::Validation(
            "kanban card review_note must not be empty".to_owned(),
        ));
    }
    validate_text_chars("review_note", review_note, MAX_REVIEW_NOTE_CHARS, true)
}

fn validate_comments(comments: &[KanbanComment]) -> HermesResult<()> {
    if comments.len() > MAX_COMMENTS_PER_CARD {
        return Err(HermesError::Validation(format!(
            "kanban card contains {} comments, exceeding the {MAX_COMMENTS_PER_CARD}-comment limit",
            comments.len()
        )));
    }
    for comment in comments {
        if comment.body.trim().is_empty() {
            return Err(HermesError::Validation(
                "kanban comment body must not be empty".to_owned(),
            ));
        }
        validate_text_chars("comment body", &comment.body, MAX_COMMENT_CHARS, true)?;
        if let Some(author) = comment.author.as_deref() {
            validate_text_chars("comment author", author, MAX_COMMENT_AUTHOR_CHARS, false)?;
        }
    }
    Ok(())
}

fn validate_linked_card_ids(card: &KanbanCard) -> HermesResult<()> {
    if card.linked_card_ids.len() > MAX_LINKS_PER_CARD {
        return Err(HermesError::Validation(format!(
            "kanban card contains {} linked card IDs, exceeding the \
             {MAX_LINKS_PER_CARD}-link limit",
            card.linked_card_ids.len()
        )));
    }
    let mut seen_linked_ids = HashSet::new();
    for linked_id in &card.linked_card_ids {
        if linked_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "kanban linked_card_id must not be empty".to_owned(),
            ));
        }
        validate_text_chars("linked_card_id", linked_id, MAX_LINKED_CARD_ID_CHARS, false)?;
        if linked_id.as_str() == card.id.as_str() {
            return Err(HermesError::Validation(format!(
                "kanban card '{}' cannot link to itself",
                card.id
            )));
        }
        if !seen_linked_ids.insert(linked_id.as_str()) {
            return Err(HermesError::Validation(format!(
                "kanban card linked_card_ids contains duplicate '{linked_id}'"
            )));
        }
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
    let (_, lock_path) = board_lock_path(path);
    acquire_exclusive_lock(&lock_path, "kanban lock file")
}

/// Hermes [`Tool`] exposing persistent Kanban board operations (`list`, `create`, `show`,
/// `move`, `update`, `complete`, `request_review`, `request_changes`, `block`, `unblock`,
/// `comment`, `heartbeat`, `link`, `delete`) under toolset `"kanban"`.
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

    /// Execute one JSON Kanban action without a secret scope.
    ///
    /// Test-only. Production callers run through [`Tool::execute`], which
    /// threads the active [`SecretScope`] into redaction.
    #[cfg(test)]
    pub(crate) fn execute_action(&self, args: &Value) -> HermesResult<ToolResult> {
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
            "create" => self.create_action(args, secrets),
            "move" => {
                let id = required_str(args, "id")?;
                let col_raw = required_str(args, "column")?;
                let column = KanbanColumn::from_str(col_raw)?;
                let card = self.store.move_card(id, column)?;
                card_tool_result("move", card, secrets)
            }
            "update" => self.update_action(args, secrets),
            "delete" => {
                let id = required_str(args, "id")?;
                let card = self.store.delete_card(id)?;
                card_tool_result("delete", card, secrets)
            }
            "show" => {
                let id = required_str(args, "id")?;
                let card = self.store.get_card(id)?;
                card_tool_result("show", card, secrets)
            }
            "complete" => {
                let id = required_str(args, "id")?;
                let card = self.store.complete_card(id)?;
                card_tool_result("complete", card, secrets)
            }
            "request_review" => {
                let id = required_str(args, "id")?;
                let card = self.store.request_review(id)?;
                card_tool_result("request_review", card, secrets)
            }
            "request_changes" => {
                let id = required_str(args, "id")?;
                let note = optional_str(args, "note")?;
                let card = self.store.request_changes(id, note)?;
                card_tool_result("request_changes", card, secrets)
            }
            "block" => {
                let id = required_str(args, "id")?;
                let reason = optional_str(args, "reason")?;
                let card = self.store.block_card(id, reason)?;
                card_tool_result("block", card, secrets)
            }
            "unblock" => {
                let id = required_str(args, "id")?;
                let card = self.store.unblock_card(id)?;
                card_tool_result("unblock", card, secrets)
            }
            "comment" => {
                let id = required_str(args, "id")?;
                let body = required_str(args, "comment")?;
                let author = optional_str(args, "author")?;
                let card = self.store.add_comment(id, body, author)?;
                card_tool_result("comment", card, secrets)
            }
            "heartbeat" => {
                let id = required_str(args, "id")?;
                let card = self.store.heartbeat(id)?;
                card_tool_result("heartbeat", card, secrets)
            }
            "link" => {
                let id = required_str(args, "id")?;
                let target_id = required_str(args, "target_id")?;
                let card = self.store.link_cards(id, target_id)?;
                card_tool_result("link", card, secrets)
            }
            other => Err(HermesError::Validation(format!(
                "unsupported kanban action '{other}' (expected list, create, show, move, \
                 update, delete, complete, request_review, request_changes, block, unblock, \
                 comment, heartbeat, or link)"
            ))),
        }
    }

    fn create_action(
        &self,
        args: &Value,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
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
        let card =
            self.store
                .create_card(title, description, column, priority, assignee, labels)?;
        card_tool_result("create", card, secrets)
    }

    fn update_action(
        &self,
        args: &Value,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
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
        "Manage tasks on a persistent Kanban board (list, show, create, move, update, \
         complete, request_review, request_changes, block, unblock, comment, heartbeat, \
         link, or delete cards)"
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
                    "enum": [
                        "list", "create", "show", "move", "update", "delete", "complete",
                        "request_review", "request_changes", "block", "unblock", "comment",
                        "heartbeat", "link"
                    ]
                },
                "id": {
                    "type": "string",
                    "description": "Card UUID for actions targeting one existing card"
                },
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
                },
                "reason": {
                    "type": "string",
                    "maxLength": MAX_BLOCKED_REASON_BYTES,
                    "description": "Optional reason when blocking a card"
                },
                "note": {
                    "type": "string",
                    "maxLength": MAX_REVIEW_NOTE_CHARS,
                    "description": "Review note recorded when requesting changes"
                },
                "comment": {
                    "type": "string",
                    "maxLength": MAX_COMMENT_CHARS,
                    "description": "Comment body to append to a card"
                },
                "author": {
                    "type": "string",
                    "maxLength": MAX_COMMENT_AUTHOR_CHARS,
                    "description": "Optional comment author"
                },
                "target_id": {
                    "type": "string",
                    "description": "Card UUID to link from the source card"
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
    if let Some(blocked_reason) = card.blocked_reason.as_mut() {
        *blocked_reason = Redactor::redact_text(blocked_reason, secrets);
    }
    if let Some(review_note) = card.review_note.as_mut() {
        *review_note = Redactor::redact_text(review_note, secrets);
    }
    for comment in &mut card.comments {
        if let Some(author) = comment.author.as_mut() {
            *author = Redactor::redact_text(author, secrets);
        }
        comment.body = Redactor::redact_text(&comment.body, secrets);
    }
    for linked_id in &mut card.linked_card_ids {
        *linked_id = Redactor::redact_text(linked_id, secrets);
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
        let now = OffsetDateTime::now_utc();
        KanbanCard {
            id: format!("card-{index:03}"),
            title: format!("Card {index}"),
            description: String::new(),
            column: KanbanColumn::Backlog,
            priority: KanbanPriority::Medium,
            assignee: None,
            labels: Vec::new(),
            blocked_reason: None,
            review_note: None,
            comments: Vec::new(),
            linked_card_ids: Vec::new(),
            last_heartbeat_at: None,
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

    #[tokio::test]
    async fn workflow_actions_run_full_lifecycle_with_secret_redaction() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let tool = KanbanTool::open(&path).unwrap();
        let secret = "hs15-block-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("KANBAN_BLOCK_SECRET", secret).unwrap();
        let secrets = Arc::new(secrets);

        let created = tool
            .execute_with_secrets(
                json!({"action": "create", "title": "Ship feature", "description": "lifecycle"}),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        let created_json: Value = serde_json::from_str(&created.output).unwrap();
        let card_id = created_json["card"]["id"].as_str().unwrap().to_owned();
        assert_eq!(created_json["card"].get("blocked_reason"), None);

        let shown = tool
            .execute_with_secrets(
                json!({"action": "show", "id": card_id}),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        let shown_json: Value = serde_json::from_str(&shown.output).unwrap();
        assert_eq!(shown_json["action"], "show");
        assert_eq!(shown_json["card"]["id"], card_id.as_str());
        assert!(matches!(
            tool.execute_action(&json!({"action": "show", "id": "missing"})),
            Err(HermesError::NotFound(_))
        ));
        assert_validation(tool.execute_action(&json!({"action": "show"})));

        let blocked = tool
            .execute_with_secrets(
                json!({
                    "action": "block",
                    "id": card_id,
                    "reason": format!("waiting on {secret}")
                }),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert!(!blocked.output.contains(secret));
        assert!(blocked.output.contains("[REDACTED]"));
        let blocked_json: Value = serde_json::from_str(&blocked.output).unwrap();
        assert_eq!(blocked_json["action"], "block");
        assert_eq!(blocked_json["card"]["labels"], json!(["blocked"]));
        assert!(
            blocked_json["card"]["blocked_reason"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        let blocked_again = tool
            .execute_with_secrets(
                json!({
                    "action": "block",
                    "id": card_id,
                    "reason": format!("still waiting on {secret}")
                }),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert!(!blocked_again.output.contains(secret));
        let blocked_again_json: Value = serde_json::from_str(&blocked_again.output).unwrap();
        assert_eq!(blocked_again_json["card"]["labels"], json!(["blocked"]));

        let stored = KanbanStore::open(&path)
            .unwrap()
            .get_card(&card_id)
            .unwrap();
        assert_eq!(stored.labels, vec!["blocked".to_owned()]);
        assert_eq!(
            stored.blocked_reason,
            Some(format!("still waiting on {secret}"))
        );

        let unblocked = tool
            .execute_action(&json!({"action": "unblock", "id": card_id}))
            .unwrap();
        assert_eq!(unblocked.metadata["action"], "unblock");
        assert_eq!(unblocked.metadata["card"].get("labels"), None);
        assert_eq!(unblocked.metadata["card"].get("blocked_reason"), None);
        let unblocked_again = tool
            .execute_action(&json!({"action": "unblock", "id": card_id}))
            .unwrap();
        assert_eq!(unblocked_again.metadata["card"].get("labels"), None);
        assert_eq!(unblocked_again.metadata["card"].get("blocked_reason"), None);

        let review = tool
            .execute_action(&json!({"action": "request_review", "id": card_id}))
            .unwrap();
        assert_eq!(review.metadata["action"], "request_review");
        assert_eq!(review.metadata["card"]["column"], "review");

        let reblocked = tool
            .execute_action(&json!({
                "action": "block",
                "id": card_id,
                "reason": "blocked again"
            }))
            .unwrap();
        assert_eq!(reblocked.metadata["card"]["labels"], json!(["blocked"]));
        assert_eq!(
            reblocked.metadata["card"]["blocked_reason"],
            "blocked again"
        );

        let completed = tool
            .execute_action(&json!({"action": "complete", "id": card_id}))
            .unwrap();
        assert_eq!(completed.metadata["action"], "complete");
        assert_eq!(completed.metadata["card"]["column"], "done");
        assert_eq!(completed.metadata["card"].get("labels"), None);
        assert_eq!(completed.metadata["card"].get("blocked_reason"), None);

        let done_card = KanbanStore::open(&path)
            .unwrap()
            .get_card(&card_id)
            .unwrap();
        assert_eq!(done_card.column, KanbanColumn::Done);
        assert_eq!(done_card.labels.len(), 0);
        assert_eq!(done_card.blocked_reason, None);
    }

    #[test]
    fn block_reason_and_label_cap_are_validated() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let card = store
            .create_card(
                "Task",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();

        assert_validation(store.block_card(&card.id, Some("bad\u{7}reason")));
        let too_long = "x".repeat(MAX_BLOCKED_REASON_BYTES + 1);
        assert_validation(store.block_card(&card.id, Some(too_long.as_str())));
        let untouched = store.get_card(&card.id).unwrap();
        assert_eq!(untouched.labels.len(), 0);
        assert_eq!(untouched.blocked_reason, None);

        let blank = store.block_card(&card.id, Some("   ")).unwrap();
        assert_eq!(blank.labels, vec!["blocked".to_owned()]);
        assert_eq!(blank.blocked_reason, None);

        let capped = store
            .create_card(
                "Capped",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                vec!["tag".to_owned(); MAX_LABELS_PER_CARD],
            )
            .unwrap();
        assert_validation(store.block_card(&capped.id, Some("why")));
        assert_eq!(
            store.get_card(&capped.id).unwrap().labels,
            vec!["tag".to_owned(); MAX_LABELS_PER_CARD]
        );

        let mut preblocked_labels = vec!["Blocked".to_owned()];
        preblocked_labels.extend(vec!["tag".to_owned(); MAX_LABELS_PER_CARD - 1]);
        let preblocked = store
            .create_card(
                "Preblocked",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                preblocked_labels,
            )
            .unwrap();
        let blocked = store.block_card(&preblocked.id, Some("why")).unwrap();
        assert_eq!(blocked.labels.len(), MAX_LABELS_PER_CARD);
        assert_eq!(blocked.labels[0], "Blocked");
        assert_eq!(blocked.blocked_reason, Some("why".to_owned()));
    }

    #[test]
    fn blocked_reason_defaults_to_absent_and_round_trips() {
        let legacy = json!({
            "id": "card-001",
            "title": "Legacy card",
            "column": "backlog",
            "priority": "medium",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z"
        });
        let card: KanbanCard = serde_json::from_value(legacy).unwrap();
        assert_eq!(card.blocked_reason, None);
        let serialized = serde_json::to_value(&card).unwrap();
        assert_eq!(serialized.get("blocked_reason"), None);

        let blocked = KanbanCard {
            blocked_reason: Some("waiting on review".to_owned()),
            ..card
        };
        let reserialized = serde_json::to_value(&blocked).unwrap();
        assert_eq!(reserialized["blocked_reason"], "waiting on review");
        let round_tripped: KanbanCard = serde_json::from_value(reserialized).unwrap();
        assert_eq!(
            round_tripped.blocked_reason,
            Some("waiting on review".to_owned())
        );
    }

    #[test]
    fn new_card_fields_default_for_legacy_boards() {
        let legacy = json!({
            "id": "card-001",
            "title": "Legacy card",
            "column": "backlog",
            "priority": "medium",
            "created_at": "2026-12-01T00:00:00Z",
            "updated_at": "2026-12-01T00:00:00Z"
        });
        let card: KanbanCard = serde_json::from_value(legacy).unwrap();
        assert_eq!(card.review_note, None);
        assert_eq!(card.comments.len(), 0);
        assert_eq!(card.linked_card_ids.len(), 0);
        assert_eq!(card.last_heartbeat_at, None);
        let serialized = serde_json::to_value(&card).unwrap();
        for field in [
            "review_note",
            "comments",
            "linked_card_ids",
            "last_heartbeat_at",
        ] {
            assert_eq!(serialized.get(field), None);
        }
    }

    #[test]
    fn request_changes_records_note_and_complete_clears_it() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let store = KanbanStore::open(&path).unwrap();
        let card = store
            .create_card(
                "Review me",
                "",
                KanbanColumn::Review,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();

        let changed = store
            .request_changes(&card.id, Some("  add coverage\nand docs  "))
            .unwrap();
        assert_eq!(changed.column, KanbanColumn::InProgress);
        assert_eq!(
            changed.review_note.as_deref(),
            Some("add coverage\nand docs")
        );
        assert!(changed.updated_at >= card.updated_at);

        let reloaded = KanbanStore::open(&path).unwrap();
        assert_eq!(
            reloaded.get_card(&card.id).unwrap().review_note.as_deref(),
            Some("add coverage\nand docs")
        );

        for character in ['\0', '\u{1b}', '\u{202e}', '\u{200b}', '\u{feff}'] {
            let note = format!("bad{character}note");
            assert_validation(store.request_changes(&card.id, Some(note.as_str())));
        }
        assert_validation(store.request_changes(&card.id, Some("bad\u{7}note")));
        let too_long = "x".repeat(MAX_REVIEW_NOTE_CHARS + 1);
        assert_validation(store.request_changes(&card.id, Some(too_long.as_str())));
        assert_eq!(
            store.get_card(&card.id).unwrap().review_note.as_deref(),
            Some("add coverage\nand docs")
        );

        let completed = store.complete_card(&card.id).unwrap();
        assert_eq!(completed.column, KanbanColumn::Done);
        assert_eq!(completed.review_note, None);
    }

    #[test]
    fn comments_append_validate_and_cap() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let card = store
            .create_card(
                "Comment target",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();

        let commented = store
            .add_comment(&card.id, "  first comment  ", Some(" alice "))
            .unwrap();
        assert_eq!(commented.comments.len(), 1);
        assert_eq!(commented.comments[0].body, "first comment");
        assert_eq!(commented.comments[0].author.as_deref(), Some("alice"));
        assert!(commented.updated_at >= card.updated_at);

        assert_validation(store.add_comment(&card.id, "   ", None));
        assert_validation(store.add_comment(&card.id, "bad\u{7}body", None));
        let too_long = "x".repeat(MAX_COMMENT_CHARS + 1);
        assert_validation(store.add_comment(&card.id, too_long.as_str(), None));
        let long_author = "a".repeat(MAX_COMMENT_AUTHOR_CHARS + 1);
        assert_validation(store.add_comment(&card.id, "body", Some(long_author.as_str())));

        let anonymous = store
            .add_comment(&card.id, "second comment", Some("   "))
            .unwrap();
        assert_eq!(anonymous.comments.len(), 2);
        assert_eq!(anonymous.comments[1].author, None);

        let mut full_card = fixture_card(1);
        full_card.comments = (0..MAX_COMMENTS_PER_CARD)
            .map(|index| KanbanComment {
                author: None,
                body: format!("comment {index}"),
                created_at: OffsetDateTime::now_utc(),
            })
            .collect();
        let capped_path = dir.path().join("capped.json");
        write_board(
            &capped_path,
            &KanbanBoard {
                cards: vec![full_card.clone()],
                ..KanbanBoard::default()
            },
        );
        let capped_store = KanbanStore::open(&capped_path).unwrap();
        assert_validation(capped_store.add_comment(&full_card.id, "overflow", None));
        assert_eq!(
            capped_store.get_card(&full_card.id).unwrap().comments.len(),
            MAX_COMMENTS_PER_CARD
        );
    }

    #[test]
    fn redaction_scrubs_review_notes_comments_and_links() {
        let secret = "hs15e-comment-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("KANBAN_COMMENT_SECRET", secret).unwrap();
        let mut card = fixture_card(0);
        card.review_note = Some(format!("review {secret}"));
        card.comments = vec![KanbanComment {
            author: Some(format!("author {secret}")),
            body: format!("body {secret}"),
            created_at: OffsetDateTime::now_utc(),
        }];
        card.linked_card_ids = vec![format!("card-{secret}")];

        let redacted = redact_card(card, Some(&secrets));
        assert!(!redacted.review_note.unwrap().contains(secret));
        assert!(!redacted.comments[0].body.contains(secret));
        assert!(
            !redacted.comments[0]
                .author
                .as_deref()
                .unwrap()
                .contains(secret)
        );
        assert!(!redacted.linked_card_ids[0].contains(secret));
    }

    #[test]
    fn heartbeat_records_and_advances_timestamps() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let card = store
            .create_card(
                "Heartbeat target",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(card.last_heartbeat_at, None);

        let first = store.heartbeat(&card.id).unwrap();
        let first_heartbeat = first.last_heartbeat_at.unwrap();
        assert_eq!(first.updated_at, first_heartbeat);
        assert!(first_heartbeat >= card.created_at);

        std::thread::sleep(std::time::Duration::from_millis(2));
        let second = store.heartbeat(&card.id).unwrap();
        let second_heartbeat = second.last_heartbeat_at.unwrap();
        assert!(second_heartbeat > first_heartbeat);
        assert!(second.updated_at > first.updated_at);
    }

    #[test]
    fn linking_is_idempotent_and_delete_prunes_dangling_ids() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let source = store
            .create_card(
                "source",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();
        let target = store
            .create_card(
                "target",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();

        let linked = store
            .link_cards(&source.id, &format!("  {}  ", target.id))
            .unwrap();
        assert_eq!(linked.linked_card_ids, vec![target.id.clone()]);
        let linked_again = store.link_cards(&source.id, &target.id).unwrap();
        assert_eq!(linked_again.linked_card_ids.len(), 1);

        assert_validation(store.link_cards(&source.id, &source.id));
        assert_validation(store.link_cards(&source.id, "   "));
        assert!(matches!(
            store.link_cards(&source.id, "missing-card"),
            Err(HermesError::NotFound(_))
        ));
        assert!(matches!(
            store.link_cards("missing-source", &target.id),
            Err(HermesError::NotFound(_))
        ));

        store.delete_card(&target.id).unwrap();
        assert_eq!(store.get_card(&source.id).unwrap().linked_card_ids.len(), 0);
    }

    #[test]
    fn link_count_cap_and_duplicates_are_rejected() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let mut board = fixture_board(0);
        let mut source = fixture_card(100);
        let mut target_ids = Vec::new();
        for index in 0..MAX_LINKS_PER_CARD {
            let target = fixture_card(index);
            target_ids.push(target.id.clone());
            board.cards.push(target);
        }
        source.linked_card_ids = target_ids;
        let overflow_target = fixture_card(101);
        board.cards.push(source.clone());
        board.cards.push(overflow_target.clone());
        write_board(&path, &board);
        let store = KanbanStore::open(&path).unwrap();
        assert_validation(store.link_cards(&source.id, &overflow_target.id));
        assert_eq!(
            store.get_card(&source.id).unwrap().linked_card_ids.len(),
            MAX_LINKS_PER_CARD
        );

        let mut duplicate = fixture_card(200);
        duplicate.linked_card_ids = vec!["card-000".to_owned(); 2];
        let duplicate_path = dir.path().join("duplicate.json");
        write_board(
            &duplicate_path,
            &KanbanBoard {
                cards: vec![duplicate],
                ..KanbanBoard::default()
            },
        );
        assert_validation(KanbanStore::open(&duplicate_path));
    }

    #[test]
    fn blocked_reason_counts_characters_not_bytes() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();
        let card = store
            .create_card(
                "Unicode reason",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();

        let reason = "é".repeat(MAX_BLOCKED_REASON_BYTES);
        assert_eq!(reason.chars().count(), MAX_BLOCKED_REASON_BYTES);
        assert!(reason.len() > MAX_BLOCKED_REASON_BYTES);
        let blocked = store.block_card(&card.id, Some(reason.as_str())).unwrap();
        assert_eq!(blocked.blocked_reason.as_deref(), Some(reason.as_str()));

        let too_long = "é".repeat(MAX_BLOCKED_REASON_BYTES + 1);
        assert_validation(store.block_card(&card.id, Some(too_long.as_str())));
        assert_eq!(
            store.get_card(&card.id).unwrap().blocked_reason.as_deref(),
            Some(reason.as_str())
        );
    }

    #[tokio::test]
    async fn tool_round_trips_new_workflow_actions_with_redaction() {
        let dir = tempdir().unwrap();
        let tool = KanbanTool::open(dir.path().join("kanban.json")).unwrap();
        let secret = "hs15e-action-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("KANBAN_ACTION_SECRET", secret).unwrap();
        let secrets = Arc::new(secrets);

        let created = tool
            .execute_action(&json!({"action": "create", "title": "workflow"}))
            .unwrap();
        let card_id = created.metadata["card"]["id"].as_str().unwrap().to_owned();
        let target = tool
            .execute_action(&json!({"action": "create", "title": "target"}))
            .unwrap();
        let target_id = target.metadata["card"]["id"].as_str().unwrap().to_owned();

        let changed = tool
            .execute_with_secrets(
                json!({
                    "action": "request_changes",
                    "id": card_id,
                    "note": format!("needs {secret}")
                }),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert_eq!(changed.metadata["action"], "request_changes");
        assert_eq!(changed.metadata["card"]["column"], "in_progress");
        assert!(!changed.output.contains(secret));
        assert!(
            changed.metadata["card"]["review_note"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        let commented = tool
            .execute_with_secrets(
                json!({
                    "action": "comment",
                    "id": card_id,
                    "comment": format!("comment {secret}"),
                    "author": secret
                }),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert_eq!(commented.metadata["action"], "comment");
        assert!(!commented.output.contains(secret));
        let comments = commented.metadata["card"]["comments"].as_array().unwrap();
        assert_eq!(comments.len(), 1);
        assert!(comments[0]["body"].as_str().unwrap().contains("[REDACTED]"));
        assert!(
            comments[0]["author"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );

        let heartbeat = tool
            .execute_with_secrets(
                json!({"action": "heartbeat", "id": card_id}),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert_eq!(heartbeat.metadata["action"], "heartbeat");
        assert!(heartbeat.metadata["card"]["last_heartbeat_at"].is_string());
        assert!(!heartbeat.output.contains(secret));

        let linked = tool
            .execute_with_secrets(
                json!({"action": "link", "id": card_id, "target_id": target_id}),
                Arc::clone(&secrets),
            )
            .await
            .unwrap();
        assert_eq!(linked.metadata["action"], "link");
        assert_eq!(
            linked.metadata["card"]["linked_card_ids"],
            json!([target_id])
        );
        assert!(!linked.output.contains(secret));
    }

    #[test]
    fn user_visible_fields_reject_control_and_bidi_characters() {
        let dir = tempdir().unwrap();
        let store = KanbanStore::open(dir.path().join("kanban.json")).unwrap();

        for character in [
            '\0', '\u{1b}', '\u{202e}', '\u{2060}', '\u{206a}', '\u{200b}', '\u{feff}',
        ] {
            assert_validation(store.create_card(
                format!("bad{character}title"),
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            ));
            assert_validation(store.create_card(
                "valid",
                format!("bad{character}body"),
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
                Some(format!("bad{character}assignee")),
                Vec::new(),
            ));
            assert_validation(store.create_card(
                "valid",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                vec![format!("bad{character}label")],
            ));
        }

        assert_validation(store.create_card(
            "line\nbreak",
            "",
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
            Some("line\nbreak".to_owned()),
            Vec::new(),
        ));
        assert_validation(store.create_card(
            "valid",
            "",
            KanbanColumn::Backlog,
            KanbanPriority::Medium,
            None,
            vec!["line\nbreak".to_owned()],
        ));
        assert_eq!(store.board().unwrap().cards.len(), 0);

        let card = store
            .create_card(
                "valid title",
                "line one\nline two",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                Some("alice".to_owned()),
                vec!["backend".to_owned()],
            )
            .unwrap();
        assert_eq!(card.description, "line one\nline two");

        let updated = store
            .update_card(
                &card.id,
                KanbanCardPatch {
                    description: Some("first\nsecond".to_owned()),
                    ..KanbanCardPatch::default()
                },
            )
            .unwrap();
        assert_eq!(updated.description, "first\nsecond");

        assert_validation(store.update_card(
            &card.id,
            KanbanCardPatch {
                title: Some("bad\u{202e}title".to_owned()),
                ..KanbanCardPatch::default()
            },
        ));
        assert_validation(store.update_card(
            &card.id,
            KanbanCardPatch {
                assignee: Some(Some("bad\u{1b}assignee".to_owned())),
                ..KanbanCardPatch::default()
            },
        ));
        assert_validation(store.update_card(
            &card.id,
            KanbanCardPatch {
                labels: Some(vec!["bad\0label".to_owned()]),
                ..KanbanCardPatch::default()
            },
        ));
        assert_validation(store.update_card(
            &card.id,
            KanbanCardPatch {
                description: Some("bad\u{206a}description".to_owned()),
                ..KanbanCardPatch::default()
            },
        ));
    }

    #[test]
    fn legacy_description_tabs_and_crlf_reload_while_strict_fields_reject_controls() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("kanban.json");
        let store = KanbanStore::open(&path).unwrap();
        let description = "first\tcolumn\r\nsecond line";
        let card = store
            .create_card(
                "Legacy body",
                description,
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            )
            .unwrap();
        assert_eq!(card.description, description);

        let body = "comment\tbody\r\nsecond line";
        let commented = store.add_comment(&card.id, body, Some("alice")).unwrap();
        assert_eq!(commented.comments.len(), 1);
        assert_eq!(commented.comments[0].body, body);

        let reloaded = KanbanStore::open(&path).unwrap();
        let loaded = reloaded.get_card(&card.id).unwrap();
        assert_eq!(loaded.description, description);
        assert_eq!(loaded.comments.len(), 1);
        assert_eq!(loaded.comments[0].body, body);

        for character in ['\t', '\r', '\n'] {
            assert_validation(reloaded.create_card(
                format!("bad{character}title"),
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                Vec::new(),
            ));
            assert_validation(reloaded.create_card(
                "valid",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                Some(format!("bad{character}assignee")),
                Vec::new(),
            ));
            assert_validation(reloaded.create_card(
                "valid",
                "",
                KanbanColumn::Backlog,
                KanbanPriority::Medium,
                None,
                vec![format!("bad{character}label")],
            ));
            let reason = format!("bad{character}reason");
            assert_validation(reloaded.block_card(&card.id, Some(reason.as_str())));
            let target = format!("bad{character}id");
            assert_validation(reloaded.link_cards(&card.id, target.as_str()));
        }
    }
}
