//! Redacted JSON trajectory persistence.

#![forbid(unsafe_code)]

use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hermes_core::{HermesResult, Message, SecretScope, SessionId, TokenUsage, ensure_private_dir};
use hermes_security::Redactor;
use serde_json::{Value, json};

/// One redacted trajectory turn ready for persistence.
#[derive(Debug, Clone)]
pub struct TrajectoryTurn {
    /// Session that produced the turn.
    pub session_id: SessionId,
    /// One-based turn number within the session.
    pub turn: usize,
    /// Whether context compression ran during the turn.
    pub compressed: bool,
    /// Turn token accounting.
    pub usage: TokenUsage,
    /// Final assistant response text.
    pub final_response: String,
    /// Snapshot of the transcript after the turn.
    pub messages: Vec<Message>,
}

impl TrajectoryTurn {
    /// Construct a trajectory turn record.
    pub fn new(
        session_id: SessionId,
        turn: usize,
        compressed: bool,
        usage: TokenUsage,
        final_response: String,
        messages: Vec<Message>,
    ) -> Self {
        Self {
            session_id,
            turn,
            compressed,
            usage,
            final_response,
            messages,
        }
    }
}

/// Writes redacted trajectory snapshots beneath a profile directory.
#[derive(Debug, Clone)]
pub struct TrajectoryWriter {
    /// Root directory receiving one JSON file per session.
    root: PathBuf,
}

impl TrajectoryWriter {
    /// Construct a writer rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Borrow the trajectory root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the deterministic file path for a session.
    pub fn path_for(&self, session_id: &SessionId) -> PathBuf {
        self.root.join(format!(
            "trajectory-{}.json",
            sanitize_component(session_id.as_str())
        ))
    }

    /// Persist one turn with every known secret redacted.
    pub fn write_turn(
        &self,
        session_id: &SessionId,
        turn: usize,
        messages: &[Message],
        usage: TokenUsage,
        final_response: &str,
        compressed: bool,
        secrets: &SecretScope,
    ) -> HermesResult<PathBuf> {
        let record = TrajectoryTurn::new(
            session_id.clone(),
            turn,
            compressed,
            usage,
            final_response.to_owned(),
            messages.to_vec(),
        );
        self.write(&record, secrets)
    }

    /// Persist a fully formed trajectory turn atomically.
    pub fn write(&self, turn: &TrajectoryTurn, secrets: &SecretScope) -> HermesResult<PathBuf> {
        ensure_private_dir(&self.root)?;
        let messages = turn
            .messages
            .iter()
            .map(|message| {
                let value = serde_json::to_value(message)?;
                Ok(redact_value(&value, secrets))
            })
            .collect::<HermesResult<Vec<Value>>>()?;
        let record = json!({
            "session_id": turn.session_id.as_str(),
            "turn": turn.turn,
            "compressed": turn.compressed,
            "usage": turn.usage,
            "final_response": Redactor::redact_text(&turn.final_response, Some(secrets)),
            "messages": messages,
        });
        let encoded = serde_json::to_string_pretty(&record)?;
        let path = self.path_for(&turn.session_id);
        let temporary = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4()));
        write_private_file(&temporary, encoded.as_bytes())?;
        std::fs::rename(&temporary, &path)?;
        Ok(path)
    }
}

/// Redact every string inside a JSON value while preserving structure.
///
/// Recursing before serialization ensures secret values containing quotes,
/// backslashes, or newlines cannot corrupt the surrounding JSON document.
fn redact_value(value: &Value, secrets: &SecretScope) -> Value {
    match value {
        Value::String(text) => Value::String(Redactor::redact_text(text, Some(secrets))),
        Value::Array(items) => Value::Array(
            items
                .iter()
                .map(|item| redact_value(item, secrets))
                .collect(),
        ),
        Value::Object(map) => {
            let mut redacted = serde_json::Map::with_capacity(map.len());
            for (key, value) in map {
                let key = Redactor::redact_text(key, Some(secrets));
                redacted.insert(key, redact_value(value, secrets));
            }
            Value::Object(redacted)
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
}

/// Create a new file with owner-only permissions before writing any bytes.
fn write_private_file(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    #[cfg(unix)]
    let mut file = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?
    };
    #[cfg(not(unix))]
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Sanitize a session identifier for use as a single path component.
fn sanitize_component(raw: &str) -> String {
    let mut output = String::with_capacity(raw.len().max(1));
    for character in raw.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            output.push(character);
        } else {
            output.push('_');
        }
    }
    if output.is_empty() {
        "unknown".to_owned()
    } else {
        output
    }
}
