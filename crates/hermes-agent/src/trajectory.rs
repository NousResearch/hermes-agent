//! Redacted JSON trajectory persistence.

#![forbid(unsafe_code)]

use std::fs::OpenOptions;
use std::io::{BufRead as _, Read as _, Write as _};
use std::path::{Path, PathBuf};

use hermes_core::{
    HermesError, HermesResult, Message, Role, SecretScope, SessionId, TokenUsage,
    ensure_private_dir,
};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default maximum number of bytes read from one trajectory file (16 MiB).
pub const DEFAULT_MAX_TRAJECTORY_READ_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum number of turns read from one trajectory file.
pub const DEFAULT_MAX_TRAJECTORY_TURNS: usize = 10_000;

/// Maximum byte length of one JSONL trajectory line (4 MiB).
pub const MAX_TRAJECTORY_LINE_BYTES: usize = 4 * 1024 * 1024;

/// ATIF schema version emitted by [`export_atif`].
pub const ATIF_SCHEMA_VERSION: &str = "1.0";

/// Maximum serialized byte size of one trajectory JSON record (4 MiB).
const MAX_TRAJECTORY_BYTES: usize = MAX_TRAJECTORY_LINE_BYTES;

/// Maximum byte length of a sanitized session-ID filename component.
///
/// Leaving room for `trajectory-` (11), `.json.tmp.` (10), and a UUID v4 (36)
/// keeps every filename at most 185 bytes, safely below the 255-byte `NAME_MAX`.
const MAX_COMPONENT_BYTES: usize = 128;

/// One redacted trajectory turn ready for persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Stateless, size-bounded reader for redacted trajectory JSONL files.
#[derive(Debug, Clone, Copy, Default)]
#[must_use]
pub struct TrajectoryReader;

impl TrajectoryReader {
    /// Read every turn from `path` using the default size and turn limits.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when the file exceeds
    /// [`DEFAULT_MAX_TRAJECTORY_READ_BYTES`] or [`DEFAULT_MAX_TRAJECTORY_TURNS`],
    /// [`HermesError::Security`] for symlinks or non-regular files,
    /// [`HermesError::NotFound`] when `path` does not exist, and
    /// [`HermesError::Serialization`] for invalid UTF-8 or malformed JSON.
    pub fn read_file(path: &Path) -> HermesResult<Vec<TrajectoryTurn>> {
        Self::read_file_bounded(
            path,
            DEFAULT_MAX_TRAJECTORY_READ_BYTES,
            DEFAULT_MAX_TRAJECTORY_TURNS,
        )
    }

    /// Read at most `max_turns` turns without consuming more than `max_bytes`.
    ///
    /// Individual lines are capped at [`MAX_TRAJECTORY_LINE_BYTES`], so neither a
    /// single oversized line nor a file that grows while being read can exhaust
    /// memory beyond the configured budget.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Validation`] when either limit is zero, when the
    /// file or one line exceeds its limit, or when the record count exceeds
    /// `max_turns`; [`HermesError::Security`] for symlinks or non-regular files;
    /// [`HermesError::NotFound`] when `path` does not exist; and
    /// [`HermesError::Serialization`] for invalid UTF-8 or malformed JSON.
    pub fn read_file_bounded(
        path: &Path,
        max_bytes: usize,
        max_turns: usize,
    ) -> HermesResult<Vec<TrajectoryTurn>> {
        if max_bytes == 0 {
            return Err(HermesError::Validation(
                "max_bytes must be greater than zero".to_owned(),
            ));
        }
        if max_turns == 0 {
            return Err(HermesError::Validation(
                "max_turns must be greater than zero".to_owned(),
            ));
        }
        let Some((file, metadata)) =
            hermes_core::open_regular_nofollow(path, "trajectory file", false)?
        else {
            return Err(HermesError::NotFound(format!(
                "trajectory file not found: {}",
                path.display()
            )));
        };
        let max_bytes_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if metadata.len() > max_bytes_u64 {
            return Err(HermesError::Validation(
                "trajectory file exceeds maximum size".to_owned(),
            ));
        }

        let mut reader = std::io::BufReader::new(file);
        let mut buf = Vec::new();
        let mut turns = Vec::new();
        let mut total_read: usize = 0;
        let mut line_no: usize = 0;
        loop {
            let remaining = max_bytes.saturating_sub(total_read);
            // At most `MAX_TRAJECTORY_LINE_BYTES + 1` bytes per read, so the
            // reused buffer allocation stays bounded across every line.
            let line_cap = remaining.min(MAX_TRAJECTORY_LINE_BYTES).saturating_add(1);
            let take_limit = u64::try_from(line_cap).unwrap_or(u64::MAX);
            buf.clear();
            let read = reader
                .by_ref()
                .take(take_limit)
                .read_until(b'\n', &mut buf)
                .map_err(|error| sanitize_io_error("read trajectory file", error.kind()))?;
            if read == 0 {
                break;
            }
            total_read = total_read.saturating_add(read);
            line_no = line_no.saturating_add(1);
            if total_read > max_bytes {
                return Err(HermesError::Validation(format!(
                    "trajectory file exceeds maximum size of {max_bytes} bytes"
                )));
            }
            if buf.len() > MAX_TRAJECTORY_LINE_BYTES {
                return Err(HermesError::Validation(format!(
                    "trajectory line {line_no} exceeds maximum size of \
                     {MAX_TRAJECTORY_LINE_BYTES} bytes"
                )));
            }
            let Ok(line) = std::str::from_utf8(&buf) else {
                return Err(HermesError::Serialization(format!(
                    "trajectory line {line_no} is not valid UTF-8"
                )));
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if turns.len() >= max_turns {
                return Err(HermesError::Validation(format!(
                    "trajectory exceeds maximum of {max_turns} turns"
                )));
            }
            let turn = serde_json::from_str::<TrajectoryTurn>(trimmed).map_err(|error| {
                let column = error.column();
                let category = error.classify();
                HermesError::Serialization(format!(
                    "invalid trajectory record on line {line_no}: {category:?} at column {column}"
                ))
            })?;
            turns.push(turn);
        }
        Ok(turns)
    }

    /// Read every recorded turn for `session_id` beneath `base_dir`.
    ///
    /// The path is derived with [`TrajectoryWriter::path_for`], so the session
    /// identifier is sanitized into a single path component.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`TrajectoryReader::read_file`].
    pub fn read_session(base_dir: &Path, session_id: &str) -> HermesResult<Vec<TrajectoryTurn>> {
        let path = TrajectoryWriter::new(base_dir).path_for(&SessionId(session_id.to_owned()));
        Self::read_file(&path)
    }
}

/// Map a transcript role to its standard ShareGPT conversation role.
const fn sharegpt_role(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "human",
        Role::Assistant => "gpt",
        Role::Tool => "tool",
    }
}

/// Convert one transcript message into a redacted ShareGPT conversation entry.
fn sharegpt_message(message: &Message, secrets: Option<&SecretScope>) -> HermesResult<Value> {
    let mut entry = serde_json::Map::with_capacity(4);
    entry.insert(
        "from".to_owned(),
        Value::String(sharegpt_role(message.role).to_owned()),
    );
    entry.insert(
        "value".to_owned(),
        Value::String(Redactor::redact_text(&message.content, secrets)),
    );
    if matches!(message.role, Role::Assistant) && !message.tool_calls.is_empty() {
        let mut calls = serde_json::to_value(&message.tool_calls).map_err(|error| {
            HermesError::Serialization(format!(
                "failed to serialize trajectory tool calls: {error}"
            ))
        })?;
        crate::engine::redact_json_value(&mut calls, secrets);
        entry.insert("tool_calls".to_owned(), calls);
    }
    if matches!(message.role, Role::Tool)
        && let Some(name) = &message.name
    {
        entry.insert(
            "name".to_owned(),
            Value::String(Redactor::redact_text(name, secrets)),
        );
    }
    if matches!(message.role, Role::Tool)
        && let Some(tool_call_id) = &message.tool_call_id
    {
        entry.insert(
            "tool_call_id".to_owned(),
            Value::String(Redactor::redact_text(tool_call_id, secrets)),
        );
    }
    Ok(Value::Object(entry))
}

/// Export trajectory turns as a ShareGPT conversation dataset.
///
/// The result is a JSON array of `{"id", "conversations"}` objects using the
/// standard ShareGPT roles `system`, `human`, `gpt`, and `tool`. Assistant tool
/// calls, tool names, and tool-call identifiers are included when present.
/// Every emitted string is redacted with `secrets`, and the completed document
/// is redacted again before it is returned.
///
/// # Errors
///
/// Returns [`HermesError::Serialization`] when an assistant tool call cannot be
/// encoded as JSON.
pub fn export_sharegpt(
    turns: &[TrajectoryTurn],
    secrets: Option<&SecretScope>,
) -> HermesResult<Value> {
    let mut datasets = Vec::with_capacity(turns.len());
    for turn in turns {
        let session_id = Redactor::redact_text(turn.session_id.as_str(), secrets);
        let mut conversations = Vec::with_capacity(turn.messages.len());
        for message in &turn.messages {
            conversations.push(sharegpt_message(message, secrets)?);
        }
        datasets.push(json!({
            "id": format!("{session_id}:{}", turn.turn),
            "conversations": conversations,
        }));
    }
    let mut out = Value::Array(datasets);
    crate::engine::redact_json_value(&mut out, secrets);
    Ok(out)
}

/// Export trajectory turns inside an ATIF document envelope.
///
/// The result carries [`ATIF_SCHEMA_VERSION`], the turn count, and the turns
/// serialized under `steps`; every string is redacted with `secrets`.
///
/// # Errors
///
/// Returns [`HermesError::Serialization`] when a turn cannot be encoded as JSON.
pub fn export_atif(turns: &[TrajectoryTurn], secrets: Option<&SecretScope>) -> HermesResult<Value> {
    let steps = serde_json::to_value(turns).map_err(|error| {
        HermesError::Serialization(format!("failed to serialize ATIF steps: {error}"))
    })?;
    let mut out = json!({
        "schema_version": ATIF_SCHEMA_VERSION,
        "format": "atif",
        "turn_count": turns.len(),
        "steps": steps,
    });
    crate::engine::redact_json_value(&mut out, secrets);
    Ok(out)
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
        self.write_bounded(turn, secrets, MAX_TRAJECTORY_BYTES)
    }

    fn write_bounded(
        &self,
        turn: &TrajectoryTurn,
        secrets: &SecretScope,
        max_bytes: usize,
    ) -> HermesResult<PathBuf> {
        let messages = turn
            .messages
            .iter()
            .map(serde_json::to_value)
            .collect::<Result<Vec<Value>, _>>()?;
        let mut record = json!({
            "session_id": turn.session_id.as_str(),
            "turn": turn.turn,
            "compressed": turn.compressed,
            "usage": turn.usage,
            "final_response": turn.final_response,
            "messages": messages,
        });
        // The complete record is redacted after assembly so every persisted
        // string — including the session identifier, final response, message
        // contents, and values under sensitive keys such as nested tool-call
        // arguments — is scrubbed in one pass.
        crate::engine::redact_json_value(&mut record, Some(secrets));
        let encoded = serialize_bounded(&record, max_bytes)?;
        ensure_private_dir(&self.root)?;
        let path = self.path_for(&turn.session_id);
        reject_unsafe_target(&path)?;
        let temporary = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4()));
        write_atomic_private(&temporary, &path, &encoded)?;
        Ok(path)
    }
}

/// `io::Write` sink that aborts once the encoded output would exceed `limit` bytes.
struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedVecWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                "serialized trajectory exceeds size limit",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Serialize one trajectory record as a single bounded JSONL line.
fn serialize_bounded(value: &Value, max_bytes: usize) -> HermesResult<Vec<u8>> {
    let mut writer = BoundedVecWriter::new(max_bytes);
    if serde_json::to_writer(&mut writer, value).is_err() {
        if writer.exceeded {
            return Err(HermesError::Validation(format!(
                "trajectory record exceeds the {max_bytes}-byte size limit"
            )));
        }
        return Err(HermesError::Serialization(
            "failed to serialize trajectory record".to_owned(),
        ));
    }
    Ok(writer.buf)
}

/// Removes a freshly created temporary trajectory file unless disarmed after rename.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn sanitize_io_error(action: &str, kind: std::io::ErrorKind) -> HermesError {
    HermesError::Io(std::io::Error::new(kind, format!("{action}: {kind}")))
}

fn reject_unsafe_target(path: &Path) -> HermesResult<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(HermesError::Security(
            "refusing to overwrite symlinked trajectory file".to_owned(),
        )),
        Ok(metadata) if metadata.is_dir() => Err(HermesError::Validation(
            "trajectory target path is a directory".to_owned(),
        )),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(sanitize_io_error("inspect trajectory target", error.kind())),
    }
}

/// Write `bytes` to a newly created `0600` temporary file and rename it to `path`,
/// removing the temporary file if any step fails before rename succeeds.
///
/// After the rename, the parent directory is fsynced so the renamed file is
/// durable across a crash; the file contents were already fsynced before the
/// rename.
fn write_atomic_private(temporary: &Path, path: &Path, bytes: &[u8]) -> HermesResult<()> {
    let mut guard = write_private_file(temporary, bytes)?;
    std::fs::rename(temporary, path)
        .map_err(|error| sanitize_io_error("rename trajectory file", error.kind()))?;
    guard.disarm();
    sync_parent_directory(path)?;
    Ok(())
}

/// POSIX `EBADF`, reported by some filesystems that reject directory fsyncs.
#[cfg(unix)]
const EBADF: i32 = 9;

/// Fsync the parent directory of a just-renamed trajectory file.
///
/// Without this, a crash can lose the rename even though the file bytes were
/// synced. Filesystems that reject directory fsyncs (`EINVAL`) or report
/// stale descriptors (`EBADF`) are tolerated because the rename itself has
/// already succeeded.
fn sync_parent_directory(path: &Path) -> HermesResult<()> {
    #[cfg(unix)]
    {
        let Some(parent) = path.parent() else {
            return Ok(());
        };
        let directory = std::fs::File::open(parent)
            .map_err(|error| sanitize_io_error("open trajectory directory", error.kind()))?;
        if let Err(error) = directory.sync_all() {
            let benign = matches!(
                error.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported
            ) || error.raw_os_error() == Some(EBADF);
            if !benign {
                return Err(sanitize_io_error("sync trajectory directory", error.kind()));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

/// Create a new file with owner-only permissions before writing any bytes.
fn write_private_file(path: &Path, bytes: &[u8]) -> HermesResult<TempFileGuard> {
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|error| sanitize_io_error("create trajectory temp file", error.kind()))?
    };
    #[cfg(not(unix))]
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| sanitize_io_error("create trajectory temp file", error.kind()))?;
    let guard = TempFileGuard::new(path.to_path_buf());
    {
        let mut file = file;
        file.write_all(bytes)
            .map_err(|error| sanitize_io_error("write trajectory temp file", error.kind()))?;
        file.sync_all()
            .map_err(|error| sanitize_io_error("sync trajectory temp file", error.kind()))?;
    }
    Ok(guard)
}

/// Sanitize a session identifier for use as a single bounded path component.
fn sanitize_component(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || matches!(trimmed, "." | "..") {
        return "unknown".to_owned();
    }
    let mut output = String::with_capacity(raw.len().clamp(1, MAX_COMPONENT_BYTES));
    let mut truncated = false;
    for character in raw.chars() {
        if output.len() >= MAX_COMPONENT_BYTES {
            truncated = true;
            break;
        }
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            output.push(character);
        } else {
            output.push('_');
        }
    }
    if truncated {
        const HASH_HEX_LEN: usize = 16;
        let prefix_len = MAX_COMPONENT_BYTES.saturating_sub(HASH_HEX_LEN + 1);
        output.truncate(prefix_len);
        output.push('-');
        let digest = Redactor::sha256_hex(raw.as_bytes());
        let suffix = digest.get(..HASH_HEX_LEN).unwrap_or(digest.as_str());
        output.push_str(suffix);
    }
    if output.is_empty() || matches!(output.as_str(), "." | "..") {
        "unknown".to_owned()
    } else {
        output
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use hermes_core::ToolCall;
    use serde_json::json;

    use super::*;

    fn sample_turn(session_id: &str, final_response: &str) -> TrajectoryTurn {
        TrajectoryTurn::new(
            SessionId(session_id.to_owned()),
            1,
            false,
            TokenUsage::default(),
            final_response.to_owned(),
            vec![Message::user("hello")],
        )
    }

    fn write_turns(path: &Path, turns: &[TrajectoryTurn]) {
        let mut encoded = String::new();
        for turn in turns {
            encoded.push_str(&serde_json::to_string(turn).unwrap());
            encoded.push('\n');
        }
        std::fs::write(path, encoded).unwrap();
    }

    #[test]
    fn reader_round_trips_writer_output_and_skips_blank_lines() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let original = TrajectoryTurn::new(
            SessionId("round-trip".to_owned()),
            3,
            true,
            TokenUsage {
                input_tokens: 11,
                output_tokens: 7,
                ..TokenUsage::default()
            },
            "final response".to_owned(),
            vec![
                Message::system("system prompt"),
                Message::user("hello"),
                Message::assistant("hi", None, Vec::new()),
                Message::tool_result("call-1", "terminal", "output"),
            ],
        );
        let path = writer.write(&original, &secrets).unwrap();
        let encoded = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{encoded}\n\n")).unwrap();

        let loaded = TrajectoryReader::read_file(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        let turn = &loaded[0];
        assert_eq!(turn.session_id, original.session_id);
        assert_eq!(turn.turn, 3);
        assert!(turn.compressed);
        assert_eq!(turn.usage, original.usage);
        assert_eq!(turn.final_response, original.final_response);
        assert_eq!(turn.messages, original.messages);

        let session = TrajectoryReader::read_session(&root, "round-trip").unwrap();
        assert_eq!(session.len(), 1);
        assert_eq!(session[0].messages, original.messages);
    }

    #[cfg(unix)]
    #[test]
    fn read_file_bounded_rejects_symlinked_trajectory() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("trajectory-real.json");
        write_turns(&target, &[sample_turn("real", "ok")]);
        let link = dir.path().join("trajectory-link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = TrajectoryReader::read_file_bounded(&link, 64 * 1024, 10).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error:?}");
    }

    #[test]
    fn read_file_bounded_rejects_oversized_files_and_zero_limits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-big.json");
        write_turns(&path, &[sample_turn("big", "payload")]);
        let encoded_len = std::fs::metadata(&path).unwrap().len();
        assert!(encoded_len > 1);

        let too_small = usize::try_from(encoded_len - 1).unwrap();
        let oversized = TrajectoryReader::read_file_bounded(&path, too_small, 10).unwrap_err();
        assert!(
            matches!(oversized, HermesError::Validation(_)),
            "{oversized:?}"
        );

        let zero_bytes = TrajectoryReader::read_file_bounded(&path, 0, 10).unwrap_err();
        assert!(
            matches!(zero_bytes, HermesError::Validation(_)),
            "{zero_bytes:?}"
        );
        let zero_turns = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 0).unwrap_err();
        assert!(
            matches!(zero_turns, HermesError::Validation(_)),
            "{zero_turns:?}"
        );
    }

    #[test]
    fn read_file_bounded_rejects_excess_turns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-many.json");
        write_turns(
            &path,
            &[sample_turn("many", "one"), sample_turn("many", "two")],
        );

        let error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 1).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("maximum of 1 turns")),
            "{error:?}"
        );
    }

    #[test]
    fn read_file_bounded_rejects_malformed_json_without_echoing_content() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trajectory-bad.json");
        let secret = "sk-live-trajectory-secret";
        std::fs::write(&path, format!("{{\"session_id\":\"{secret}\",\"turn\":1\n")).unwrap();

        let syntax_error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 10).unwrap_err();
        assert!(
            matches!(syntax_error, HermesError::Serialization(_)),
            "{syntax_error:?}"
        );
        assert!(
            !syntax_error.to_string().contains(secret),
            "error must not echo record contents: {syntax_error}"
        );

        let typed = format!(
            "{{\"session_id\":\"ok\",\"turn\":1,\"compressed\":\"{secret}\",\
             \"usage\":{{\"input_tokens\":0,\"output_tokens\":0}},\
             \"final_response\":\"\",\"messages\":[]}}"
        );
        std::fs::write(&path, typed).unwrap();
        let type_error = TrajectoryReader::read_file_bounded(&path, 64 * 1024, 10).unwrap_err();
        assert!(
            matches!(type_error, HermesError::Serialization(_)),
            "{type_error:?}"
        );
        assert!(
            !type_error.to_string().contains(secret),
            "serde type errors must not echo the offending value: {type_error}"
        );
    }

    #[test]
    fn export_helpers_map_roles_and_redact_all_strings() {
        let secret = "hunter2-trajectory-secret";
        let mut secrets = SecretScope::in_memory();
        secrets.set("TRAJECTORY_TOKEN", secret).unwrap();
        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            arguments: json!({
                "command": format!("echo {secret}"),
                "metadata": {"note": format!("note {secret}")},
            }),
        };
        let turn = TrajectoryTurn::new(
            SessionId(format!("session-{secret}")),
            2,
            false,
            TokenUsage::default(),
            format!("final {secret}"),
            vec![
                Message::system(format!("system {secret}")),
                Message::user(format!("human {secret}")),
                Message::assistant(format!("assistant {secret}"), None, vec![call]),
                Message::tool_result("call-1", "terminal", format!("tool {secret}")),
            ],
        );

        let sharegpt = export_sharegpt(std::slice::from_ref(&turn), Some(&secrets)).unwrap();
        let datasets = sharegpt.as_array().unwrap();
        assert_eq!(datasets.len(), 1);
        let id = datasets[0]["id"].as_str().unwrap();
        assert!(id.starts_with("session-"));
        assert!(!id.contains(secret));
        let conversation = datasets[0]["conversations"].as_array().unwrap();
        assert_eq!(conversation.len(), 4);
        assert_eq!(conversation[0]["from"], "system");
        assert_eq!(conversation[1]["from"], "human");
        assert_eq!(conversation[2]["from"], "gpt");
        assert_eq!(conversation[3]["from"], "tool");
        for message in conversation {
            assert!(!message["value"].as_str().unwrap().contains(secret));
        }
        let tool_calls = conversation[2]["tool_calls"].as_array().unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert!(!tool_calls[0]["arguments"].to_string().contains(secret));
        assert!(
            tool_calls[0]["arguments"]["metadata"]["note"]
                .as_str()
                .unwrap()
                .contains("[REDACTED]")
        );
        assert_eq!(conversation[3]["name"], "terminal");
        assert_eq!(conversation[3]["tool_call_id"], "call-1");
        assert!(!sharegpt.to_string().contains(secret));

        let atif = export_atif(std::slice::from_ref(&turn), Some(&secrets)).unwrap();
        assert_eq!(atif["schema_version"], "1.0");
        assert_eq!(atif["format"], "atif");
        assert_eq!(atif["turn_count"], 1);
        let steps = atif["steps"].as_array().unwrap();
        assert_eq!(steps.len(), 1);
        let messages = steps[0]["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 4);
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[1]["role"], "user");
        assert_eq!(messages[2]["role"], "assistant");
        assert_eq!(messages[3]["role"], "tool");
        assert!(!atif.to_string().contains(secret));
    }

    #[test]
    fn sanitize_component_caps_length_and_rejects_special_names() {
        assert_eq!(sanitize_component(""), "unknown");
        assert_eq!(sanitize_component("   "), "unknown");
        assert_eq!(sanitize_component("."), "unknown");
        assert_eq!(sanitize_component(".."), "unknown");
        assert_eq!(sanitize_component("a/b\\c..d"), "a_b_c__d");
        assert_eq!(sanitize_component("éé"), "__");

        let exact = "a".repeat(MAX_COMPONENT_BYTES);
        assert_eq!(sanitize_component(&exact), exact);

        let long_a = format!("{}1", "a".repeat(200));
        let long_b = format!("{}2", "a".repeat(200));
        let san_a = sanitize_component(&long_a);
        let san_b = sanitize_component(&long_b);
        assert_eq!(san_a.len(), MAX_COMPONENT_BYTES);
        assert_eq!(san_b.len(), MAX_COMPONENT_BYTES);
        assert_ne!(san_a, san_b);

        let long_utf8 = sanitize_component(&"é".repeat(300));
        assert_eq!(long_utf8.len(), MAX_COMPONENT_BYTES);
        assert!(long_utf8.is_ascii());
    }

    #[test]
    fn bounded_writer_aborts_before_creating_files_and_guard_cleans_up_on_rename_failure() {
        let mut bounded = BoundedVecWriter::new(16);
        assert!(bounded.write_all(b"1234567890").is_ok());
        assert!(bounded.write_all(b"1234567").is_err());
        assert!(bounded.exceeded);
        assert_eq!(bounded.buf.len(), 10);

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("trajectories");
        let writer = TrajectoryWriter::new(&root);
        let secrets = SecretScope::in_memory();
        let oversized = sample_turn("big", &"x".repeat(512));
        let err = writer.write_bounded(&oversized, &secrets, 128).unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err:?}");
        assert!(!root.exists(), "oversized record must not create directory");

        // Force `rename` failure by pointing target at an existing directory; temp file is removed.
        std::fs::create_dir_all(&root).unwrap();
        let target_dir = root.join("trajectory-dir.json");
        std::fs::create_dir(&target_dir).unwrap();
        let temp = root.join("trajectory-dir.json.tmp.test");
        let rename_err = write_atomic_private(&temp, &target_dir, b"{}").unwrap_err();
        assert!(matches!(rename_err, HermesError::Io(_)), "{rename_err:?}");
        assert!(
            !temp.exists(),
            "TempFileGuard must remove orphaned temp file"
        );

        // `write` rejects symlinked target files and directory targets.
        let dir_err = writer
            .write(&sample_turn("dir", "ok"), &secrets)
            .unwrap_err();
        assert!(matches!(dir_err, HermesError::Validation(_)), "{dir_err:?}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let outside = dir.path().join("outside.txt");
            std::fs::write(&outside, "keep").unwrap();
            let link = root.join("trajectory-linked.json");
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            let link_err = writer
                .write(&sample_turn("linked", "ok"), &secrets)
                .unwrap_err();
            assert!(matches!(link_err, HermesError::Security(_)), "{link_err:?}");
            assert_eq!(std::fs::read_to_string(&outside).unwrap(), "keep");

            let written = writer.write(&sample_turn("ok", "hello"), &secrets).unwrap();
            let mode = std::fs::metadata(&written).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn write_bounded_redacts_sensitive_keys_and_session_id_across_record() {
        let fixture = ["scoped-", "trajectory-", "31337"].concat();
        let mut secrets = SecretScope::in_memory();
        secrets.set("TRAJECTORY_SCOPED_SECRET", &fixture).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let writer = TrajectoryWriter::new(dir.path().join("trajectories"));

        let call = ToolCall {
            id: "call-1".to_owned(),
            name: "terminal".to_owned(),
            arguments: json!({
                "command": "echo keep-me",
                "password": "hunter2-plain-value",
                "api_key": "ak-plain-value",
                "metadata": {"token": "tok-plain-value", "note": "kept"},
            }),
        };
        let turn = TrajectoryTurn::new(
            SessionId(fixture.clone()),
            1,
            false,
            TokenUsage::default(),
            format!("final response mentioning {fixture}"),
            vec![
                Message::user(format!("user text with {fixture}")),
                Message::assistant("running tool", None, vec![call]),
            ],
        );

        let path = writer.write(&turn, &secrets).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        assert!(
            !raw.contains(&fixture),
            "record must not contain scoped secret"
        );
        assert!(!raw.contains("hunter2-plain-value"));
        assert!(!raw.contains("ak-plain-value"));
        assert!(!raw.contains("tok-plain-value"));

        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["session_id"], "[REDACTED]");
        assert_eq!(
            parsed["final_response"],
            "final response mentioning [REDACTED]"
        );
        let messages = parsed["messages"].as_array().unwrap();
        assert_eq!(messages[0]["content"], "user text with [REDACTED]");
        let arguments = &messages[1]["tool_calls"][0]["arguments"];
        assert_eq!(arguments["command"], "echo keep-me");
        assert_eq!(arguments["password"], "[REDACTED]");
        assert_eq!(arguments["api_key"], "[REDACTED]");
        assert_eq!(arguments["metadata"]["token"], "[REDACTED]");
        assert_eq!(arguments["metadata"]["note"], "kept");
    }

    #[test]
    fn sync_parent_directory_accepts_real_dirs_and_reports_missing_parents() {
        let dir = tempfile::tempdir().unwrap();
        let existing = dir.path().join("nested");
        std::fs::create_dir(&existing).unwrap();
        assert!(sync_parent_directory(&existing.join("trajectory-x.json")).is_ok());

        #[cfg(unix)]
        {
            let missing = dir.path().join("missing");
            let error = sync_parent_directory(&missing.join("trajectory-x.json")).unwrap_err();
            assert!(matches!(error, HermesError::Io(_)), "{error:?}");
        }
    }
}
