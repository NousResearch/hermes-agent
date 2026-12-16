//! Redacted JSON trajectory persistence.

#![forbid(unsafe_code)]

use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use hermes_core::{
    HermesError, HermesResult, Message, SecretScope, SessionId, TokenUsage, ensure_private_dir,
};
use hermes_security::Redactor;
use serde_json::{Value, json};

/// Maximum serialized byte size of one trajectory JSON record (4 MiB).
const MAX_TRAJECTORY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum byte length of a sanitized session-ID filename component.
///
/// Leaving room for `trajectory-` (11), `.json.tmp.` (10), and a UUID v4 (36)
/// keeps every filename at most 185 bytes, safely below the 255-byte `NAME_MAX`.
const MAX_COMPONENT_BYTES: usize = 128;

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
        let encoded = serialize_pretty_bounded(&record, max_bytes)?;
        ensure_private_dir(&self.root)?;
        let path = self.path_for(&turn.session_id);
        reject_unsafe_target(&path)?;
        let temporary = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4()));
        write_atomic_private(&temporary, &path, &encoded)?;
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

fn serialize_pretty_bounded(value: &Value, max_bytes: usize) -> HermesResult<Vec<u8>> {
    let mut writer = BoundedVecWriter::new(max_bytes);
    if serde_json::to_writer_pretty(&mut writer, value).is_err() {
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
fn write_atomic_private(temporary: &Path, path: &Path, bytes: &[u8]) -> HermesResult<()> {
    let mut guard = write_private_file(temporary, bytes)?;
    std::fs::rename(temporary, path)
        .map_err(|error| sanitize_io_error("rename trajectory file", error.kind()))?;
    guard.disarm();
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
}
