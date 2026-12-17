//! Context compression with deterministic fallback preserving tool-call pairing and index-0 system prompt.

#![forbid(unsafe_code)]

use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};

use hermes_core::{
    CompressionConfig, HermesError, HermesResult, Message, Role, truncate_head_tail,
};
use hermes_providers::types::{ChatRequest, LlmProvider};
use uuid::Uuid;

/// Maximum characters of old transcript retained inside a fallback summary.
const SUMMARY_EXCERPT_CHARS: usize = 4_000;
/// Opening delimiter wrapping every generated context-compression summary.
const COMPRESSED_CONTEXT_OPEN: &str = "<compressed_context>";
/// Closing delimiter wrapping every generated context-compression summary.
const COMPRESSED_CONTEXT_CLOSE: &str = "</compressed_context>";
/// Stable task identifier recorded on context-compression runs across retries.
pub const COMPRESSION_TASK_ID: &str = "compression";
/// Maximum total bytes spilled to archive files during one [`prune_old_tool_results`] call (16 MiB).
pub const MAX_TOOL_ARCHIVE_BYTES: usize = 16 * 1024 * 1024;

/// Result of one proactive [`prune_old_tool_results`] pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Updated transcript with oversized older tool results replaced by compact stubs.
    pub messages: Vec<Message>,
    /// Number of older tool-result messages replaced during this pass.
    pub pruned_count: usize,
    /// Total UTF-8 bytes saved across replaced tool-result messages.
    pub bytes_saved: usize,
    /// Archive files written for spilled tool-result payloads.
    pub archived_paths: Vec<PathBuf>,
}

/// Result of one context-compression pass.
#[derive(Debug, Clone)]
pub struct CompressionOutcome {
    /// Replacement transcript containing the preserved system prompt.
    pub messages: Vec<Message>,
    /// Whether the transcript was actually compacted.
    pub compressed: bool,
    /// Message count before compaction.
    pub before_messages: usize,
    /// Message count after compaction.
    pub after_messages: usize,
    /// Human-readable audit note persisted with the compression record.
    pub note: String,
}

/// Deterministic transcript compactor driven by [`CompressionConfig`].
#[derive(Debug, Clone)]
pub struct ContextCompressor {
    /// Compression thresholds and recent-turn retention.
    config: CompressionConfig,
}

impl ContextCompressor {
    /// Construct a compressor from profile compression settings.
    pub fn new(config: CompressionConfig) -> Self {
        Self { config }
    }

    /// Borrow the active compression settings.
    pub fn config(&self) -> &CompressionConfig {
        &self.config
    }

    /// Estimate prompt tokens as UTF-8 characters divided by four.
    pub fn estimated_tokens(&self, messages: &[Message]) -> usize {
        messages
            .iter()
            .map(|message| {
                let tool_args: usize = message
                    .tool_calls
                    .iter()
                    .map(|call| call.arguments.to_string().chars().count())
                    .sum();
                let chars = message.content.chars().count()
                    + message
                        .reasoning
                        .as_deref()
                        .map_or(0, |reason| reason.chars().count())
                    + tool_args;
                chars.div_ceil(4).max(1)
            })
            .sum()
    }

    /// Return whether the transcript crosses the configured token threshold.
    pub fn should_compress(&self, messages: &[Message], context_window: usize) -> bool {
        if !self.config.enabled || messages.len() <= 2 || context_window == 0 {
            return false;
        }
        let threshold = context_window.saturating_mul(usize::from(self.config.threshold_pct)) / 100;
        self.estimated_tokens(messages) >= threshold
    }

    /// Compress only when thresholds are exceeded; otherwise return an
    /// unchanged clone.
    pub fn compress(&self, messages: &[Message], context_window: usize) -> CompressionOutcome {
        if !self.should_compress(messages, context_window) {
            return Self::unchanged_static(messages, "compression threshold not reached");
        }
        self.compress_deterministic(messages, self.config.keep_recent_turns)
    }

    /// Deterministically compact old turns using a local summary.
    ///
    /// The message at index `0` is copied verbatim when it is a system
    /// prompt. The most recent `keep_recent_turns` user turns are retained,
    /// and a tool result is never separated from its assistant tool call.
    pub fn compress_deterministic(
        &self,
        messages: &[Message],
        keep_recent_turns: usize,
    ) -> CompressionOutcome {
        let Some(start) = Self::recent_start(messages, keep_recent_turns) else {
            return Self::unchanged_static(messages, "no older turns available to compress");
        };
        let summary = Self::render_deterministic_summary(messages, start);
        Self::build_outcome(
            messages,
            start,
            &summary,
            "deterministic fallback summary; recent turns retained",
        )
    }

    /// Attempt provider-assisted summarization, falling back to the
    /// deterministic compactor on non-cancellation provider or empty-summary
    /// failure. Cancellation is propagated to the caller.
    ///
    /// Preserves the stable [`COMPRESSION_TASK_ID`] (`"compression"`) task
    /// identifier in outcome notes and warning diagnostics across retries
    /// (upstream invariant `5163c253e53`).
    pub async fn compress_with_provider(
        &self,
        provider: &dyn LlmProvider,
        model: &str,
        messages: &[Message],
        context_window: usize,
    ) -> HermesResult<CompressionOutcome> {
        let fallback = self.compress(messages, context_window);
        if !fallback.compressed {
            return Ok(tag_compression_task_note(fallback));
        }
        let Some(start) = Self::recent_start(messages, self.config.keep_recent_turns) else {
            return Ok(tag_compression_task_note(fallback));
        };

        let mut transcript = String::new();
        for message in &messages[..start] {
            if message.role == Role::System {
                continue;
            }
            transcript.push_str(role_label(message.role));
            transcript.push_str(": ");
            transcript.push_str(&message.content);
            transcript.push('\n');
        }
        let transcript = truncate_head_tail(&transcript, SUMMARY_EXCERPT_CHARS * 3);
        let request = ChatRequest {
            model: model.to_owned(),
            messages: vec![
                Message::system(
                    "Summarize the earlier agent transcript. Preserve decisions, file paths, \
                     unresolved errors, and any tool-call constraints. Reply with plain text only.",
                ),
                Message::user(transcript),
            ],
            tools: Vec::new(),
            max_tokens: Some(1_024),
            temperature: Some(0.0),
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        };

        match hermes_providers::diagnostics::scope_without_turn_trace(
            provider.complete(&request, None),
        )
        .await
        {
            Ok(response) => {
                let summary = response.message.content.trim();
                if summary.is_empty() {
                    Ok(tag_compression_task_note(fallback))
                } else {
                    let wrapped = wrap_compressed_context(summary);
                    let outcome = Self::build_outcome(
                        messages,
                        start,
                        &wrapped,
                        "provider-assisted summary; recent turns retained [task=compression]",
                    );
                    if outcome.compressed {
                        Ok(outcome)
                    } else {
                        Ok(tag_compression_task_note(fallback))
                    }
                }
            }
            Err(error @ HermesError::Cancelled(_)) => Err(error),
            Err(_) => {
                tracing::warn!(
                    task = COMPRESSION_TASK_ID,
                    "provider compression failed; using deterministic fallback"
                );
                Ok(tag_compression_task_note(fallback))
            }
        }
    }

    /// Build an outcome from a summary and a recent-turn boundary.
    fn build_outcome(
        messages: &[Message],
        start: usize,
        summary: &str,
        note: &str,
    ) -> CompressionOutcome {
        let before_messages = messages.len();
        let system_offset = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        let first_user = messages
            .iter()
            .position(|message| message.role == Role::User);
        // In a single-user tool loop, keep the original request ahead of the
        // compressed summary in a single user turn so providers requiring
        // strict role alternation never see consecutive `Role::User` messages.
        let preserve_initial_user = first_user.filter(|index| {
            *index < start
                && messages
                    .get(start)
                    .is_some_and(|message| message.role == Role::Assistant)
                && !messages[*index + 1..start]
                    .iter()
                    .any(|message| message.role == Role::User)
        });
        let mut output = Vec::with_capacity(before_messages.saturating_sub(start) + 3);
        if system_offset == 1 {
            output.push(messages[0].clone());
        }

        let recent = &messages[start..];
        if let Some(index) = preserve_initial_user {
            let mut initial = messages[index].clone();
            let original = strip_outer_compressed_context_blocks(&initial.content).trim_end();
            if original.is_empty() {
                summary.clone_into(&mut initial.content);
            } else {
                initial.content = format!("{original}\n\n{summary}");
            }
            output.push(initial);
            output.extend(recent.iter().cloned());
        } else if recent.is_empty() {
            output.push(summary_message(messages, start, summary));
        } else if recent[0].role == Role::User {
            let mut first = recent[0].clone();
            let original = strip_outer_compressed_context_blocks(&first.content).trim_start();
            if original.is_empty() {
                summary.clone_into(&mut first.content);
            } else {
                first.content = format!("{summary}\n\n{original}");
            }
            output.push(first);
            output.extend(recent[1..].iter().cloned());
        } else {
            output.push(summary_message(messages, start, summary));
            output.extend(recent.iter().cloned());
        }

        let after_messages = output.len();
        let compressed = !output.is_empty() && after_messages < before_messages;
        if !compressed {
            return Self::unchanged_static(messages, note);
        }
        CompressionOutcome {
            messages: output,
            compressed,
            before_messages,
            after_messages,
            note: note.to_owned(),
        }
    }

    /// Find the first retained message index, adjusted backwards to keep a
    /// tool result together with its assistant tool call.
    ///
    /// Multi-turn transcripts retain the most recent `keep` user turns. A
    /// single-turn transcript with a long assistant/tool loop instead retains
    /// at least `keep * 2` trailing messages, which allows old tool-call pairs
    /// to be summarized without dropping the initial user request.
    fn recent_start(messages: &[Message], keep_recent_turns: usize) -> Option<usize> {
        if messages.len() <= 2 {
            return None;
        }
        let system_offset = usize::from(
            messages
                .first()
                .is_some_and(|message| message.role == Role::System),
        );
        let user_positions: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(index, message)| (message.role == Role::User).then_some(index))
            .collect();
        let keep = keep_recent_turns.max(1);
        let candidate = if user_positions.len() > keep {
            user_positions[user_positions.len() - keep]
        } else {
            messages.len().saturating_sub(keep.saturating_mul(2))
        };
        let mut start = candidate.max(system_offset.saturating_add(1));
        if start >= messages.len()
            || user_positions
                .first()
                .is_some_and(|first_user| start <= *first_user)
        {
            return None;
        }
        while start > system_offset {
            match messages[start].role {
                Role::Tool => {
                    let call_id = messages[start].tool_call_id.as_deref();
                    if let Some(id) = call_id
                        && let Some(owner) = messages[..start].iter().rposition(|message| {
                            message.role == Role::Assistant
                                && message.tool_calls.iter().any(|call| call.id.as_str() == id)
                        })
                    {
                        start = owner;
                        continue;
                    }
                    start = start.saturating_sub(1);
                }
                Role::Assistant | Role::System | Role::User => break,
            }
        }
        (start > system_offset && start < messages.len()).then_some(start)
    }

    /// Render a deterministic summary of everything before `start`.
    fn render_deterministic_summary(messages: &[Message], start: usize) -> String {
        let mut excerpt = String::new();
        let mut tool_calls = 0_usize;
        for message in &messages[..start] {
            if message.role == Role::System {
                continue;
            }
            tool_calls = tool_calls.saturating_add(message.tool_calls.len());
            excerpt.push_str(role_label(message.role));
            excerpt.push_str(": ");
            if message.role == Role::User {
                let stripped = strip_outer_compressed_context_blocks(&message.content);
                if stripped.len() == message.content.len() {
                    excerpt.push_str(&message.content);
                } else {
                    excerpt.push_str(stripped.trim());
                }
            } else {
                excerpt.push_str(&message.content);
            }
            excerpt.push('\n');
            if excerpt.chars().count() > SUMMARY_EXCERPT_CHARS {
                break;
            }
        }
        let excerpt = truncate_head_tail(&excerpt, SUMMARY_EXCERPT_CHARS);
        let body = format!(
            "Earlier conversation compacted: {} messages, {} tool calls.\n{}",
            messages[..start].len(),
            tool_calls,
            excerpt.trim_end_matches('\n')
        );
        wrap_compressed_context(&body)
    }

    /// Return a clone marked as unchanged without borrowing `self`.
    fn unchanged_static(messages: &[Message], note: &str) -> CompressionOutcome {
        CompressionOutcome {
            messages: messages.to_vec(),
            compressed: false,
            before_messages: messages.len(),
            after_messages: messages.len(),
            note: note.to_owned(),
        }
    }
}

/// Escape any `<compressed_context>` or `</compressed_context>` tag (ASCII
/// case-insensitively) so generated summary bodies can never contain raw outer
/// delimiters, even after truncation or nested/malformed input.
fn neutralize_compressed_context_tags(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut cursor = 0;
    while cursor < bytes.len() {
        let rest = &bytes[cursor..];
        if rest.len() >= COMPRESSED_CONTEXT_OPEN.len()
            && rest[..COMPRESSED_CONTEXT_OPEN.len()]
                .eq_ignore_ascii_case(COMPRESSED_CONTEXT_OPEN.as_bytes())
        {
            output.push_str("&lt;");
            output.push_str(&text[cursor + 1..cursor + COMPRESSED_CONTEXT_OPEN.len() - 1]);
            output.push_str("&gt;");
            cursor += COMPRESSED_CONTEXT_OPEN.len();
        } else if rest.len() >= COMPRESSED_CONTEXT_CLOSE.len()
            && rest[..COMPRESSED_CONTEXT_CLOSE.len()]
                .eq_ignore_ascii_case(COMPRESSED_CONTEXT_CLOSE.as_bytes())
        {
            output.push_str("&lt;");
            output.push_str(&text[cursor + 1..cursor + COMPRESSED_CONTEXT_CLOSE.len() - 1]);
            output.push_str("&gt;");
            cursor += COMPRESSED_CONTEXT_CLOSE.len();
        } else {
            let ch_len = text[cursor..].chars().next().map_or(1, char::len_utf8);
            output.push_str(&text[cursor..cursor + ch_len]);
            cursor += ch_len;
        }
    }
    output
}

/// Neutralize delimiter tags in `body` and wrap it in a single
/// `<compressed_context>...</compressed_context>` envelope.
fn wrap_compressed_context(body: &str) -> String {
    let sanitized = neutralize_compressed_context_tags(body);
    format!("{COMPRESSED_CONTEXT_OPEN}\n{sanitized}\n{COMPRESSED_CONTEXT_CLOSE}")
}

/// Strip well-formed leading and/or trailing `<compressed_context>...</compressed_context>`
/// blocks (with no unescaped inner delimiter) while preserving literal or unclosed
/// tags in the remaining message body.
fn strip_outer_compressed_context_blocks(text: &str) -> &str {
    let mut remaining = text;
    while let Some(after_open) = remaining
        .trim_ascii_start()
        .strip_prefix(COMPRESSED_CONTEXT_OPEN)
        && let Some(close_idx) = after_open.find(COMPRESSED_CONTEXT_CLOSE)
        && !after_open[..close_idx].contains(COMPRESSED_CONTEXT_OPEN)
    {
        remaining = after_open[close_idx + COMPRESSED_CONTEXT_CLOSE.len()..].trim_ascii_start();
    }
    while let Some(before_close) = remaining
        .trim_ascii_end()
        .strip_suffix(COMPRESSED_CONTEXT_CLOSE)
        && let Some(open_idx) = before_close.rfind(COMPRESSED_CONTEXT_OPEN)
        && !before_close[open_idx + COMPRESSED_CONTEXT_OPEN.len()..]
            .contains(COMPRESSED_CONTEXT_CLOSE)
    {
        remaining = before_close[..open_idx].trim_ascii_end();
    }
    remaining
}

/// Build a deterministic summary user message using an existing timestamp.
fn summary_message(messages: &[Message], start: usize, summary: &str) -> Message {
    let timestamp = messages
        .get(start.saturating_sub(1))
        .map_or_else(chrono::Utc::now, |message| message.created_at);
    let mut message = Message::user(summary.to_owned());
    message.created_at = timestamp;
    message
}

/// Stable lower-case role label used in summaries.
fn role_label(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

/// Append the stable `compression` task tag when absent from an outcome note.
pub(crate) fn tag_compression_task_note(mut outcome: CompressionOutcome) -> CompressionOutcome {
    if !outcome.note.contains("task=compression") {
        outcome.note.push_str(" [task=compression]");
    }
    outcome
}

/// Proactively replace oversized older [`Role::Tool`] payloads with compact stubs.
///
/// Index `0` (preserving prompt-cache immutability of the system prompt) and the
/// trailing `keep_recent_messages` messages are never modified. For every earlier
/// tool-result message whose `content.len() > max_tool_result_bytes`, `role`,
/// `tool_call_id`, `name`, `reasoning`, `tool_calls`, and `created_at` remain intact
/// so strict tool-call pairing is preserved.
///
/// When `archive_dir` is `Some`, each pruned payload is spilled to an exclusive `0600`
/// `O_NOFOLLOW` file up to [`MAX_TOOL_ARCHIVE_BYTES`] total per call. Missing archive
/// directories are created non-recursively with `0700` permissions on first spill,
/// and existing directories are verified to be non-symlink and owner-only (`mode & 0o077 == 0`)
/// without altering parent permissions. Payloads beyond the per-call archive cap are
/// still pruned in memory without writing additional files.
pub fn prune_old_tool_results(
    messages: &[Message],
    keep_recent_messages: usize,
    max_tool_result_bytes: usize,
    archive_dir: Option<&Path>,
) -> HermesResult<PruneReport> {
    prune_old_tool_results_with_cap(
        messages,
        keep_recent_messages,
        max_tool_result_bytes,
        archive_dir,
        MAX_TOOL_ARCHIVE_BYTES,
    )
}

fn prune_old_tool_results_with_cap(
    messages: &[Message],
    keep_recent_messages: usize,
    max_tool_result_bytes: usize,
    archive_dir: Option<&Path>,
    max_archive_bytes: usize,
) -> HermesResult<PruneReport> {
    let mut archive_dir_ready = match archive_dir {
        Some(dir) => inspect_existing_archive_dir(dir)?,
        None => false,
    };

    let prune_end = messages.len().saturating_sub(keep_recent_messages);
    let mut out = messages.to_vec();
    let mut pruned_count = 0usize;
    let mut bytes_saved = 0usize;
    let mut archived_paths = Vec::new();
    let mut total_archived_bytes = 0usize;

    for (index, message) in out.iter_mut().enumerate().take(prune_end).skip(1) {
        if message.role != Role::Tool || message.content.len() <= max_tool_result_bytes {
            continue;
        }
        let original_bytes = message.content.len();
        let stub = if let Some(dir) = archive_dir
            && total_archived_bytes.saturating_add(original_bytes) <= max_archive_bytes
        {
            if !archive_dir_ready {
                ensure_private_archive_dir(dir)?;
                archive_dir_ready = true;
            }
            let archived_path = write_archived_tool_result(dir, index, message.content.as_bytes())?;
            total_archived_bytes = total_archived_bytes.saturating_add(original_bytes);
            let stub = format!(
                "[tool result pruned: {original_bytes} bytes; archived at {}]",
                archived_path.display()
            );
            archived_paths.push(archived_path);
            stub
        } else {
            format!("[tool result pruned: {original_bytes} bytes]")
        };
        bytes_saved = bytes_saved.saturating_add(original_bytes.saturating_sub(stub.len()));
        message.content = stub;
        pruned_count += 1;
    }

    Ok(PruneReport {
        messages: out,
        pruned_count,
        bytes_saved,
        archived_paths,
    })
}

/// Removes a freshly created archive file if writing or syncing fails.
struct ArchiveFileGuard {
    path: PathBuf,
    armed: bool,
}

impl ArchiveFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ArchiveFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn validate_archive_dir_path(dir: &Path) -> HermesResult<()> {
    if dir.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "archive directory path must not be empty".to_owned(),
        ));
    }
    if dir
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(
            "refusing parent-directory traversal in archive directory".to_owned(),
        ));
    }
    Ok(())
}

fn verify_archive_dir_metadata(meta: &fs::Metadata) -> HermesResult<()> {
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing symlink archive directory".to_owned(),
        ));
    }
    if !meta.is_dir() {
        return Err(HermesError::Validation(
            "archive path is not a directory".to_owned(),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(HermesError::Security(
                "archive directory must be owner-only (mode 0700)".to_owned(),
            ));
        }
    }
    Ok(())
}

fn inspect_existing_archive_dir(dir: &Path) -> HermesResult<bool> {
    validate_archive_dir_path(dir)?;
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            verify_archive_dir_metadata(&meta)?;
            Ok(true)
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect archive directory: {}", error.kind()),
        ))),
    }
}

fn ensure_private_archive_dir(dir: &Path) -> HermesResult<()> {
    validate_archive_dir_path(dir)?;
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(dir) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => {
            return Err(HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("create archive directory: {}", error.kind()),
            )));
        }
    }
    let meta = fs::symlink_metadata(dir).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("inspect archive directory: {}", error.kind()),
        ))
    })?;
    verify_archive_dir_metadata(&meta)
}

fn write_archived_tool_result(dir: &Path, index: usize, bytes: &[u8]) -> HermesResult<PathBuf> {
    let path = dir.join(format!("tool-result-{index}-{}.txt", Uuid::new_v4()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600).custom_flags(unix_nofollow_flag());
    }
    let file = options.open(&path).map_err(|error| {
        HermesError::Io(std::io::Error::new(
            error.kind(),
            format!("create archived tool result: {}", error.kind()),
        ))
    })?;
    let mut guard = ArchiveFileGuard::new(path.clone());
    {
        let mut file = file;
        file.write_all(bytes).map_err(|error| {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("write archived tool result: {}", error.kind()),
            ))
        })?;
        file.sync_all().map_err(|error| {
            HermesError::Io(std::io::Error::new(
                error.kind(),
                format!("sync archived tool result: {}", error.kind()),
            ))
        })?;
    }
    guard.disarm();
    Ok(path)
}

#[cfg(unix)]
const fn unix_nofollow_flag() -> i32 {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    const FLAG: i32 = 0x0100;

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "m68k",
        )
    ))]
    const FLAG: i32 = 0x8000;

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        )
    ))]
    const FLAG: i32 = 0x0002_0000;

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const FLAG: i32 = 0x0002_0000;

    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
        all(
            target_os = "linux",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv32",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64",
            )
        ),
        all(
            target_os = "android",
            any(
                target_arch = "aarch64",
                target_arch = "arm",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
            )
        ),
    )))]
    compile_error!("unsupported Unix target for O_NOFOLLOW");

    FLAG
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::unnecessary_literal_bound)]
mod tests {
    use hermes_core::{TokenUsage, ToolCall};
    use hermes_providers::types::{ChatResponse, ChunkSender};

    use super::*;

    struct StubProvider {
        reply: String,
    }

    #[async_trait::async_trait]
    impl LlmProvider for StubProvider {
        fn name(&self) -> &str {
            "stub"
        }

        async fn complete(
            &self,
            req: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> hermes_core::HermesResult<ChatResponse> {
            Ok(ChatResponse {
                message: Message::assistant(self.reply.clone(), None, Vec::new()),
                usage: TokenUsage::default(),
                finish_reason: "stop".to_owned(),
                model: req.model.clone(),
            })
        }
    }

    fn test_compressor() -> ContextCompressor {
        ContextCompressor::new(CompressionConfig {
            enabled: true,
            threshold_pct: 1,
            keep_recent_turns: 1,
            model: None,
        })
    }

    #[test]
    fn strip_outer_blocks_handles_adjacent_empty_and_preserves_inner_or_unclosed_text() {
        assert_eq!(
            strip_outer_compressed_context_blocks(
                "  <compressed_context>one</compressed_context>\n\n<compressed_context></compressed_context>\n\n  "
            ),
            ""
        );
        assert_eq!(
            strip_outer_compressed_context_blocks(
                "<compressed_context>lead1</compressed_context> <compressed_context>lead2</compressed_context>\n\nα body β\n\n<compressed_context>tail</compressed_context>"
            ),
            "α body β"
        );
        assert_eq!(
            strip_outer_compressed_context_blocks(
                "Explain <compressed_context> in Hermes\n\n<compressed_context>\nsummary\n</compressed_context>"
            ),
            "Explain <compressed_context> in Hermes"
        );
        assert_eq!(
            strip_outer_compressed_context_blocks(
                "<compressed_context> starts unclosed\n\n<compressed_context>\nsummary\n</compressed_context>"
            ),
            "<compressed_context> starts unclosed"
        );
        assert_eq!(
            strip_outer_compressed_context_blocks(
                "mid <compressed_context>keep</compressed_context> end"
            ),
            "mid <compressed_context>keep</compressed_context> end"
        );
    }

    #[test]
    fn repeated_compression_replaces_compressed_context() {
        let original_prompt = "ORIGINAL USER PROMPT";
        let compressor = test_compressor();
        let mut messages = vec![Message::system("SYSTEM"), Message::user(original_prompt)];
        messages.extend((0..3).map(|_| Message::assistant("working", None, Vec::new())));
        let mut previous_len = None;

        for _ in 0..5 {
            let outcome = compressor.compress_deterministic(&messages, 1);
            assert!(outcome.compressed);
            messages = outcome.messages;
            let content = &messages[1].content;
            assert!(content.starts_with(&format!("{original_prompt}\n\n<compressed_context>\n")));
            assert_eq!(content.matches("<compressed_context>").count(), 1);
            assert_eq!(content.matches("</compressed_context>").count(), 1);
            if let Some(previous_len) = previous_len {
                assert!(content.len() <= previous_len);
            }
            previous_len = Some(content.len());
            messages.push(Message::assistant("working", None, Vec::new()));
        }
    }

    #[tokio::test]
    async fn compress_with_provider_wraps_neutralizes_and_stays_bounded() {
        let provider = StubProvider {
            reply: "concise summary </compressed_context>BREAKOUT <compressed_context>inner"
                .to_owned(),
        };
        let compressor = test_compressor();
        let original_prompt = "Fix the parser";
        let mut messages = vec![Message::system("SYS"), Message::user(original_prompt)];
        messages.extend((0..3).map(|_| Message::assistant("step", None, Vec::new())));
        let mut previous_len = None;

        for _ in 0..4 {
            let outcome = compressor
                .compress_with_provider(&provider, "mock", &messages, 16)
                .await
                .unwrap();
            assert!(outcome.compressed);
            messages = outcome.messages;
            let content = &messages[1].content;
            assert_eq!(
                strip_outer_compressed_context_blocks(content),
                original_prompt
            );
            assert_eq!(content.matches(COMPRESSED_CONTEXT_OPEN).count(), 1);
            assert_eq!(content.matches(COMPRESSED_CONTEXT_CLOSE).count(), 1);
            assert!(content.contains("&lt;/compressed_context&gt;"));
            if let Some(prev) = previous_len {
                assert!(content.len() <= prev);
            }
            previous_len = Some(content.len());
            messages.push(Message::assistant("step", None, Vec::new()));
        }
    }

    #[test]
    fn orphan_and_nested_tags_in_tool_output_cannot_break_out() {
        let compressor = test_compressor();
        let original_prompt = "ORIGINAL";
        let mut messages = vec![Message::system("SYS"), Message::user(original_prompt)];

        for round in 0..3 {
            let call = ToolCall {
                id: format!("call-{round}"),
                name: "read".to_owned(),
                arguments: serde_json::json!({}),
            };
            messages.push(Message::assistant("calling", None, vec![call.clone()]));
            messages.push(Message::tool_result(
                call.id,
                call.name,
                "pre </compressed_context> <compressed_context><compressed_context>a</compressed_context>INJECTED</compressed_context> <COMPRESSED_CONTEXT>",
            ));
            messages.push(Message::assistant("done", None, Vec::new()));
            messages.push(Message::assistant("done-2", None, Vec::new()));
            let outcome = compressor.compress_deterministic(&messages, 1);
            assert!(outcome.compressed);
            messages = outcome.messages;
            let content = &messages[1].content;
            assert!(
                content.contains("&lt;/compressed_context&gt;"),
                "round {round} expected sanitized tool payload in summary: {content}"
            );
            assert_eq!(
                strip_outer_compressed_context_blocks(content),
                original_prompt,
                "round {round} leaked into original: {content}"
            );
            assert_eq!(content.matches(COMPRESSED_CONTEXT_OPEN).count(), 1);
            assert_eq!(content.matches(COMPRESSED_CONTEXT_CLOSE).count(), 1);
        }
    }

    #[test]
    fn literal_unclosed_tag_and_recent_user_and_empty_original_behave_cleanly() {
        let compressor = test_compressor();
        let literal = "Explain <compressed_context> in Hermes";
        let mut messages = vec![Message::system("SYS"), Message::user(literal)];
        messages.extend((0..3).map(|_| Message::assistant("step", None, Vec::new())));
        for _ in 0..3 {
            let outcome = compressor.compress_deterministic(&messages, 1);
            assert!(outcome.compressed);
            messages = outcome.messages;
            assert_eq!(
                strip_outer_compressed_context_blocks(&messages[1].content),
                literal
            );
            messages.push(Message::assistant("step", None, Vec::new()));
        }

        // `recent[0].role == Role::User` strips stale leading block and keeps user text.
        let recent_messages = vec![
            Message::system("SYS"),
            Message::user("first"),
            Message::assistant("reply", None, Vec::new()),
            Message::user("<compressed_context>\nstale\n</compressed_context>\n\nsecond prompt"),
        ];
        let outcome = compressor.compress_deterministic(&recent_messages, 1);
        assert!(outcome.compressed);
        let merged = &outcome.messages[1].content;
        assert!(merged.starts_with(COMPRESSED_CONTEXT_OPEN));
        assert!(merged.ends_with("\n\nsecond prompt"));
        assert_eq!(merged.matches(COMPRESSED_CONTEXT_OPEN).count(), 1);
        assert_eq!(
            strip_outer_compressed_context_blocks(merged),
            "second prompt"
        );

        // When `original` is empty (only an outer block), result is just the single new block.
        let empty_orig_messages = vec![
            Message::system("SYS"),
            Message::user("<compressed_context>\nstale\n</compressed_context>"),
            Message::assistant("a1", None, Vec::new()),
            Message::assistant("a2", None, Vec::new()),
            Message::assistant("a3", None, Vec::new()),
        ];
        let outcome = compressor.compress_deterministic(&empty_orig_messages, 1);
        assert!(outcome.compressed);
        let only = &outcome.messages[1].content;
        assert!(only.starts_with(COMPRESSED_CONTEXT_OPEN));
        assert!(only.ends_with(COMPRESSED_CONTEXT_CLOSE));
        assert_eq!(only.matches(COMPRESSED_CONTEXT_OPEN).count(), 1);
        assert_eq!(strip_outer_compressed_context_blocks(only), "");
    }

    #[test]
    fn strip_outer_compressed_context_blocks_handles_adversarial_input_linearly() {
        let payload = "x".repeat(50_000);
        let trailing = format!("{COMPRESSED_CONTEXT_OPEN}{COMPRESSED_CONTEXT_CLOSE}").repeat(500);
        let input = format!("{COMPRESSED_CONTEXT_OPEN}{payload}{trailing}");
        let expected = format!("{COMPRESSED_CONTEXT_OPEN}{payload}");
        assert_eq!(strip_outer_compressed_context_blocks(&input), expected);

        let wrapped = format!(
            "{COMPRESSED_CONTEXT_OPEN}a{COMPRESSED_CONTEXT_CLOSE}\n{COMPRESSED_CONTEXT_OPEN}b{COMPRESSED_CONTEXT_CLOSE}\nbody\n{COMPRESSED_CONTEXT_OPEN}c{COMPRESSED_CONTEXT_CLOSE}"
        );
        assert_eq!(strip_outer_compressed_context_blocks(&wrapped), "body");
    }

    #[test]
    fn prune_old_tool_results_preserves_index_zero_recent_and_pairing() {
        let call = ToolCall {
            id: "c1".to_owned(),
            name: "read".to_owned(),
            arguments: serde_json::json!({}),
        };
        let multibyte = "é".repeat(200);
        let messages = vec![
            Message::system("SYS"),
            Message::assistant("call", None, vec![call]),
            Message::tool_result("c1", "read", "x".repeat(500)),
            Message::tool_result("c2", "read", "short"),
            Message::tool_result("c3", "read", multibyte.as_str()),
            Message::tool_result("c4", "read", "y".repeat(500)),
            Message::user("latest"),
        ];

        let report = prune_old_tool_results(&messages, 2, 100, None).unwrap();
        assert_eq!(report.pruned_count, 2);
        assert!(report.bytes_saved > 0);
        assert_eq!(report.archived_paths.len(), 0);
        assert_eq!(report.messages[0], messages[0]);
        assert_eq!(report.messages[1], messages[1]);
        assert_eq!(report.messages[2].role, Role::Tool);
        assert_eq!(report.messages[2].tool_call_id.as_deref(), Some("c1"));
        assert_eq!(report.messages[2].name.as_deref(), Some("read"));
        assert_eq!(
            report.messages[2].content,
            "[tool result pruned: 500 bytes]"
        );
        assert_eq!(report.messages[3], messages[3]);
        assert_eq!(report.messages[4].tool_call_id.as_deref(), Some("c3"));
        assert_eq!(report.messages[4].name.as_deref(), Some("read"));
        assert_eq!(
            report.messages[4].content,
            format!("[tool result pruned: {} bytes]", multibyte.len())
        );
        assert_eq!(report.messages[5], messages[5]);
        assert_eq!(report.messages[6], messages[6]);

        // Index 0 is never modified even if it is an oversized tool message.
        let tool_at_zero = vec![Message::tool_result("c0", "read", "z".repeat(500))];
        let untouched = prune_old_tool_results(&tool_at_zero, 0, 10, None).unwrap();
        assert_eq!(untouched.pruned_count, 0);
        assert_eq!(untouched.messages[0].content.len(), 500);
    }

    #[test]
    fn prune_old_tool_results_archives_privately_and_enforces_cap() {
        let temp = tempfile::tempdir().unwrap();
        let archive_dir = temp.path().join("archive");
        let payload = "héllo ".repeat(100);
        let messages = vec![
            Message::system("SYS"),
            Message::tool_result("c1", "fetch", payload.as_str()),
            Message::user("now"),
        ];

        let report = prune_old_tool_results(&messages, 1, 64, Some(&archive_dir)).unwrap();
        assert_eq!(report.pruned_count, 1);
        assert_eq!(report.archived_paths.len(), 1);
        let archived = &report.archived_paths[0];
        assert_eq!(fs::read_to_string(archived).unwrap(), payload);
        assert!(report.messages[1].content.contains("archived at "));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&archive_dir).unwrap().permissions().mode();
            let file_mode = fs::metadata(archived).unwrap().permissions().mode();
            assert_eq!(dir_mode & 0o777, 0o700);
            assert_eq!(file_mode & 0o777, 0o600);
        }

        // Exceeding the per-call archive cap still prunes in memory without spilling.
        let capped =
            prune_old_tool_results_with_cap(&messages, 1, 64, Some(&archive_dir), 100).unwrap();
        assert_eq!(capped.pruned_count, 1);
        assert_eq!(capped.archived_paths.len(), 0);
        assert_eq!(
            capped.messages[1].content,
            format!("[tool result pruned: {} bytes]", payload.len())
        );
    }

    #[cfg(unix)]
    #[test]
    fn prune_old_tool_results_rejects_symlink_permissive_and_nested_archive_dir() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let temp = tempfile::tempdir().unwrap();
        let real = temp.path().join("real");
        let link = temp.path().join("link");
        fs::create_dir(&real).unwrap();
        symlink(&real, &link).unwrap();

        let messages = vec![
            Message::system("SYS"),
            Message::tool_result("c1", "fetch", "x".repeat(200)),
            Message::user("now"),
        ];

        assert!(prune_old_tool_results(&messages, 1, 10, Some(&link)).is_err());
        assert!(prune_old_tool_results(&messages, 1, 10_000, Some(&link)).is_err());

        fs::set_permissions(&real, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(prune_old_tool_results(&messages, 1, 10, Some(&real)).is_err());

        let nested = temp.path().join("missing").join("child");
        assert!(prune_old_tool_results(&messages, 1, 10, Some(&nested)).is_err());
    }

    #[tokio::test]
    async fn compress_with_provider_preserves_compression_task_note() {
        let provider = StubProvider {
            reply: "short summary".to_owned(),
        };
        let compressor = test_compressor();
        let messages = vec![
            Message::system("SYS"),
            Message::user("initial request with enough text to compress"),
            Message::assistant("step 1", None, Vec::new()),
            Message::assistant("step 2", None, Vec::new()),
            Message::assistant("step 3", None, Vec::new()),
        ];
        let outcome = compressor
            .compress_with_provider(&provider, "mock", &messages, 16)
            .await
            .unwrap();
        assert!(outcome.compressed);
        assert!(outcome.note.contains("task=compression"));

        let empty_provider = StubProvider {
            reply: String::new(),
        };
        let fallback = compressor
            .compress_with_provider(&empty_provider, "mock", &messages, 16)
            .await
            .unwrap();
        assert!(fallback.note.contains("task=compression"));
    }
}
