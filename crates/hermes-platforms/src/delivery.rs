//! Outbound delivery plumbing shared by the platform adapters.
//!
//! Four concerns live here:
//!
//! - [`chunk_platform_text`]: UTF-8-boundary-safe, whitespace-aware splitting
//!   of long messages into platform-sized chunks;
//! - [`plan_long_reply`] / [`write_long_reply_attachment`]: bounded Markdown
//!   attachment fallback for replies that exceed a platform's inline limit;
//! - [`DeliveryLedger`]: a bounded, JSON-serializable idempotency ledger keyed
//!   by `(platform, idempotency_key)` that prevents duplicate outbound sends;
//! - [`sniff_media_kind`] / [`validate_media_payload`]: magic-byte media type
//!   detection and executable/HTML polyglot rejection for outbound media
//!   payloads.

use std::collections::{BTreeSet, HashMap};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use hermes_core::{HermesError, HermesResult};
use hermes_security::is_sensitive_home_credential_path;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

/// Maximum number of records retained by a default [`DeliveryLedger`].
pub const MAX_LEDGER_ENTRIES: usize = 10_000;

/// Maximum raw JSON size accepted when restoring a ledger snapshot.
pub const MAX_LEDGER_SNAPSHOT_BYTES: usize = 8 * 1024 * 1024;

/// Baseline maximum number of entries accepted in a ledger snapshot.
pub const MAX_LEDGER_SNAPSHOT_ENTRIES: usize = 100_000;

/// PNG magic bytes.
const PNG_MAGIC: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// JPEG magic bytes.
const JPEG_MAGIC: &[u8] = &[0xFF, 0xD8, 0xFF];
/// GIF87a magic bytes.
const GIF87A_MAGIC: &[u8] = b"GIF87a";
/// GIF89a magic bytes.
const GIF89A_MAGIC: &[u8] = b"GIF89a";
/// RIFF container magic bytes.
const RIFF_MAGIC: &[u8] = b"RIFF";
/// WebP RIFF form identifier at bytes 8..12.
const WEBP_FORM: &[u8] = b"WEBP";
/// WAVE RIFF form identifier at bytes 8..12.
const WAVE_FORM: &[u8] = b"WAVE";
/// PDF magic bytes.
const PDF_MAGIC: &[u8] = b"%PDF-";
/// Ogg container magic bytes.
const OGG_MAGIC: &[u8] = b"OggS";
/// ID3v2 tag magic bytes.
const ID3_MAGIC: &[u8] = b"ID3";
/// ELF object magic bytes.
const ELF_MAGIC: &[u8] = &[0x7F, b'E', b'L', b'F'];
/// Windows PE (and DOS stub) magic bytes.
const MZ_MAGIC: &[u8] = b"MZ";
/// Unix shebang magic bytes.
const SHEBANG_MAGIC: &[u8] = b"#!";
/// Mach-O 32-bit/64-bit (big/little endian) and fat/universal binary magic bytes.
const MACHO_MAGICS: &[&[u8]] = &[
    &[0xFE, 0xED, 0xFA, 0xCE],
    &[0xFE, 0xED, 0xFA, 0xCF],
    &[0xCE, 0xFA, 0xED, 0xFE],
    &[0xCF, 0xFA, 0xED, 0xFE],
    &[0xCA, 0xFE, 0xBA, 0xBE],
    &[0xBE, 0xBA, 0xFE, 0xCA],
];
/// HTML `<html` tag prologue (lowercase; compared ASCII-insensitively).
const HTML_TAG: &[u8] = b"<html";
/// HTML `<script` tag prologue (lowercase; compared ASCII-insensitively).
const SCRIPT_TAG: &[u8] = b"<script";
/// SVG `<svg` tag prologue (lowercase; compared ASCII-insensitively).
const SVG_TAG: &[u8] = b"<svg";
/// XML processing instruction `<?xml` prologue (lowercase; compared ASCII-insensitively).
const XML_TAG: &[u8] = b"<?xml";
/// HTML `<iframe` tag prologue (lowercase; compared ASCII-insensitively).
const IFRAME_TAG: &[u8] = b"<iframe";
/// Active/polyglot markup markers forbidden anywhere inside media payloads.
const FORBIDDEN_MARKUP_TAGS: &[&[u8]] = &[HTML_TAG, SCRIPT_TAG, SVG_TAG, XML_TAG, IFRAME_TAG];

/// Split `text` into chunks of at most `max_chars` characters without ever
/// splitting a UTF-8 character or panicking on emoji and other multi-byte
/// input.
///
/// Splitting prefers semantic boundaries: the last newline inside each window
/// wins, then any whitespace, and only completely unbroken runs are hard-split
/// at exactly `max_chars` characters. Chunks produced by separator breaks have
/// their trailing whitespace trimmed (the separator itself is dropped); hard
/// splits preserve every byte.
///
/// Special cases:
///
/// - empty input yields an empty [`Vec`];
/// - input that already fits yields a single untouched chunk;
/// - `max_chars == 0` cannot split anything, so the input is returned as one
///   chunk rather than panicking or looping;
/// - whitespace-only overflow input may legitimately produce no chunks.
pub fn chunk_platform_text(text: &str, max_chars: usize) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    if max_chars == 0 {
        return vec![text.to_owned()];
    }
    if text.chars().count() <= max_chars {
        return vec![text.to_owned()];
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut start = 0usize;
    while start < text.len() {
        // Byte offset of the last character boundary at most `max_chars`
        // characters ahead of `start`.
        let mut window_end = start;
        for (index, (offset, ch)) in text[start..].char_indices().enumerate() {
            if index >= max_chars {
                break;
            }
            window_end = start + offset + ch.len_utf8();
        }

        if window_end >= text.len() {
            let tail = text[start..].trim_end();
            if !tail.is_empty() {
                chunks.push(tail.to_owned());
            }
            break;
        }

        let window = &text[start..window_end];
        if let Some(newline) = window.rfind('\n') {
            let piece = window[..=newline].trim_end();
            if !piece.is_empty() {
                chunks.push(piece.to_owned());
            }
            start += newline + 1;
        } else if let Some(space) = window.rfind(char::is_whitespace) {
            let piece = window[..space].trim_end();
            if !piece.is_empty() {
                chunks.push(piece.to_owned());
            }
            let space_width = window[space..].chars().next().map_or(1, char::len_utf8);
            start += space + space_width;
        } else {
            chunks.push(window.to_owned());
            start = window_end;
        }
    }
    chunks
}

/// Default maximum number of chunks sent inline before using an attachment.
pub const DEFAULT_MAX_INLINE_CHUNKS: usize = 5;

/// Default maximum number of characters in a long-reply attachment preview.
pub const DEFAULT_LONG_REPLY_PREVIEW_CHARS: usize = 320;

/// Maximum size of a Markdown long-reply attachment (2 MiB).
pub const MAX_LONG_REPLY_BYTES: usize = 2 * 1024 * 1024;

/// MIME content type for Markdown long-reply attachments.
pub const LONG_REPLY_CONTENT_TYPE: &str = "text/markdown; charset=utf-8";

const LONG_REPLY_TRUNCATION_SUFFIX: &str = "\n\n[truncated]";
static LONG_REPLY_STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Delivery plan for a reply, either inline chunks or a Markdown attachment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LongReplyPlan {
    /// Chunks to send inline; empty when the reply is blank.
    Inline(Vec<String>),
    /// Inline preview and Markdown document to send as an attachment.
    Attachment {
        /// Bounded inline excerpt explaining where the full reply is stored.
        preview: String,
        /// Sanitized, single-component filename ending in `.md`.
        filename: String,
        /// MIME type of the attachment bytes.
        content_type: &'static str,
        /// UTF-8 Markdown bytes. Callers must run `Redactor::redact_text` on
        /// the source text before calling [`plan_long_reply`].
        bytes: Vec<u8>,
        /// Whether the source exceeded 2 MiB and was truncated.
        truncated: bool,
    },
}

/// Convert a caller-provided attachment stem into at most 48 safe ASCII bytes.
#[must_use]
pub fn sanitize_attachment_stem(stem: &str) -> String {
    let mut output = String::with_capacity(stem.len().min(48));
    for character in stem.chars() {
        if output.len() >= 48 {
            break;
        }
        if character.is_ascii_alphanumeric() || character == '_' {
            output.push(character);
        } else if !output.is_empty() && !output.ends_with('-') {
            output.push('-');
        }
    }
    let sanitized = output.trim_matches('-');
    if sanitized.is_empty() {
        "reply".to_owned()
    } else {
        sanitized.to_owned()
    }
}

/// Plan inline delivery or a Markdown attachment fallback for a long reply.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] when either chunk limit is zero.
pub fn plan_long_reply(
    text: &str,
    max_chunk_chars: usize,
    max_inline_chunks: usize,
    filename_stem: &str,
) -> HermesResult<LongReplyPlan> {
    if max_chunk_chars == 0 {
        return Err(HermesError::Validation(
            "maximum chunk characters must be greater than zero".to_owned(),
        ));
    }
    if max_inline_chunks == 0 {
        return Err(HermesError::Validation(
            "maximum inline chunks must be greater than zero".to_owned(),
        ));
    }
    if text.trim().is_empty() {
        return Ok(LongReplyPlan::Inline(Vec::new()));
    }

    let chunks = chunk_platform_text(text, max_chunk_chars);
    if chunks.len() <= max_inline_chunks {
        return Ok(LongReplyPlan::Inline(chunks));
    }

    let stem = sanitize_attachment_stem(filename_stem);
    let filename = format!("{stem}.md");
    let (bytes, truncated) = long_reply_attachment_bytes(text);
    let preview = long_reply_preview(text, max_chunk_chars, &filename, truncated);
    Ok(LongReplyPlan::Attachment {
        preview,
        filename,
        content_type: LONG_REPLY_CONTENT_TYPE,
        bytes,
        truncated,
    })
}

fn long_reply_attachment_bytes(text: &str) -> (Vec<u8>, bool) {
    if text.len() <= MAX_LONG_REPLY_BYTES {
        return (text.as_bytes().to_vec(), false);
    }
    let budget = MAX_LONG_REPLY_BYTES - LONG_REPLY_TRUNCATION_SUFFIX.len();
    let mut end = budget;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut bytes = Vec::with_capacity(MAX_LONG_REPLY_BYTES);
    bytes.extend_from_slice(&text.as_bytes()[..end]);
    bytes.extend_from_slice(LONG_REPLY_TRUNCATION_SUFFIX.as_bytes());
    (bytes, true)
}

fn long_reply_preview(
    text: &str,
    max_chunk_chars: usize,
    filename: &str,
    truncated: bool,
) -> String {
    let excerpt_limit =
        DEFAULT_LONG_REPLY_PREVIEW_CHARS.min(max_chunk_chars.saturating_sub(48).max(1));
    let excerpt: String = text.trim().chars().take(excerpt_limit).collect();
    let truncation_note = if truncated {
        " (truncated to 2 MiB)"
    } else {
        ""
    };
    let preview = format!("{excerpt}\n\nFull reply attached as `{filename}`{truncation_note}.");
    preview.chars().take(max_chunk_chars).collect()
}

/// Atomically write a private Markdown long-reply attachment in `dir`.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for an invalid filename, oversized
/// payload, or non-directory destination, [`HermesError::Security`] for
/// symlinks, and [`HermesError::Io`] for filesystem failures.
pub fn write_long_reply_attachment(
    dir: &Path,
    filename: &str,
    bytes: &[u8],
) -> HermesResult<PathBuf> {
    if filename.is_empty() || filename.len() > 64 {
        return Err(HermesError::Validation(
            "long-reply filename must contain 1..=64 bytes".to_owned(),
        ));
    }
    let Some(stem) = filename.strip_suffix(".md") else {
        return Err(HermesError::Validation(
            "long-reply filename must end in .md".to_owned(),
        ));
    };
    if stem.is_empty()
        || filename.as_bytes().first() == Some(&b'.')
        || !stem
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "long-reply filename stem must contain only ASCII alphanumerics, _ or -".to_owned(),
        ));
    }
    if bytes.len() > MAX_LONG_REPLY_BYTES {
        return Err(HermesError::Validation(format!(
            "long-reply attachment is {} bytes; the limit is {MAX_LONG_REPLY_BYTES}",
            bytes.len()
        )));
    }

    let directory = std::fs::symlink_metadata(dir).map_err(HermesError::Io)?;
    if directory.file_type().is_symlink() {
        return Err(HermesError::Security(
            "refusing to write a long reply through a symlinked directory".to_owned(),
        ));
    }
    if !directory.is_dir() {
        return Err(HermesError::Validation(
            "long-reply attachment destination is not a directory".to_owned(),
        ));
    }

    let process_id = std::process::id();
    let sequence = LONG_REPLY_STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let staging = dir.join(format!(".long-reply-{process_id}-{sequence}.tmp"));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&staging).map_err(HermesError::Io)?;
    let mut guard = AttachmentStagingGuard::new(staging.clone());
    file.write_all(bytes).map_err(HermesError::Io)?;
    file.sync_all().map_err(HermesError::Io)?;
    drop(file);

    let target = dir.join(filename);
    match std::fs::symlink_metadata(&target) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(HermesError::Security(
                "refusing to replace a symlinked long-reply attachment".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(HermesError::Io(error)),
    }
    std::fs::rename(&staging, &target).map_err(HermesError::Io)?;
    guard.disarm();
    Ok(target)
}

struct AttachmentStagingGuard {
    path: PathBuf,
    armed: bool,
}

impl AttachmentStagingGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for AttachmentStagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Maximum number of `MEDIA:` attachments extracted from one response.
pub const MAX_MEDIA_ATTACHMENTS: usize = 16;

/// Extract `MEDIA:<path>` markers from assistant output.
///
/// Markers are recognized only at the start of a line (after optional
/// horizontal whitespace) or as whitespace-delimited tokens.  Marker lines are
/// removed completely; inline markers have their token removed and surrounding
/// whitespace normalized.  Extracted paths are returned in first-seen order
/// with exact-string deduplication, so `report.png` and `report_1.png` remain
/// distinct.  At most [`MAX_MEDIA_ATTACHMENTS`] paths are returned.
///
/// Empty paths, NUL bytes, control characters, and any `..` path component are
/// rejected at the parser level.  File reads performed for returned paths must
/// still enforce [`hermes_security::PathPolicy`].
pub fn extract_media_markers(text: &str) -> (String, Vec<String>) {
    let mut media = Vec::new();
    let mut seen = BTreeSet::new();
    let mut cleaned = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (content, has_newline) = match line.strip_suffix('\n') {
            Some(content) => (content, true),
            None => (line, false),
        };
        let trimmed = content.trim_start_matches([' ', '\t']);
        if let Some(rest) = trimmed.strip_prefix("MEDIA:") {
            collect_media_path(rest, &mut media, &mut seen);
            continue;
        }
        cleaned.push_str(&extract_inline_media_markers(
            content, &mut media, &mut seen,
        ));
        if has_newline {
            cleaned.push('\n');
        }
    }
    (cleaned, media)
}

/// Remove inline `MEDIA:` tokens from one line and collect their paths.
#[allow(clippy::cognitive_complexity)]
fn extract_inline_media_markers(
    line: &str,
    media: &mut Vec<String>,
    seen: &mut BTreeSet<String>,
) -> String {
    let mut out = String::with_capacity(line.len());
    let mut scan_from = 0usize;
    let mut copy_from = 0usize;
    while scan_from < line.len() {
        let Some(relative) = line[scan_from..].find("MEDIA:") else {
            break;
        };
        let marker = scan_from + relative;
        let token_start = marker == 0
            || line[..marker]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace);
        if !token_start {
            scan_from = marker + "MEDIA:".len();
            continue;
        }
        out.push_str(&line[copy_from..marker]);
        let mut path_start = marker + "MEDIA:".len();
        while let Some(ch) = line[path_start..].chars().next() {
            if ch == ' ' || ch == '\t' {
                path_start += ch.len_utf8();
            } else {
                break;
            }
        }
        let mut path_end = path_start;
        for (offset, ch) in line[path_start..].char_indices() {
            if ch.is_whitespace() {
                break;
            }
            path_end = path_start + offset + ch.len_utf8();
        }
        collect_media_path(&line[path_start..path_end], media, seen);

        while out.ends_with(' ') || out.ends_with('\t') {
            let _ = out.pop();
        }
        let mut tail_start = path_end;
        while let Some(ch) = line[tail_start..].chars().next() {
            if ch == ' ' || ch == '\t' {
                tail_start += ch.len_utf8();
            } else {
                break;
            }
        }
        if !out.is_empty() && tail_start < line.len() {
            out.push(' ');
        }
        copy_from = tail_start;
        scan_from = tail_start;
    }
    out.push_str(&line[copy_from..]);
    out
}

/// Validate one candidate media path and record it once.
fn collect_media_path(raw: &str, media: &mut Vec<String>, seen: &mut BTreeSet<String>) {
    let Some(path) = clean_media_path(raw) else {
        return;
    };
    if media.len() >= MAX_MEDIA_ATTACHMENTS {
        return;
    }
    if seen.insert(path.clone()) {
        media.push(path);
    }
}

/// Trim and validate a `MEDIA:` path without resolving it on disk.
fn clean_media_path(raw: &str) -> Option<String> {
    let path = raw.trim();
    if path.is_empty() {
        return None;
    }
    if path.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return None;
    }
    if path.split(['/', '\\']).any(|component| component == "..") {
        return None;
    }
    Some(path.to_owned())
}

/// Filter extracted `MEDIA:` markers, removing malformed markers and local
/// paths that resolve to sensitive home credential locations.
///
/// Markers containing NUL, ASCII control characters, or leading/trailing
/// whitespace are dropped. Only `http://` and `https://` URLs
/// (case-insensitive ASCII scheme) are treated as remote URLs; every other URI
/// scheme (`file:`, `ftp://`, `data:`, `javascript:`, ...) is refused. Safe
/// local paths keep their original spelling and first-seen order. `home` is
/// forwarded to [`is_sensitive_home_credential_path`], so callers should pass
/// the resolved home directory when available; `~` prefixes and lexical
/// credential components are refused even when `home` is `None`.
#[must_use]
pub fn filter_safe_media_markers(markers: Vec<String>, home: Option<&Path>) -> Vec<String> {
    markers
        .into_iter()
        .filter(|marker| !is_blocked_media_marker(marker, home))
        .collect()
}

/// Extracts `MEDIA:` markers from `text` and drops unsafe or credential targets.
///
/// This is the fail-closed counterpart to [`extract_media_markers`] and
/// [`filter_safe_media_markers`], ensuring callers cannot accidentally forward
/// home-directory credentials, disallowed URI schemes, or control-character
/// markers when resolving outbound media replies.
#[must_use]
pub fn extract_safe_media_markers(text: &str, home: Option<&Path>) -> (String, Vec<String>) {
    let (cleaned, markers) = extract_media_markers(text);
    (cleaned, filter_safe_media_markers(markers, home))
}

fn is_blocked_media_marker(marker: &str, home: Option<&Path>) -> bool {
    if marker != marker.trim() || marker.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return true;
    }
    if is_http_media_url(marker) {
        return false;
    }
    if has_disallowed_uri_scheme(marker) {
        return true;
    }
    is_sensitive_home_credential_path(Path::new(marker), home)
}

fn is_http_media_url(marker: &str) -> bool {
    marker.split_once("://").is_some_and(|(scheme, _)| {
        scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https")
    })
}

fn has_disallowed_uri_scheme(marker: &str) -> bool {
    let Some((scheme, rest)) = marker.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    if !chars.next().is_some_and(|ch| ch.is_ascii_alphabetic()) {
        return false;
    }
    if !chars.all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.')) {
        return false;
    }
    // Windows drive-letter paths such as `C:\chart.png` are local paths.
    if scheme.len() == 1 && rest.starts_with(['/', '\\']) {
        return false;
    }
    true
}

/// Outcome of an outbound delivery attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeliveryStatus {
    /// Accepted for delivery; no platform acknowledgement yet.
    Pending,
    /// The platform acknowledged the send.
    Delivered,
    /// The send failed and may be retried under a fresh idempotency key.
    Failed,
}

/// One idempotent delivery attempt recorded in a [`DeliveryLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryRecord {
    /// Platform label the message was (or would have been) sent on.
    pub platform: String,
    /// Caller-supplied key that uniquely identifies the outbound send.
    pub idempotency_key: String,
    /// Current delivery outcome.
    pub status: DeliveryStatus,
    /// Time at which the record was first claimed.
    #[serde(with = "time::serde::rfc3339")]
    pub recorded_at: OffsetDateTime,
    /// Time of the most recent status transition.
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
}

impl DeliveryRecord {
    /// Create a record stamped with the current UTC time.
    pub fn new(
        platform: impl Into<String>,
        idempotency_key: impl Into<String>,
        status: DeliveryStatus,
    ) -> Self {
        let now = OffsetDateTime::now_utc();
        Self {
            platform: platform.into(),
            idempotency_key: idempotency_key.into(),
            status,
            recorded_at: now,
            updated_at: now,
        }
    }
}

/// JSON serialization shape of a [`DeliveryLedger`] snapshot.
#[derive(Debug, Serialize, Deserialize)]
struct LedgerSnapshot {
    /// Snapshot format version.
    version: u32,
    /// Records in least-recently-used order (oldest first).
    entries: Vec<DeliveryRecord>,
}

/// Current snapshot format version.
const LEDGER_SNAPSHOT_VERSION: u32 = 1;

/// Interior mutable ledger state.
#[derive(Debug, Default)]
struct LedgerState {
    /// Least-recently-used order of `(tick, id)`, oldest first.
    order: BTreeSet<(u64, (String, String))>,
    /// Current recency tick for each retained id.
    last_ticks: HashMap<(String, String), u64>,
    /// Next recency tick to assign.
    next_tick: u64,
    /// Records keyed by `(platform, idempotency_key)`.
    records: HashMap<(String, String), DeliveryRecord>,
}

/// Bounded in-memory/JSON idempotent delivery ledger.
///
/// The ledger prevents duplicate outbound sends: [`DeliveryLedger::claim`]
/// records a `(platform, idempotency_key)` pair and reports whether this is
/// the first claim. Entries are kept least-recently-used-first and the oldest
/// entry is evicted once [`MAX_LEDGER_ENTRIES`] (or an explicit capacity) is
/// exceeded, so memory stays bounded. All operations take `&self` and are
/// safe to share across threads; lock poisoning never panics.
#[derive(Debug)]
pub struct DeliveryLedger {
    capacity: usize,
    state: RwLock<LedgerState>,
}

impl DeliveryLedger {
    /// Create a ledger with the default [`MAX_LEDGER_ENTRIES`] capacity.
    pub fn new() -> Self {
        Self {
            capacity: MAX_LEDGER_ENTRIES,
            state: RwLock::new(LedgerState::default()),
        }
    }

    /// Create a ledger with an explicit capacity (at least one entry).
    pub fn with_capacity(capacity: usize) -> HermesResult<Self> {
        if capacity == 0 {
            return Err(HermesError::Validation(
                "delivery ledger capacity must be at least one".to_owned(),
            ));
        }
        Ok(Self {
            capacity,
            state: RwLock::new(LedgerState::default()),
        })
    }

    /// Configured maximum number of retained records.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of records currently retained.
    pub fn len(&self) -> usize {
        self.read_state().records.len()
    }

    /// Whether the ledger holds no records.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Claim `(platform, idempotency_key)` for an outbound send.
    ///
    /// Returns `true` exactly once per key: the first claim records a
    /// [`DeliveryStatus::Pending`] entry; every subsequent claim refreshes the
    /// entry's recency and returns `false`, telling the caller the send was
    /// already attempted. Empty platforms or keys are never claimed.
    pub fn claim(&self, platform: &str, idempotency_key: &str) -> bool {
        if platform.trim().is_empty() || idempotency_key.trim().is_empty() {
            return false;
        }
        self.insert_new(platform, idempotency_key, DeliveryStatus::Pending)
    }

    /// Whether `(platform, idempotency_key)` has been claimed or recorded.
    pub fn contains(&self, platform: &str, idempotency_key: &str) -> bool {
        self.read_state()
            .records
            .contains_key(&(platform.to_owned(), idempotency_key.to_owned()))
    }

    /// A copy of the record for `(platform, idempotency_key)`, if any.
    pub fn get(&self, platform: &str, idempotency_key: &str) -> Option<DeliveryRecord> {
        self.read_state()
            .records
            .get(&(platform.to_owned(), idempotency_key.to_owned()))
            .cloned()
    }

    /// Insert or update a record for `(platform, idempotency_key)`.
    ///
    /// New records evict the least-recently-used entry when the ledger is
    /// full; existing records get their status and `updated_at` refreshed and
    /// move to the back of the eviction order.
    pub fn record(
        &self,
        platform: &str,
        idempotency_key: &str,
        status: DeliveryStatus,
    ) -> HermesResult<()> {
        if platform.trim().is_empty() || idempotency_key.trim().is_empty() {
            return Err(HermesError::Validation(
                "delivery ledger platform and idempotency key must not be empty".to_owned(),
            ));
        }
        let mut state = self.write_state();
        let id = (platform.to_owned(), idempotency_key.to_owned());
        if let Some(existing) = state.records.get_mut(&id) {
            existing.status = status;
            existing.updated_at = OffsetDateTime::now_utc();
            touch_order(&mut state, &id);
            return Ok(());
        }
        insert_record(&mut state, self.capacity, platform, idempotency_key, status);
        Ok(())
    }

    /// Update the status of an existing record; returns whether it existed.
    pub fn update_status(
        &self,
        platform: &str,
        idempotency_key: &str,
        status: DeliveryStatus,
    ) -> bool {
        let mut state = self.write_state();
        let id = (platform.to_owned(), idempotency_key.to_owned());
        let Some(existing) = state.records.get_mut(&id) else {
            return false;
        };
        existing.status = status;
        existing.updated_at = OffsetDateTime::now_utc();
        touch_order(&mut state, &id);
        true
    }

    /// Snapshot of all records in least-recently-used order (oldest first).
    pub fn records(&self) -> Vec<DeliveryRecord> {
        let state = self.read_state();
        state
            .order
            .iter()
            .filter_map(|(_, id)| state.records.get(id).cloned())
            .collect()
    }

    /// Serialize the ledger to JSON for durable storage.
    pub fn to_json(&self) -> HermesResult<String> {
        let snapshot = LedgerSnapshot {
            version: LEDGER_SNAPSHOT_VERSION,
            entries: self.records(),
        };
        serde_json::to_string(&snapshot)
            .map_err(|error| HermesError::Serialization(error.to_string()))
    }

    /// Restore a ledger from [`DeliveryLedger::to_json`] output with the
    /// default capacity.
    pub fn from_json(json: &str) -> HermesResult<Self> {
        Self::from_json_with_capacity(json, MAX_LEDGER_ENTRIES)
    }

    /// Restore a ledger from [`DeliveryLedger::to_json`] output with an
    /// explicit capacity; entries beyond the capacity are evicted
    /// oldest-first.
    pub fn from_json_with_capacity(json: &str, capacity: usize) -> HermesResult<Self> {
        if json.len() > MAX_LEDGER_SNAPSHOT_BYTES {
            return Err(HermesError::Validation(format!(
                "delivery ledger snapshot is {} bytes; the limit is {MAX_LEDGER_SNAPSHOT_BYTES}",
                json.len()
            )));
        }
        let snapshot: LedgerSnapshot = serde_json::from_str(json)
            .map_err(|error| HermesError::Serialization(error.to_string()))?;
        if snapshot.version != LEDGER_SNAPSHOT_VERSION {
            return Err(HermesError::Validation(format!(
                "unsupported delivery ledger snapshot version {}; expected {LEDGER_SNAPSHOT_VERSION}",
                snapshot.version
            )));
        }
        let max_entries = MAX_LEDGER_SNAPSHOT_ENTRIES.max(capacity.max(1).saturating_mul(4));
        if snapshot.entries.len() > max_entries {
            return Err(HermesError::Validation(format!(
                "delivery ledger snapshot contains {} entries; the limit is {max_entries}",
                snapshot.entries.len()
            )));
        }
        let ledger = Self::with_capacity(capacity)?;
        {
            let mut state = ledger.write_state();
            for entry in snapshot.entries {
                if entry.platform.trim().is_empty() || entry.idempotency_key.trim().is_empty() {
                    return Err(HermesError::Serialization(
                        "ledger snapshot contains an entry with an empty platform or idempotency key"
                            .to_owned(),
                    ));
                }
                let id = (entry.platform.clone(), entry.idempotency_key.clone());
                if state.records.contains_key(&id) {
                    let _ = state.records.insert(id.clone(), entry);
                    touch_order(&mut state, &id);
                    continue;
                }
                insert_record(
                    &mut state,
                    capacity,
                    &entry.platform,
                    &entry.idempotency_key,
                    entry.status,
                );
                if let Some(existing) = state.records.get_mut(&id) {
                    existing.recorded_at = entry.recorded_at;
                    existing.updated_at = entry.updated_at;
                }
            }
        }
        Ok(ledger)
    }

    /// Acquire the state for reading, recovering from lock poisoning.
    fn read_state(&self) -> RwLockReadGuard<'_, LedgerState> {
        match self.state.read() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Acquire the state for mutation, recovering from lock poisoning.
    fn write_state(&self) -> RwLockWriteGuard<'_, LedgerState> {
        match self.state.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Record a fresh entry unless the id already exists; reports novelty.
    ///
    /// Callers validate non-empty platforms and keys before calling.
    fn insert_new(&self, platform: &str, idempotency_key: &str, status: DeliveryStatus) -> bool {
        let mut state = self.write_state();
        let id = (platform.to_owned(), idempotency_key.to_owned());
        if state.records.contains_key(&id) {
            touch_order(&mut state, &id);
            return false;
        }
        insert_record(&mut state, self.capacity, platform, idempotency_key, status);
        true
    }
}

impl Default for DeliveryLedger {
    fn default() -> Self {
        Self::new()
    }
}

/// Assign `id` a fresh recency tick and move it to the back of the eviction order.
fn touch_order(state: &mut LedgerState, id: &(String, String)) {
    if let Some(previous_tick) = state.last_ticks.get(id).copied() {
        let _ = state.order.remove(&(previous_tick, id.clone()));
    }
    let tick = state.next_tick;
    state.next_tick = state.next_tick.saturating_add(1);
    let _ = state.last_ticks.insert(id.clone(), tick);
    let _ = state.order.insert((tick, id.clone()));
}

/// Insert a record, evicting the least-recently-used entries to stay bounded.
fn insert_record(
    state: &mut LedgerState,
    capacity: usize,
    platform: &str,
    idempotency_key: &str,
    status: DeliveryStatus,
) {
    while state.records.len() >= capacity {
        let Some((_, oldest)) = state.order.pop_first() else {
            break;
        };
        let _ = state.records.remove(&oldest);
        let _ = state.last_ticks.remove(&oldest);
    }
    let record = DeliveryRecord::new(platform, idempotency_key, status);
    let id = (record.platform.clone(), record.idempotency_key.clone());
    let _ = state.records.insert(id.clone(), record);
    touch_order(state, &id);
}

/// Detected media type of a byte payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaKind {
    /// PNG image (`89 50 4E 47 ...`).
    Png,
    /// JPEG image (`FF D8 FF ...`).
    Jpeg,
    /// GIF image (`GIF87a` / `GIF89a`).
    Gif,
    /// WebP image (RIFF/WEBP).
    Webp,
    /// PDF document (`%PDF-`).
    Pdf,
    /// Ogg container (`OggS`).
    Ogg,
    /// MP3 audio (ID3 tag or MPEG audio frame sync).
    Mp3,
    /// WAV audio (RIFF/WAVE).
    Wav,
    /// Unrecognized payload.
    Unknown,
}

impl MediaKind {
    /// Canonical MIME type for the detected kind.
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
            Self::Pdf => "application/pdf",
            Self::Ogg => "audio/ogg",
            Self::Mp3 => "audio/mpeg",
            Self::Wav => "audio/wav",
            Self::Unknown => "application/octet-stream",
        }
    }
}

/// Detect the media type of `bytes` from magic bytes.
///
/// Detection is prefix-based and never panics on short or empty input.
pub fn sniff_media_kind(bytes: &[u8]) -> MediaKind {
    if bytes.starts_with(PNG_MAGIC) {
        MediaKind::Png
    } else if bytes.starts_with(JPEG_MAGIC) {
        MediaKind::Jpeg
    } else if bytes.starts_with(GIF87A_MAGIC) || bytes.starts_with(GIF89A_MAGIC) {
        MediaKind::Gif
    } else if bytes.len() >= 12 && bytes.starts_with(RIFF_MAGIC) {
        match &bytes[8..12] {
            WEBP_FORM => MediaKind::Webp,
            WAVE_FORM => MediaKind::Wav,
            _ => MediaKind::Unknown,
        }
    } else if bytes.starts_with(PDF_MAGIC) {
        MediaKind::Pdf
    } else if bytes.starts_with(OGG_MAGIC) {
        MediaKind::Ogg
    } else if bytes.starts_with(ID3_MAGIC) || is_mpeg_audio_frame(bytes) {
        MediaKind::Mp3
    } else {
        MediaKind::Unknown
    }
}

/// Whether `bytes` begins with a valid MPEG audio frame header (raw MP3).
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    bytes.len() >= 2
        && bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && (bytes[1] & 0x18) != 0x08
        && (bytes[1] & 0x06) != 0
}

/// Validate an outbound media payload.
///
/// Enforces an allowlist of recognized safe [`MediaKind`] formats (`Png`,
/// `Jpeg`, `Gif`, `Webp`, `Pdf`, `Ogg`, `Mp3`, `Wav` — rejecting
/// [`MediaKind::Unknown`]) and explicitly rejects empty payloads, payloads
/// larger than `max_bytes`, executable/script magic headers (ELF, Windows `MZ`,
/// Mach-O/universal binaries, Unix `#!` shebangs), and any payload containing
/// `<html`, `<script`, `<svg`, `<?xml`, or `<iframe` markup (ASCII
/// case-insensitive). Image and audio payloads that embed such markup deep
/// inside otherwise valid media are rejected too to defeat polyglot attacks.
pub fn validate_media_payload(bytes: &[u8], max_bytes: usize) -> HermesResult<()> {
    if bytes.is_empty() {
        return Err(HermesError::Validation(
            "media payload must not be empty".to_owned(),
        ));
    }
    if bytes.len() > max_bytes {
        return Err(HermesError::Validation(format!(
            "media payload is {} bytes; the limit is {max_bytes}",
            bytes.len()
        )));
    }
    if bytes.starts_with(ELF_MAGIC)
        || bytes.starts_with(MZ_MAGIC)
        || bytes.starts_with(SHEBANG_MAGIC)
        || MACHO_MAGICS.iter().any(|magic| bytes.starts_with(magic))
    {
        return Err(HermesError::Security(
            "media payload looks like an executable or script".to_owned(),
        ));
    }
    if FORBIDDEN_MARKUP_TAGS
        .iter()
        .any(|tag| contains_ascii_ignore_case(bytes, tag))
    {
        return Err(HermesError::Security(
            "media payload contains forbidden HTML, SVG, XML, or script markup".to_owned(),
        ));
    }
    match sniff_media_kind(bytes) {
        MediaKind::Png
        | MediaKind::Jpeg
        | MediaKind::Gif
        | MediaKind::Webp
        | MediaKind::Pdf
        | MediaKind::Ogg
        | MediaKind::Mp3
        | MediaKind::Wav => Ok(()),
        MediaKind::Unknown => Err(HermesError::Security(
            "media payload does not match an allowed media format".to_owned(),
        )),
    }
}

/// ASCII case-insensitive substring search for a lowercase `needle`.
fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|window| {
        window
            .iter()
            .zip(needle)
            .all(|(h, n)| h.to_ascii_lowercase() == *n)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    #[cfg(unix)]
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    use super::*;

    #[test]
    fn plan_long_reply_returns_inline_within_chunk_limit_and_empty_for_blank() {
        assert_eq!(
            plan_long_reply("one\ntwo\nthree", 5, 3, "topic").unwrap(),
            LongReplyPlan::Inline(vec!["one".to_owned(), "two".to_owned(), "three".to_owned()])
        );
        assert_eq!(
            plan_long_reply(" \n\t", 5, 3, "topic").unwrap(),
            LongReplyPlan::Inline(Vec::new())
        );
        assert!(matches!(
            plan_long_reply("text", 0, 1, "topic"),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            plan_long_reply("text", 5, 0, "topic"),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn plan_long_reply_returns_markdown_attachment_when_exceeding_chunk_limit() {
        let text = "🌍 café\n".repeat(100);
        let plan = plan_long_reply(&text, 80, 2, "../Long reply/🌍").unwrap();
        let LongReplyPlan::Attachment {
            preview,
            filename,
            content_type,
            bytes,
            truncated,
        } = plan
        else {
            panic!("expected an attachment plan");
        };
        assert_eq!(filename, "Long-reply.md");
        assert_eq!(content_type, LONG_REPLY_CONTENT_TYPE);
        assert_eq!(bytes, text.as_bytes());
        assert!(!truncated);
        assert!(preview.starts_with("🌍 café"));
        assert!(preview.chars().count() <= 80);

        let narrow = plan_long_reply(&text, 16, 1, "narrow").unwrap();
        let LongReplyPlan::Attachment {
            preview: narrow_preview,
            ..
        } = narrow
        else {
            panic!("expected a narrow attachment plan");
        };
        assert!(narrow_preview.chars().count() <= 16);

        let mut oversized = "a".repeat(MAX_LONG_REPLY_BYTES);
        oversized.push('é');
        let huge = plan_long_reply(&oversized, MAX_LONG_REPLY_BYTES, 1, "huge").unwrap();
        let LongReplyPlan::Attachment {
            bytes: truncated_bytes,
            truncated: was_truncated,
            ..
        } = huge
        else {
            panic!("expected a truncated attachment plan");
        };
        assert!(was_truncated);
        assert!(truncated_bytes.len() <= MAX_LONG_REPLY_BYTES);
        assert!(std::str::from_utf8(&truncated_bytes).is_ok());
        assert!(truncated_bytes.ends_with(LONG_REPLY_TRUNCATION_SUFFIX.as_bytes()));
    }

    #[test]
    fn sanitize_attachment_stem_rejects_traversal_and_falls_back_to_reply() {
        assert_eq!(sanitize_attachment_stem("../../etc/passwd"), "etc-passwd");
        assert_eq!(sanitize_attachment_stem(".hidden"), "hidden");
        assert_eq!(sanitize_attachment_stem(""), "reply");
        assert_eq!(sanitize_attachment_stem("Hello World!!"), "Hello-World");
        assert_eq!(sanitize_attachment_stem(&"a".repeat(100)).len(), 48);
    }

    #[test]
    fn write_long_reply_attachment_enforces_private_write_and_rejects_symlinks_and_bad_names() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let path = write_long_reply_attachment(root, "safe.md", b"# Safe").unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"# Safe");
        #[cfg(unix)]
        assert_eq!(
            std::fs::metadata(root.join("safe.md"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        for filename in ["../x.md", "x.txt", ".md"] {
            assert!(write_long_reply_attachment(root, filename, b"no").is_err());
        }
        let oversized = vec![b'x'; MAX_LONG_REPLY_BYTES + 1];
        assert!(write_long_reply_attachment(root, "large.md", &oversized).is_err());

        #[cfg(unix)]
        {
            let real_dir = root.join("real-dir");
            let linked_dir = root.join("linked-dir");
            std::fs::create_dir(&real_dir).unwrap();
            symlink(&real_dir, &linked_dir).unwrap();
            assert!(write_long_reply_attachment(&linked_dir, "safe.md", b"no").is_err());

            let destination = root.join("destination.md");
            let linked_target = root.join("linked.md");
            std::fs::write(&destination, b"unchanged").unwrap();
            symlink(&destination, &linked_target).unwrap();
            assert!(write_long_reply_attachment(root, "linked.md", b"replace").is_err());
            assert_eq!(std::fs::read(destination).unwrap(), b"unchanged");
        }
    }

    #[test]
    fn chunk_hard_splits_unbroken_text_at_char_boundaries() {
        let chunks = chunk_platform_text("abcdefghij", 4);
        assert_eq!(chunks, vec!["abcd", "efgh", "ij"]);
        assert_eq!(chunks.concat(), "abcdefghij");
    }

    #[test]
    fn chunk_prefers_newline_boundaries() {
        assert_eq!(
            chunk_platform_text("line one\nline two\nline three", 12),
            vec!["line one", "line two", "line three"]
        );
    }

    #[test]
    fn chunk_prefers_whitespace_when_no_newline() {
        assert_eq!(
            chunk_platform_text("alpha beta gamma delta", 10),
            vec!["alpha", "beta", "gamma", "delta"]
        );
    }

    #[test]
    fn chunk_handles_crlf_and_trailing_newlines() {
        assert_eq!(
            chunk_platform_text("one\r\ntwo\r\nthree", 8),
            vec!["one", "two", "three"]
        );
        assert_eq!(chunk_platform_text("abc\n", 2), vec!["ab", "c"]);
    }

    #[test]
    fn chunk_never_splits_multibyte_characters() {
        let text = "😀😃😄😁😆".repeat(3);
        let chunks = chunk_platform_text(&text, 4);
        assert_eq!(chunks.iter().map(|c| c.chars().count()).sum::<usize>(), 15);
        assert!(chunks.iter().all(|c| c.chars().count() <= 4));
        assert!(
            chunks
                .iter()
                .all(|c| c.chars().all(|ch| "😀😃😄😁😆".contains(ch)))
        );
        assert_eq!(chunks.concat(), text);

        let cjk = "中文测试文本".repeat(2);
        let chunks = chunk_platform_text(&cjk, 3);
        assert_eq!(chunks.concat(), cjk);
        assert!(chunks.iter().all(|c| c.chars().count() <= 3));
    }

    #[test]
    fn chunk_edge_cases_do_not_panic() {
        assert!(chunk_platform_text("", 10).is_empty());
        assert_eq!(chunk_platform_text("hello", 10), vec!["hello"]);
        assert_eq!(chunk_platform_text("hello", 5), vec!["hello"]);
        assert_eq!(chunk_platform_text("hello", 0), vec!["hello"]);
        assert!(chunk_platform_text("     ", 2).is_empty());
        for chunk in chunk_platform_text("héllo wörld", 3) {
            assert!(chunk.chars().count() <= 3, "{chunk}");
        }
    }

    #[test]
    fn chunk_invariants_hold_for_mixed_content() {
        let text =
            "para one with 😀 emoji\n\nsecond para\twith tabs, 中文 and more text ".repeat(4);
        let chunks = chunk_platform_text(&text, 17);
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| c.chars().count() <= 17));
        assert!(chunks.iter().all(|c| !c.is_empty()));
        let normalize = |value: &str| {
            value
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
        };
        assert_eq!(normalize(&chunks.join("")), normalize(&text));
    }

    #[test]
    fn ledger_claim_is_idempotent_per_platform_and_key() {
        let ledger = DeliveryLedger::new();
        assert!(ledger.claim("whatsapp", "wamid.1"));
        assert!(!ledger.claim("whatsapp", "wamid.1"));
        assert!(ledger.claim("whatsapp", "wamid.2"));
        assert!(ledger.claim("msgraph", "wamid.1"));
        assert_eq!(ledger.len(), 3);
        assert!(!ledger.claim("", "x"));
        assert!(!ledger.claim("whatsapp", " "));
        assert!(ledger.contains("whatsapp", "wamid.1"));
        assert!(!ledger.contains("whatsapp", "missing"));
    }

    #[test]
    fn ledger_records_track_status_transitions() {
        let ledger = DeliveryLedger::new();
        ledger
            .record("whatsapp", "wamid.1", DeliveryStatus::Pending)
            .unwrap();
        let record = ledger.get("whatsapp", "wamid.1").unwrap();
        assert_eq!(record.status, DeliveryStatus::Pending);
        assert_eq!(record.platform, "whatsapp");
        assert_eq!(record.idempotency_key, "wamid.1");

        assert!(ledger.update_status("whatsapp", "wamid.1", DeliveryStatus::Delivered));
        assert_eq!(
            ledger.get("whatsapp", "wamid.1").unwrap().status,
            DeliveryStatus::Delivered
        );
        assert!(!ledger.update_status("whatsapp", "missing", DeliveryStatus::Failed));
        assert!(ledger.record("", "x", DeliveryStatus::Pending).is_err());
        assert!(
            ledger
                .record("whatsapp", " ", DeliveryStatus::Pending)
                .is_err()
        );
    }

    #[test]
    fn ledger_evicts_oldest_entries_beyond_capacity() {
        assert!(DeliveryLedger::with_capacity(0).is_err());
        let ledger = DeliveryLedger::with_capacity(3).unwrap();
        assert_eq!(ledger.capacity(), 3);
        for key in ["a", "b", "c", "d"] {
            ledger.claim("whatsapp", key);
        }
        assert_eq!(ledger.len(), 3);
        assert!(!ledger.contains("whatsapp", "a"));
        assert!(ledger.contains("whatsapp", "b"));
        assert!(ledger.contains("whatsapp", "d"));
    }

    #[test]
    fn ledger_touch_keeps_recent_entries_alive() {
        let ledger = DeliveryLedger::with_capacity(3).unwrap();
        for key in ["a", "b", "c"] {
            ledger.claim("whatsapp", key);
        }
        assert!(!ledger.claim("whatsapp", "a"));
        ledger.claim("whatsapp", "d");
        assert!(ledger.contains("whatsapp", "a"));
        assert!(!ledger.contains("whatsapp", "b"));
        assert_eq!(ledger.records().len(), 3);
    }

    #[test]
    fn ledger_json_roundtrip_preserves_records() {
        let ledger = DeliveryLedger::new();
        ledger.claim("whatsapp", "wamid.1");
        ledger.update_status("whatsapp", "wamid.1", DeliveryStatus::Delivered);
        ledger.claim("msgraph", "notif-1");

        let json = ledger.to_json().unwrap();
        let restored = DeliveryLedger::from_json(&json).unwrap();
        assert_eq!(restored.records(), ledger.records());
        assert_eq!(restored.len(), 2);
        assert!(restored.contains("whatsapp", "wamid.1"));
        assert_eq!(
            restored.get("whatsapp", "wamid.1").unwrap().status,
            DeliveryStatus::Delivered
        );
        assert!(DeliveryLedger::from_json("not json").is_err());
        assert!(DeliveryLedger::from_json_with_capacity(&json, 0).is_err());
        let tiny = DeliveryLedger::from_json_with_capacity(&json, 1).unwrap();
        assert_eq!(tiny.len(), 1);
        assert!(tiny.contains("msgraph", "notif-1"));
    }

    #[test]
    fn ledger_json_rejects_wrong_version_and_oversized_input() {
        assert!(matches!(
            DeliveryLedger::from_json(r#"{"version":99,"entries":[]}"#),
            Err(HermesError::Validation(_))
        ));

        let oversized = " ".repeat(MAX_LEDGER_SNAPSHOT_BYTES + 1);
        assert!(matches!(
            DeliveryLedger::from_json(&oversized),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn ledger_json_duplicate_replaces_record_and_refreshes_recency() {
        let older = DeliveryRecord::new("whatsapp", "a", DeliveryStatus::Pending);
        let evicted = DeliveryRecord::new("whatsapp", "b", DeliveryStatus::Pending);
        let newer = DeliveryRecord {
            status: DeliveryStatus::Delivered,
            updated_at: older.updated_at + time::Duration::seconds(1),
            ..older.clone()
        };
        let latest = DeliveryRecord::new("whatsapp", "c", DeliveryStatus::Pending);
        let snapshot = LedgerSnapshot {
            version: LEDGER_SNAPSHOT_VERSION,
            entries: vec![older, evicted, newer.clone(), latest],
        };
        let json = serde_json::to_string(&snapshot).unwrap();

        let restored = DeliveryLedger::from_json_with_capacity(&json, 2).unwrap();
        assert_eq!(restored.len(), 2);
        assert!(!restored.contains("whatsapp", "b"));
        assert_eq!(restored.get("whatsapp", "a"), Some(newer));
        let keys = restored
            .records()
            .into_iter()
            .map(|record| record.idempotency_key)
            .collect::<Vec<_>>();
        assert_eq!(keys, vec!["a".to_owned(), "c".to_owned()]);
    }

    #[test]
    fn sniff_media_kind_detects_supported_formats() {
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        webp.extend_from_slice(b"WEBP");
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        wav.extend_from_slice(b"WAVE");

        let cases: Vec<(&[u8], MediaKind)> = vec![
            (
                &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x01],
                MediaKind::Png,
            ),
            (&[0xFF, 0xD8, 0xFF, 0xE0], MediaKind::Jpeg),
            (b"GIF89a0101", MediaKind::Gif),
            (b"GIF87a0101", MediaKind::Gif),
            (&webp, MediaKind::Webp),
            (b"%PDF-1.7 trailing bytes", MediaKind::Pdf),
            (b"OggS\x00\x02", MediaKind::Ogg),
            (b"ID3\x04\x00\x00\x00\x00\x00\x00", MediaKind::Mp3),
            (&[0xFF, 0xFB, 0x90, 0x00], MediaKind::Mp3),
            (&wav, MediaKind::Wav),
            (b"just some text", MediaKind::Unknown),
            (b"", MediaKind::Unknown),
            (b"RIFFxxxxOOOO", MediaKind::Unknown),
            // Broken frame sync (second byte lacks the 11 sync bits).
            (&[0xFF, 0x01, 0x90, 0x00], MediaKind::Unknown),
            // Reserved MPEG version bits.
            (&[0xFF, 0xE8, 0x90, 0x00], MediaKind::Unknown),
        ];
        for (bytes, expected) in cases {
            assert_eq!(sniff_media_kind(bytes), expected, "bytes {bytes:?}");
        }
        assert_eq!(MediaKind::Png.mime_type(), "image/png");
        assert_eq!(MediaKind::Mp3.mime_type(), "audio/mpeg");
        assert_eq!(MediaKind::Unknown.mime_type(), "application/octet-stream");
    }

    #[test]
    fn validate_media_payload_rejects_polyglots_and_oversize() {
        let png = [0x89_u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        assert!(validate_media_payload(&png, 1024).is_ok());

        let elf = [0x7F_u8, b'E', b'L', b'F', 0x02, 0x01];
        assert!(validate_media_payload(&elf, 1024).is_err());
        assert!(validate_media_payload(b"MZ\x90\x00stub", 1024).is_err());
        assert!(validate_media_payload(b"#!/bin/sh\nrm -rf /\n", 1024).is_err());
        assert!(validate_media_payload(b"<html><body>evil</body></html>", 1024).is_err());
        assert!(validate_media_payload(b"<SCRIPT>alert(1)</SCRIPT>", 1024).is_err());
        assert!(validate_media_payload(b"\x89PNG<html><script>x", 1024).is_err());

        let mut buried = png.to_vec();
        buried.extend_from_slice(b"....<ScRiPt>....");
        assert!(validate_media_payload(&buried, 1024).is_err());

        assert!(validate_media_payload(&png, 4).is_err());
        assert!(validate_media_payload(b"", 1024).is_err());
    }

    #[test]
    fn validate_media_payload_rejects_svg_xml_iframe_macho_and_unknown() {
        // Recognized safe media kinds are accepted.
        let png = [0x89_u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00];
        let jpeg = [0xFF_u8, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        let gif = b"GIF89a\x01\x00\x01\x00";
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        webp.extend_from_slice(b"WEBP");
        let pdf = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n";
        let ogg = b"OggS\x00\x02";
        let mp3 = b"ID3\x04\x00\x00\x00";
        let mut wav = b"RIFF".to_vec();
        wav.extend_from_slice(&[0x00, 0x00, 0x00, 0x00]);
        wav.extend_from_slice(b"WAVE");

        for valid in [
            png.as_slice(),
            jpeg.as_slice(),
            gif.as_slice(),
            webp.as_slice(),
            pdf.as_slice(),
            ogg.as_slice(),
            mp3.as_slice(),
            wav.as_slice(),
        ] {
            assert!(validate_media_payload(valid, 1024).is_ok(), "{valid:?}");
        }

        // Unknown/unrecognized formats must be rejected (allowlist enforcement).
        assert!(matches!(
            validate_media_payload(b"plain text disguised as media", 1024).unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            validate_media_payload(&[0x01, 0x02, 0x03, 0x04, 0x05], 1024).unwrap_err(),
            HermesError::Security(_)
        ));

        // SVG, XML, and iframe payloads (standalone AND embedded inside valid PNG/GIF headers).
        let markup_attacks: &[&[u8]] = &[
            b"<svg onload=alert(1)></svg>",
            b"<?xml version=\"1.0\"?><svg xmlns=\"http://www.w3.org/2000/svg\"/>",
            b"<IFRAME src=\"https://evil.example\"></IFRAME>",
        ];
        for attack in markup_attacks {
            assert!(
                matches!(
                    validate_media_payload(attack, 1024).unwrap_err(),
                    HermesError::Security(_)
                ),
                "standalone attack should be blocked: {attack:?}"
            );
            let mut polyglot = png.to_vec();
            polyglot.extend_from_slice(attack);
            assert!(
                matches!(
                    validate_media_payload(&polyglot, 1024).unwrap_err(),
                    HermesError::Security(_)
                ),
                "PNG polyglot should be blocked: {attack:?}"
            );
        }

        // Mach-O 32/64-bit (BE/LE) and universal/fat binary magics must be rejected.
        let macho_samples: &[&[u8]] = &[
            &[0xFE, 0xED, 0xFA, 0xCE, 0x00, 0x00],
            &[0xFE, 0xED, 0xFA, 0xCF, 0x00, 0x00],
            &[0xCE, 0xFA, 0xED, 0xFE, 0x00, 0x00],
            &[0xCF, 0xFA, 0xED, 0xFE, 0x00, 0x00],
            &[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00],
            &[0xBE, 0xBA, 0xFE, 0xCA, 0x00, 0x00],
        ];
        for sample in macho_samples {
            assert!(
                matches!(
                    validate_media_payload(sample, 1024).unwrap_err(),
                    HermesError::Security(_)
                ),
                "Mach-O payload should be blocked: {sample:?}"
            );
        }
    }

    #[test]
    fn media_markers_preserve_underscore_suffixes_and_clean_text() {
        let (cleaned, media) = extract_media_markers(
            "first line\nMEDIA:/tmp/report.png\nsecond line\nMEDIA:/tmp/report_1.png\nlast",
        );
        assert_eq!(cleaned, "first line\nsecond line\nlast");
        assert_eq!(
            media,
            vec!["/tmp/report.png".to_owned(), "/tmp/report_1.png".to_owned()]
        );

        let (cleaned, media) =
            extract_media_markers("see MEDIA:/tmp/a.png and MEDIA:/tmp/a.png now");
        assert_eq!(cleaned, "see and now");
        assert_eq!(media, vec!["/tmp/a.png".to_owned()]);

        let (cleaned, media) = extract_media_markers("MEDIA: /tmp/with space.png\nbody");
        assert_eq!(cleaned, "body");
        assert_eq!(media, vec!["/tmp/with space.png".to_owned()]);

        let (cleaned, media) = extract_media_markers("xMEDIA:/tmp/not-a-token.png");
        assert_eq!(cleaned, "xMEDIA:/tmp/not-a-token.png");
        assert_eq!(media.len(), 0);
    }

    #[test]
    fn media_markers_reject_empty_traversal_and_control_paths() {
        let text = "MEDIA:\nMEDIA:   \nMEDIA:../etc/passwd\nMEDIA:/safe/../x.png\nMEDIA:..\\windows\\x.png\nMEDIA:/tmp/a\0b.png\nMEDIA:/tmp/a\u{1}b.png\nbody";
        let (cleaned, media) = extract_media_markers(text);
        assert_eq!(cleaned, "body");
        assert_eq!(media.len(), 0);

        let (_, media) = extract_media_markers("inline MEDIA:../escape.png done");
        assert_eq!(media.len(), 0);
    }

    #[test]
    fn media_markers_are_capped_without_losing_suffix_distinction() {
        let mut text = String::new();
        for index in 0..(MAX_MEDIA_ATTACHMENTS + 5) {
            use std::fmt::Write as _;
            let _ = writeln!(text, "MEDIA:/tmp/file_{index}.png");
        }
        let (cleaned, media) = extract_media_markers(&text);
        assert_eq!(cleaned.len(), 0);
        assert_eq!(media.len(), MAX_MEDIA_ATTACHMENTS);
        assert_eq!(media[0], "/tmp/file_0.png");
        assert_eq!(media[MAX_MEDIA_ATTACHMENTS - 1], "/tmp/file_15.png");
    }

    #[test]
    fn filter_safe_media_markers_refuses_home_credentials_and_keeps_safe_targets() {
        let (_, media) = extract_media_markers(
            "MEDIA:~/.codex/auth.json\nMEDIA:~/.ssh/id_rsa\nMEDIA:/tmp/chart.png\nMEDIA:https://example.com/a.png\nMEDIA:http://example.com/b.png",
        );
        assert_eq!(
            filter_safe_media_markers(media, None),
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
                "http://example.com/b.png".to_owned(),
            ]
        );

        let (_, media) = extract_media_markers(
            "MEDIA:/home/alice/.aws/credentials\nMEDIA:/home/alice/.azure/accessTokens.json\nMEDIA:/home/alice/.config/gcloud/credentials.db\nMEDIA:/home/alice/.netrc\nMEDIA:/home/alice/_netrc\nMEDIA:/home/alice/chart.png",
        );
        assert_eq!(
            filter_safe_media_markers(media, Some(Path::new("/home/alice"))),
            vec!["/home/alice/chart.png".to_owned()]
        );
    }

    #[test]
    fn filter_safe_media_markers_rejects_non_http_schemes_and_control_markers() {
        let markers = vec![
            "file:///home/alice/.netrc".to_owned(),
            "FILE:///home/alice/.netrc".to_owned(),
            "file:/home/alice/.netrc".to_owned(),
            "ftp://example.com/a.png".to_owned(),
            "data:image/png;base64,AAAA".to_owned(),
            "javascript:alert(1)".to_owned(),
            " /tmp/leading-space.png".to_owned(),
            "/tmp/trailing-space.png ".to_owned(),
            "\t/tmp/leading-tab.png".to_owned(),
            "/tmp/nul\0.png".to_owned(),
            "/tmp/control\u{1}.png".to_owned(),
            "/tmp/delete\u{7f}.png".to_owned(),
            "/tmp/newline\n.png".to_owned(),
            "/tmp/chart.png".to_owned(),
            "https://example.com/a.png".to_owned(),
            "HTTP://example.com/b.png".to_owned(),
        ];
        assert_eq!(
            filter_safe_media_markers(markers, Some(Path::new("/home/alice"))),
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
                "HTTP://example.com/b.png".to_owned(),
            ]
        );
    }

    #[test]
    fn extract_safe_media_markers_strips_tokens_and_filters_unsafe_targets() {
        let (cleaned, markers) = extract_safe_media_markers(
            "before\nMEDIA:~/.aws/credentials\nMEDIA:/users/example/.ssh/id_rsa\nMEDIA:file:///etc/passwd\nMEDIA:data:text/plain;base64,QQ==\nMEDIA:/tmp/chart.png\nMEDIA:https://example.com/a.png\nafter",
            Some(Path::new("/users/example")),
        );
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(
            markers,
            vec![
                "/tmp/chart.png".to_owned(),
                "https://example.com/a.png".to_owned(),
            ]
        );
    }
}
