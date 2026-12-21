//! Outbound delivery plumbing shared by the platform adapters.
//!
//! Five concerns live here:
//!
//! - [`chunk_platform_text`]: UTF-8-boundary-safe, whitespace-aware splitting
//!   of long messages into platform-sized chunks;
//! - [`plan_long_reply`] / [`write_long_reply_attachment`]: bounded Markdown
//!   attachment fallback for replies that exceed a platform's inline limit;
//! - [`DeliveryLedger`]: a bounded, JSON-serializable idempotency ledger keyed
//!   by `(platform, idempotency_key)` that prevents duplicate outbound sends;
//! - [`sniff_media_kind`] / [`validate_media_payload`]: magic-byte media type
//!   detection and executable/HTML polyglot rejection for outbound media
//!   payloads;
//! - [`filter_safe_media_markers_with_policy`] / [`read_safe_outbound_media_file`]
//!   / [`open_safe_profile_export_files`]: outbound path and payload safety
//!   under [`hermes_security::OutboundSafetyPolicy`].

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};
use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::PathPolicy;
use hermes_security::{
    OutboundSafetyPolicy, OutboundUploadScanner, SsrfPolicy, UploadScanOutcome,
    is_sensitive_home_credential_path,
};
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
/// HTML `<body` tag prologue (lowercase; compared ASCII-insensitively).
const BODY_TAG: &[u8] = b"<body";
/// HTML `<object` tag prologue (lowercase; compared ASCII-insensitively).
const OBJECT_TAG: &[u8] = b"<object";
/// HTML `<embed` tag prologue (lowercase; compared ASCII-insensitively).
const EMBED_TAG: &[u8] = b"<embed";
/// HTML `<!doctype` prologue (lowercase; compared ASCII-insensitively).
const DOCTYPE_TAG: &[u8] = b"<!doctype";
/// HTML `<img` tag prologue (lowercase; compared ASCII-insensitively).
const IMG_TAG: &[u8] = b"<img";
/// HTML `<details` tag prologue (lowercase; compared ASCII-insensitively).
const DETAILS_TAG: &[u8] = b"<details";
/// HTML `<marquee` tag prologue (lowercase; compared ASCII-insensitively).
const MARQUEE_TAG: &[u8] = b"<marquee";
/// Active/polyglot markup markers forbidden anywhere inside media payloads.
const FORBIDDEN_MARKUP_TAGS: &[&[u8]] = &[
    HTML_TAG,
    SCRIPT_TAG,
    SVG_TAG,
    XML_TAG,
    IFRAME_TAG,
    BODY_TAG,
    OBJECT_TAG,
    EMBED_TAG,
    DOCTYPE_TAG,
    IMG_TAG,
    DETAILS_TAG,
    MARQUEE_TAG,
];
/// UTF-16LE byte-order mark, which otherwise satisfies the MPEG frame sync.
const UTF16LE_BOM: &[u8] = &[0xFF, 0xFE];
/// UTF-16BE byte-order mark.
const UTF16BE_BOM: &[u8] = &[0xFE, 0xFF];
/// Largest forbidden markup tag length accepted by
/// [`contains_ascii_ignore_case_ignoring_nuls`]; every entry of
/// [`FORBIDDEN_MARKUP_TAGS`] must stay at or below it.
const MAX_MARKUP_TAG_LEN: usize = 16;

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
/// On Unix, the destination directory is pinned directly by opening it with
/// `O_DIRECTORY | O_NOFOLLOW` (trailing separators stripped first), so no
/// separate metadata inspection precedes the pin and no check-to-open
/// symlink swap of `dir` can redirect the write. The staging file, its
/// `0o600` permissions, the no-follow target inspection ahead of the
/// rename, the rename, and the directory sync all happen relative to the
/// pinned descriptor instead of through unpinned path-based operations.
/// Non-Unix platforms inspect the destination without following symlinks
/// first and then pin it by canonicalization.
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

    // On Unix the destination is inspected, pinned, and verified in one
    // `openat(..., O_DIRECTORY | O_NOFOLLOW)` step inside
    // `write_long_reply_attachment_in_pinned_dir`, so the pre-check below
    // would only re-open the metadata-to-pin TOCTOU window.
    #[cfg(not(unix))]
    {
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
    }

    write_long_reply_attachment_in_pinned_dir(dir, filename, bytes)?;
    Ok(dir.join(filename))
}

/// Publish the attachment through a [`hermes_security::PathPolicy`]-pinned
/// destination directory.
///
/// The destination directory is pinned by opening it directly with
/// `O_DIRECTORY | O_NOFOLLOW` (trailing separators stripped first, so a
/// trailing slash cannot smuggle the write through a leaf symlink), which
/// also classifies symlinked and non-directory destinations. The pinned
/// directory descriptor then carries the whole sequence: the mode-`0o600`
/// staging file, its data sync, the no-follow target inspection ahead of
/// the rename, the `renameat`, and the directory sync all happen relative
/// to the descriptor, so a concurrent symlink swap of `dir` or of the
/// target entry cannot redirect or hijack the published file.
#[cfg(unix)]
fn write_long_reply_attachment_in_pinned_dir(
    dir: &Path,
    filename: &str,
    bytes: &[u8],
) -> HermesResult<()> {
    let dir_fd = PathPolicy::open_existing_dir_nofollow(dir)?;
    PathPolicy::write_atomic_in_dir(&dir_fd, filename, bytes).map_err(|error| {
        // `write_atomic_in_dir` reports its no-follow target inspection
        // refusals (symlinked or otherwise non-regular entries) as
        // `InvalidData` ahead of the rename.
        if error.kind() == std::io::ErrorKind::InvalidData {
            HermesError::Security(format!(
                "refusing to replace a symlinked long-reply attachment: {error}"
            ))
        } else {
            HermesError::Io(error)
        }
    })
}

/// Non-Unix fallback: pin `dir` by canonicalization and publish through
/// [`PathPolicy::write_atomic`], which refuses `..` components and symlinked
/// targets ahead of its staging rename.
#[cfg(not(unix))]
fn write_long_reply_attachment_in_pinned_dir(
    dir: &Path,
    filename: &str,
    bytes: &[u8],
) -> HermesResult<()> {
    let policy = PathPolicy::new(dir).map_err(|_| {
        HermesError::Security("long-reply attachment destination could not be pinned".to_owned())
    })?;
    policy
        .write_atomic(Path::new(filename), bytes, false)
        .map_err(|error| match error {
            HermesError::Security(_) => HermesError::Security(
                "refusing to replace a symlinked long-reply attachment".to_owned(),
            ),
            other => other,
        })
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
/// (case-insensitive ASCII scheme) are treated as remote URLs, and each must
/// pass [`hermes_security::SsrfPolicy::validate_url`] with private-address
/// targeting disabled; malformed URLs, embedded credentials, loopback,
/// private, link-local, metadata, and other non-public hosts are refused.
/// Every other URI scheme (`file:`, `ftp://`, `data:`, `javascript:`, ...) is
/// refused.
///
/// Local paths are validated with
/// [`hermes_security::OutboundSafetyPolicy::check_outbound_path`] under a
/// policy built from `home`, the default Hermes home beneath it
/// (`<home>/.hermes`), `<home>/.hermes/profiles`, and every entry discovered
/// beneath that profiles directory (including symlinked named profiles). If
/// profile discovery cannot be completed, every local marker is refused
/// fail-closed while validated public `http://` and `https://` URLs remain
/// allowed.
/// Markers beginning with `~` are refused unless `home` is present and the
/// marker is a `~/` or `~\` path expandable against it; bare `~` and
/// `~user/...` forms are never expanded, so they are refused even when
/// `home` is present. Safe local paths keep their original spelling and
/// first-seen order.
#[must_use]
pub fn filter_safe_media_markers(markers: Vec<String>, home: Option<&Path>) -> Vec<String> {
    let defaults = default_outbound_policy(home);
    filter_media_markers(
        markers,
        &defaults.policy,
        home,
        defaults.incomplete_profiles,
    )
}

/// Filter `MEDIA:` markers using an explicit
/// [`hermes_security::OutboundSafetyPolicy`].
///
/// Markers containing NUL, ASCII control characters, or leading/trailing
/// whitespace are dropped. Only `http://` and `https://` URLs
/// (case-insensitive ASCII scheme) are kept as remote targets, and each must
/// pass [`hermes_security::SsrfPolicy::validate_url`] with private-address
/// targeting disabled; every other URI scheme (`file:`, `ftp://`, `data:`,
/// `javascript:`, ...) is refused. Every
/// remaining local marker is validated with
/// [`hermes_security::OutboundSafetyPolicy::check_outbound_path`], so broad
/// roots, protected home directories and credentials, shell RC files,
/// platform-specific device paths, and protected Hermes profile stores are
/// refused. Because policy-only filtering has no home directory to expand
/// `~` against, every local marker beginning with `~` (`~`, `~/...`, `~\...`,
/// `~user/...`) is refused fail-closed. Safe local paths keep their original
/// spelling and first-seen order.
#[must_use]
pub fn filter_safe_media_markers_with_policy(
    markers: Vec<String>,
    policy: &OutboundSafetyPolicy,
) -> Vec<String> {
    filter_media_markers(markers, policy, None, false)
}

/// Extract `MEDIA:` markers from `text` and drop unsafe or credential targets.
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

/// Extract `MEDIA:` markers from `text` and drop unsafe targets using an
/// explicit [`hermes_security::OutboundSafetyPolicy`].
///
/// This is the policy-aware counterpart to [`extract_media_markers`] and
/// [`filter_safe_media_markers_with_policy`]: marker tokens are stripped from
/// the returned text while denied targets are omitted from the returned list.
/// Local markers beginning with `~` are refused fail-closed because no home
/// directory is available to expand them.
#[must_use]
pub fn extract_safe_media_markers_with_policy(
    text: &str,
    policy: &OutboundSafetyPolicy,
) -> (String, Vec<String>) {
    let (cleaned, markers) = extract_media_markers(text);
    let filtered = filter_safe_media_markers_with_policy(markers, policy);
    (cleaned, filtered)
}

/// Default policy plus whether profile discovery was incomplete.
struct DefaultOutboundPolicy {
    policy: OutboundSafetyPolicy,
    incomplete_profiles: bool,
}

/// Build a default policy from one optional home directory.
fn default_outbound_policy(home: Option<&Path>) -> DefaultOutboundPolicy {
    let Some(home_dir) = home else {
        return DefaultOutboundPolicy {
            policy: OutboundSafetyPolicy::new(
                std::iter::empty::<PathBuf>(),
                std::iter::empty::<PathBuf>(),
            ),
            incomplete_profiles: false,
        };
    };
    let default_hermes_root = home_dir.join(".hermes");
    let profiles_dir = default_hermes_root.join("profiles");
    let mut hermes_roots = vec![default_hermes_root, profiles_dir.clone()];
    let mut incomplete_profiles = false;
    match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(entry) => hermes_roots.push(entry.path()),
                    Err(_) => incomplete_profiles = true,
                }
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            // A dangling `profiles` symlink leaves `read_dir` with NotFound even
            // though the directory entry exists; treat that as incomplete
            // discovery instead of silently omitting every profile.
            match std::fs::symlink_metadata(&profiles_dir) {
                Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {}
                _ => incomplete_profiles = true,
            }
        }
        Err(_) => incomplete_profiles = true,
    }
    DefaultOutboundPolicy {
        policy: OutboundSafetyPolicy::new([home_dir.to_path_buf()], hermes_roots),
        incomplete_profiles,
    }
}

fn filter_media_markers(
    markers: Vec<String>,
    policy: &OutboundSafetyPolicy,
    home: Option<&Path>,
    incomplete_profiles: bool,
) -> Vec<String> {
    markers
        .into_iter()
        .filter(|marker| !is_blocked_media_marker(marker, policy, home, incomplete_profiles))
        .collect()
}

fn is_blocked_media_marker(
    marker: &str,
    policy: &OutboundSafetyPolicy,
    home: Option<&Path>,
    incomplete_profiles: bool,
) -> bool {
    if marker != marker.trim() || marker.chars().any(|ch| ch == '\0' || ch.is_control()) {
        return true;
    }
    if is_http_media_url(marker) {
        return SsrfPolicy::validate_url(marker, false).is_err();
    }
    if incomplete_profiles {
        return true;
    }
    if has_disallowed_uri_scheme(marker) {
        return true;
    }
    // Only `~/` and `~\` may be expanded against `home`; every other
    // `~`-prefixed marker (bare `~`, `~user/...`) is never expanded, so it
    // stays blocked fail-closed even when `home` is present.
    if marker.starts_with('~')
        && !(home.is_some() && (marker.starts_with("~/") || marker.starts_with("~\\")))
    {
        return true;
    }
    if is_sensitive_home_credential_path(Path::new(marker), home) {
        return true;
    }
    if policy.check_outbound_path(Path::new(marker)).is_err() {
        return true;
    }
    if let Some(home) = home
        && let Some(relative) = marker
            .strip_prefix("~/")
            .or_else(|| marker.strip_prefix("~\\"))
        && policy.check_outbound_path(&home.join(relative)).is_err()
    {
        return true;
    }
    false
}

/// A verified, already-opened regular file approved for profile export.
#[derive(Debug)]
pub struct SafeProfileExportFile {
    /// Canonical resolved path verified against [`OutboundSafetyPolicy`].
    ///
    /// Callers must read directly from [`Self::file`] and never reopen this
    /// path, which would reintroduce a time-of-check/time-of-use window.
    pub canonical_path: PathBuf,
    /// Descriptor-pinned regular-file handle bound to the verified inode.
    ///
    /// Export bytes must be read directly from this handle.
    pub file: File,
}

/// Validate and open candidate profile-export files without TOCTOU reopen gaps.
///
/// Each candidate is first inspected with [`std::fs::symlink_metadata`]:
/// missing paths, symlinks, directories, FIFOs, devices, sockets, and entries
/// whose metadata cannot be read are skipped fail-closed. Surviving candidates
/// are opened through `open_verified_outbound_regular_file`, enforcing
/// [`OutboundSafetyPolicy::check_outbound_upload`], Unix `O_NOFOLLOW`
/// descriptor-pinned opening, regular-file verification on the opened handle,
/// post-open canonical-path equality, and Unix `(dev, ino)` identity
/// verification.
///
/// Files are deduplicated by canonical path and, on Unix, by `(dev, ino)` so
/// hard links to the same file are exported only once, preserving first-seen
/// order. Denied entries are omitted without exposing their paths or reasons.
///
/// Callers must read export bytes directly from [`SafeProfileExportFile::file`]
/// and must never reopen [`SafeProfileExportFile::canonical_path`], which would
/// reintroduce a time-of-check/time-of-use reopen gap.
#[must_use]
pub fn open_safe_profile_export_files<I, P>(
    paths: I,
    policy: &OutboundSafetyPolicy,
) -> Vec<SafeProfileExportFile>
where
    I: IntoIterator<Item = P>,
    P: AsRef<Path>,
{
    let mut opened = Vec::new();
    let mut seen_paths = BTreeSet::new();
    #[cfg(unix)]
    let mut seen_identities = BTreeSet::new();
    for path in paths {
        let candidate: &Path = path.as_ref();
        let Ok(metadata) = std::fs::symlink_metadata(candidate) else {
            continue;
        };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        let Ok((canonical_path, file)) = open_verified_outbound_regular_file(candidate, policy)
        else {
            continue;
        };
        if seen_paths.contains(&canonical_path) {
            continue;
        }
        #[cfg(unix)]
        {
            let Ok(opened_metadata) = file.metadata() else {
                continue;
            };
            if !opened_metadata.is_file()
                || !seen_identities.insert((opened_metadata.dev(), opened_metadata.ino()))
            {
                continue;
            }
        }
        if !seen_paths.insert(canonical_path.clone()) {
            continue;
        }
        opened.push(SafeProfileExportFile {
            canonical_path,
            file,
        });
    }
    opened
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
    /// already attempted. Platforms and keys are normalized by
    /// `normalize_ledger_key` first, so whitespace-padded variants claim the
    /// same normalized key, and blank ones are never claimed.
    pub fn claim(&self, platform: &str, idempotency_key: &str) -> bool {
        let (platform, idempotency_key) = normalize_ledger_key(platform, idempotency_key);
        if platform.is_empty() || idempotency_key.is_empty() {
            return false;
        }
        self.insert_new(&platform, &idempotency_key, DeliveryStatus::Pending)
    }

    /// Whether `(platform, idempotency_key)` has been claimed or recorded.
    ///
    /// Platforms and keys are normalized by `normalize_ledger_key` first,
    /// so whitespace-padded variants look up the same normalized entry.
    pub fn contains(&self, platform: &str, idempotency_key: &str) -> bool {
        self.read_state()
            .records
            .contains_key(&normalize_ledger_key(platform, idempotency_key))
    }

    /// A copy of the record for `(platform, idempotency_key)`, if any.
    ///
    /// Platforms and keys are normalized by `normalize_ledger_key` first,
    /// so whitespace-padded variants look up the same normalized entry.
    pub fn get(&self, platform: &str, idempotency_key: &str) -> Option<DeliveryRecord> {
        self.read_state()
            .records
            .get(&normalize_ledger_key(platform, idempotency_key))
            .cloned()
    }

    /// Insert or update a record for `(platform, idempotency_key)`.
    ///
    /// Platforms and keys are normalized by `normalize_ledger_key` before
    /// validation and storage, so whitespace-padded variants update the
    /// same normalized record. New records evict the least-recently-used
    /// entry when the ledger is full; existing records get their status and
    /// `updated_at` refreshed and move to the back of the eviction order.
    pub fn record(
        &self,
        platform: &str,
        idempotency_key: &str,
        status: DeliveryStatus,
    ) -> HermesResult<()> {
        let (platform, idempotency_key) = normalize_ledger_key(platform, idempotency_key);
        if platform.is_empty() || idempotency_key.is_empty() {
            return Err(HermesError::Validation(
                "delivery ledger platform and idempotency key must not be empty".to_owned(),
            ));
        }
        let mut state = self.write_state();
        let id = (platform, idempotency_key);
        if let Some(existing) = state.records.get_mut(&id) {
            existing.status = status;
            existing.updated_at = OffsetDateTime::now_utc();
            touch_order(&mut state, &id);
            return Ok(());
        }
        insert_record(&mut state, self.capacity, &id.0, &id.1, status);
        Ok(())
    }

    /// Update the status of an existing record; returns whether it existed.
    ///
    /// Platforms and keys are normalized by `normalize_ledger_key` first,
    /// so whitespace-padded variants update the same normalized record.
    pub fn update_status(
        &self,
        platform: &str,
        idempotency_key: &str,
        status: DeliveryStatus,
    ) -> bool {
        let mut state = self.write_state();
        let id = normalize_ledger_key(platform, idempotency_key);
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
    /// oldest-first. Snapshot entries are normalized by
    /// `normalize_ledger_key` on insert, so whitespace-padded keys in a
    /// snapshot resolve onto the same normalized entries as live lookups.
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
                let (platform, idempotency_key) =
                    normalize_ledger_key(&entry.platform, &entry.idempotency_key);
                if platform.is_empty() || idempotency_key.is_empty() {
                    return Err(HermesError::Serialization(
                        "ledger snapshot contains an entry with an empty platform or idempotency key"
                            .to_owned(),
                    ));
                }
                let entry = DeliveryRecord {
                    platform,
                    idempotency_key,
                    ..entry
                };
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

/// Normalize a `(platform, idempotency_key)` pair for ledger lookups and
/// mutations: both components are trimmed, so whitespace-padded variants of
/// one key resolve onto the same ledger entry from every
/// [`DeliveryLedger`] method.
fn normalize_ledger_key(platform: &str, idempotency_key: &str) -> (String, String) {
    (
        platform.trim().to_owned(),
        idempotency_key.trim().to_owned(),
    )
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

/// A regular outbound media file that passed policy and payload validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedOutboundMedia {
    /// Canonical path of the validated regular file.
    pub canonical_path: PathBuf,
    /// Media type detected from the validated payload bytes.
    pub kind: MediaKind,
    /// Validated payload bytes, never larger than the caller's limit.
    pub bytes: Vec<u8>,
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
///
/// Requires a full 4-byte frame header and rejects the UTF-16LE/UTF-16BE
/// byte-order marks (`FF FE` / `FE FF`), which otherwise satisfy the MPEG
/// frame sync and would let UTF-16 markup masquerade as audio. Reserved
/// MPEG version and layer fields, "free" (`0x00`) and bad (`0xF0`) bitrate
/// indices, and the reserved sample-rate index are all refused.
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    if bytes.starts_with(UTF16LE_BOM) || bytes.starts_with(UTF16BE_BOM) {
        return false;
    }
    let bitrate_index = bytes[2] & 0xF0;
    bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && (bytes[1] & 0x18) != 0x08
        && (bytes[1] & 0x06) != 0x00
        && bitrate_index != 0x00
        && bitrate_index != 0xF0
        && (bytes[2] & 0x0C) != 0x0C
}

/// Validate an outbound media payload.
///
/// Enforces an allowlist of recognized safe [`MediaKind`] formats (`Png`,
/// `Jpeg`, `Gif`, `Webp`, `Pdf`, `Ogg`, `Mp3`, `Wav` — rejecting
/// [`MediaKind::Unknown`]) and explicitly rejects empty payloads, payloads
/// larger than `max_bytes`, executable/script magic headers (ELF, Windows `MZ`,
/// Mach-O/universal binaries, Unix `#!` shebangs), UTF-16 byte-order marks
/// (`FF FE` / `FE FF`) that disguise text as media, and any payload containing
/// `<html`, `<script`, `<svg`, `<?xml`, `<iframe`, `<body`, `<object`,
/// `<embed`, `<!doctype`, `<img`, `<details`, or `<marquee` markup. Markup is
/// matched ASCII case-insensitively against both the raw bytes and a
/// NUL-stripped stream, so NUL-interleaved UTF-16LE/UTF-16BE spellings
/// (`<\0s\0c\0r\0i\0p\0t`) are caught without allocating a stripped copy.
/// Image and audio payloads that embed such markup deep inside otherwise
/// valid media are rejected too to defeat polyglot attacks.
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
    if bytes.starts_with(UTF16LE_BOM) || bytes.starts_with(UTF16BE_BOM) {
        return Err(HermesError::Security(
            "media payload contains forbidden UTF-16 BOM or markup".to_owned(),
        ));
    }
    if FORBIDDEN_MARKUP_TAGS.iter().any(|tag| {
        contains_ascii_ignore_case(bytes, tag)
            || contains_ascii_ignore_case_ignoring_nuls(bytes, tag)
    }) {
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

/// Read and validate a bounded outbound media file under an explicit policy.
///
/// `path` is opened through `open_verified_outbound_regular_file`, which first
/// validates it with
/// [`hermes_security::OutboundSafetyPolicy::check_outbound_upload`], pins its
/// canonical parent directory with [`hermes_security::PathPolicy`], opens the
/// file without following symlinks, verifies the opened descriptor is a
/// regular file, re-validates the original caller path after opening, and
/// requires the path metadata to match the opened descriptor's Unix `(dev,
/// ino)` identity. Non-Unix targets fail closed.
///
/// `max_bytes` must be greater than zero. Empty files and files larger than
/// `max_bytes` are refused, reads are bounded to at most `max_bytes + 1` bytes,
/// and payload bytes are validated with [`validate_media_payload`] so
/// executables, scripts, HTML/SVG/XML markup, and unknown formats are rejected
/// fail-closed.
pub fn read_safe_outbound_media_file(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    max_bytes: usize,
) -> HermesResult<ValidatedOutboundMedia> {
    read_safe_outbound_media_file_with_secrets(path, policy, &SecretScope::default(), max_bytes)
}

/// Read, content-scan, and validate a bounded outbound media file.
///
/// The payload is read through
/// [`OutboundUploadScanner::scan_and_read_file`] before
/// [`validate_media_payload`] runs, so private-key headers and scoped secret
/// values hidden inside an otherwise valid image, audio, or document payload
/// are refused instead of being delivered. Path confinement, descriptor-pinned
/// no-follow opening, `(dev, ino)` identity checks, and the bounded read all
/// come from the scanner; empty payloads, oversized payloads, and payloads that
/// fail the executable or markup allowlist keep reporting their existing
/// validation and security errors.
pub fn read_safe_outbound_media_file_with_secrets(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    max_bytes: usize,
) -> HermesResult<ValidatedOutboundMedia> {
    if max_bytes == 0 {
        return Err(HermesError::Validation(
            "maximum outbound media size must be greater than zero".to_owned(),
        ));
    }
    let scanner = OutboundUploadScanner::with_max_bytes(policy, Some(secrets), max_bytes)?;
    let payload = match scanner.scan_and_read_file(path) {
        Ok(payload) => payload,
        Err(UploadScanOutcome::FileTooLarge { .. }) => {
            return Err(HermesError::Validation(format!(
                "outbound media file is {} bytes; the limit is {max_bytes}",
                observed_file_size(path)
            )));
        }
        Err(UploadScanOutcome::BlockedPath(denial)) => {
            return Err(HermesError::Security(denial.to_string()));
        }
        Err(UploadScanOutcome::BlockedSecretContent { .. }) => {
            return Err(HermesError::Security(
                "outbound media contains credential-shaped content".to_owned(),
            ));
        }
        Err(UploadScanOutcome::Clean { .. }) => {
            return Err(HermesError::Security(
                "outbound media could not be verified".to_owned(),
            ));
        }
    };
    if payload.bytes.is_empty() {
        return Err(HermesError::Validation(
            "outbound media file must not be empty".to_owned(),
        ));
    }
    validate_media_payload(&payload.bytes, max_bytes)?;
    Ok(ValidatedOutboundMedia {
        canonical_path: payload.canonical_path,
        kind: sniff_media_kind(&payload.bytes),
        bytes: payload.bytes,
    })
}

/// Observed file size used only to keep the oversize error message informative.
fn observed_file_size(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |metadata| metadata.len())
}

/// Validate and open an outbound regular file with descriptor-pinned identity.
///
/// The caller path is first validated with
/// [`hermes_security::OutboundSafetyPolicy::check_outbound_upload`]. Its
/// canonical parent is pinned with [`hermes_security::PathPolicy`] and the
/// leaf is opened without following symlinks. The opened descriptor must be a
/// regular file matching the validated file identity, the original caller
/// path is re-validated after opening and must resolve to the same canonical
/// path, and the canonical path is re-validated to ensure it still maps to
/// the opened descriptor's Unix `(dev, ino)` identity.
///
/// Non-Unix targets fail closed because descriptor-pinned no-follow opens and
/// inode identity checks require Unix.
#[cfg(unix)]
fn open_verified_outbound_regular_file(
    path: &Path,
    policy: &OutboundSafetyPolicy,
) -> HermesResult<(PathBuf, File)> {
    open_verified_outbound_regular_file_with_hooks(path, policy, || {}, || {})
}

/// Non-Unix targets cannot provide descriptor-pinned no-follow opens or inode
/// identity checks, so outbound regular-file opening fails closed.
#[cfg(not(unix))]
fn open_verified_outbound_regular_file(
    path: &Path,
    policy: &OutboundSafetyPolicy,
) -> HermesResult<(PathBuf, File)> {
    let _ = (path, policy);
    Err(HermesError::Security(
        "safe descriptor-pinned outbound file open requires unix".to_owned(),
    ))
}

/// Shared handle-bound open sequence with test hooks invoked after initial
/// validation and after opening the descriptor.
#[cfg(unix)]
fn open_verified_outbound_regular_file_with_hooks<F, G>(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    mut after_initial_validation: F,
    mut after_open: G,
) -> HermesResult<(PathBuf, File)>
where
    F: FnMut(),
    G: FnMut(),
{
    // (a) First validate the caller path and require an existing regular file.
    let initial_canonical = policy
        .check_outbound_upload(path)
        .map_err(|denial| HermesError::Security(denial.to_string()))?;
    let initial_metadata =
        std::fs::symlink_metadata(&initial_canonical).map_err(HermesError::Io)?;
    if !initial_metadata.is_file() {
        return Err(HermesError::Security(
            "outbound media target is not a regular file".to_owned(),
        ));
    }
    after_initial_validation();

    // (b) Pin the canonical parent directory and open the leaf with
    // `O_NOFOLLOW`, confirming the resolved path equals the validated path.
    let file = open_pinned_regular_file(&initial_canonical)?;

    // (c) Verify the opened descriptor is a regular file bound to the
    // validated inode.
    let opened_metadata = file.metadata().map_err(HermesError::Io)?;
    if !opened_metadata.is_file() || !same_file_identity(&initial_metadata, &opened_metadata) {
        return Err(HermesError::Security(
            "outbound media file changed during validation".to_owned(),
        ));
    }
    after_open();

    // (d) Re-validate the original caller path after opening and require it
    // to resolve to the same canonical path.
    let rechecked_canonical = policy.check_outbound_upload(path).map_err(|_| {
        HermesError::Security("outbound media path changed during validation".to_owned())
    })?;
    if rechecked_canonical != initial_canonical {
        return Err(HermesError::Security(
            "outbound media path changed during validation".to_owned(),
        ));
    }

    // (e) Require the current canonical target to remain a regular file bound
    // to the opened descriptor's identity.
    let current_metadata =
        std::fs::symlink_metadata(&rechecked_canonical).map_err(HermesError::Io)?;
    if !current_metadata.is_file() || !same_file_identity(&current_metadata, &opened_metadata) {
        return Err(HermesError::Security(
            "outbound media file changed during validation".to_owned(),
        ));
    }

    // Re-validate the canonical path itself: it must map to itself and still
    // identify the opened descriptor.
    let validated_canonical = policy
        .check_outbound_upload(&rechecked_canonical)
        .map_err(|_| {
            HermesError::Security("outbound media path changed during validation".to_owned())
        })?;
    if validated_canonical != rechecked_canonical {
        return Err(HermesError::Security(
            "outbound media path changed during validation".to_owned(),
        ));
    }
    let rechecked_metadata =
        std::fs::symlink_metadata(&validated_canonical).map_err(HermesError::Io)?;
    if !rechecked_metadata.is_file() || !same_file_identity(&rechecked_metadata, &opened_metadata) {
        return Err(HermesError::Security(
            "outbound media file changed during validation".to_owned(),
        ));
    }

    Ok((rechecked_canonical, file))
}

/// Open a canonical regular file without following a leaf symlink by pinning
/// its parent directory with [`hermes_security::PathPolicy`].
#[cfg(unix)]
fn open_pinned_regular_file(canonical_path: &Path) -> HermesResult<File> {
    let Some(parent) = canonical_path.parent() else {
        return Err(HermesError::Security(
            "outbound media target has no parent directory".to_owned(),
        ));
    };
    let parent_metadata = std::fs::symlink_metadata(parent).map_err(HermesError::Io)?;
    if parent_metadata.file_type().is_symlink() || !parent_metadata.is_dir() {
        return Err(HermesError::Security(
            "outbound media parent directory is not a real directory".to_owned(),
        ));
    }
    let parent_policy = PathPolicy::new(parent).map_err(|_| {
        HermesError::Security("outbound media parent directory could not be pinned".to_owned())
    })?;
    if parent_policy.root() != parent {
        return Err(HermesError::Security(
            "outbound media parent directory changed during validation".to_owned(),
        ));
    }
    let (file, resolved) = parent_policy
        .open_read_resolved(canonical_path)
        .map_err(|_| {
            HermesError::Security(
                "outbound media file could not be opened without following symlinks".to_owned(),
            )
        })?;
    if resolved.as_path() != canonical_path {
        return Err(HermesError::Security(
            "outbound media path changed during validation".to_owned(),
        ));
    }
    Ok(file)
}

/// Compare Unix device and inode identity for two file metadata values.
#[cfg(unix)]
fn same_file_identity(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    left.dev() == right.dev() && left.ino() == right.ino()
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

/// ASCII case-insensitive substring search that skips `0x00` bytes in
/// `haystack`.
///
/// Matches `needle` as a substring of `haystack` with every `0x00` byte
/// removed, so NUL-interleaved UTF-16LE/UTF-16BE markup
/// (`<\0s\0c\0r\0i\0p\0t`, `\0<\0s\0c\0r\0i\0p\0t`) is caught without
/// allocating a stripped copy. The matcher streams the NUL-stripped bytes
/// through a Knuth-Morris-Pratt automaton with a fixed-size on-stack
/// failure table, so it runs in O(`haystack.len()`) time with O(1) extra
/// memory.
///
/// `needle` must be nonempty, ASCII lowercase, free of `0x00` bytes, and at
/// most [`MAX_MARKUP_TAG_LEN`] bytes long; longer needles never match, which
/// [`FORBIDDEN_MARKUP_TAGS`] unit tests pin down.
fn contains_ascii_ignore_case_ignoring_nuls(haystack: &[u8], needle: &[u8]) -> bool {
    let length = needle.len();
    if length == 0 || length > MAX_MARKUP_TAG_LEN {
        return false;
    }
    let mut failure = [0_usize; MAX_MARKUP_TAG_LEN];
    let mut prefix = 0_usize;
    for index in 1..length {
        while prefix > 0 && needle[index] != needle[prefix] {
            prefix = failure[prefix - 1];
        }
        if needle[index] == needle[prefix] {
            prefix += 1;
        }
        failure[index] = prefix;
    }
    let mut matched = 0_usize;
    for &byte in haystack {
        if byte == 0x00 {
            continue;
        }
        let lower = byte.to_ascii_lowercase();
        while matched > 0 && lower != needle[matched] {
            matched = failure[matched - 1];
        }
        if lower == needle[matched] {
            matched += 1;
        }
        if matched == length {
            return true;
        }
    }
    false
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    #[cfg(unix)]
    use std::os::unix::fs::{PermissionsExt as _, symlink};

    use super::*;

    const PNG_PAYLOAD: &[u8] = &[
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x01, 0x02, 0x03,
    ];
    const PDF_DOCUMENT: &[u8] = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n";

    struct OutboundFixture {
        temporary_directory: tempfile::TempDir,
        workspace: PathBuf,
        home: PathBuf,
        active_profile: PathBuf,
        root_profile: PathBuf,
        sibling_profile: PathBuf,
        policy: OutboundSafetyPolicy,
    }

    impl OutboundFixture {
        fn new() -> Self {
            let temporary_directory = tempfile::tempdir().unwrap();
            let base = temporary_directory.path();
            let workspace = base.join("workspace");
            let home = base.join("operator-home");
            let active_profile = base.join("profiles/active");
            let root_profile = base.join("profiles/root");
            let sibling_profile = base.join("profiles/sibling");
            for directory in [
                &workspace,
                &home,
                &active_profile,
                &root_profile,
                &sibling_profile,
            ] {
                std::fs::create_dir_all(directory).unwrap();
            }
            let policy = OutboundSafetyPolicy::from_profile_homes(
                [home.clone()],
                active_profile.clone(),
                root_profile.clone(),
                [sibling_profile.clone()],
            );
            Self {
                temporary_directory,
                workspace,
                home,
                active_profile,
                root_profile,
                sibling_profile,
                policy,
            }
        }
    }

    fn path_string(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn write_outbound_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, bytes).unwrap();
    }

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
            assert!(matches!(
                write_long_reply_attachment(&linked_dir, "safe.md", b"no").unwrap_err(),
                HermesError::Security(_)
            ));
            // A trailing separator must not smuggle the write through the
            // leaf symlink: the pin refuses it before any staging happens.
            let mut trailing_dir = linked_dir.clone().into_os_string();
            trailing_dir.push("/");
            let trailing_dir = PathBuf::from(trailing_dir);
            assert!(matches!(
                write_long_reply_attachment(&trailing_dir, "safe.md", b"no").unwrap_err(),
                HermesError::Security(_)
            ));
            assert!(
                !real_dir.join("safe.md").exists(),
                "the write escaped through the symlinked directory"
            );

            let destination = root.join("destination.md");
            let linked_target = root.join("linked.md");
            std::fs::write(&destination, b"unchanged").unwrap();
            symlink(&destination, &linked_target).unwrap();
            assert!(matches!(
                write_long_reply_attachment(root, "linked.md", b"replace").unwrap_err(),
                HermesError::Security(_)
            ));
            assert_eq!(std::fs::read(destination).unwrap(), b"unchanged");
        }
    }

    #[test]
    fn write_long_reply_attachment_validates_destination_and_replaces_atomically() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();

        // A file destination is a Validation error and a missing one is Io.
        let file_destination = root.join("not-a-dir");
        std::fs::write(&file_destination, b"plain file").unwrap();
        assert!(matches!(
            write_long_reply_attachment(&file_destination, "safe.md", b"x").unwrap_err(),
            HermesError::Validation(_)
        ));
        assert!(matches!(
            write_long_reply_attachment(&root.join("missing-dir"), "safe.md", b"x").unwrap_err(),
            HermesError::Io(_)
        ));

        // Publishing over an existing regular file stays atomic and private.
        let target = write_long_reply_attachment(root, "replace-me.md", b"first").unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        assert_eq!(
            write_long_reply_attachment(root, "replace-me.md", b"second").unwrap(),
            target
        );
        assert_eq!(std::fs::read(&target).unwrap(), b"second");
        #[cfg(unix)]
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o600
        );

        // The pinned publish leaves no staging entries behind.
        let leftovers = std::fs::read_dir(root)
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with('.'))
            .count();
        assert_eq!(leftovers, 0);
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
    fn ledger_normalizes_whitespace_padded_platforms_and_keys() {
        let ledger = DeliveryLedger::new();
        assert!(ledger.claim(" slack", "send-1"));
        assert!(
            !ledger.claim("slack ", " send-1 "),
            "whitespace-padded claims must deduplicate onto one normalized key"
        );
        assert!(ledger.contains("slack", "send-1"));
        assert_eq!(ledger.len(), 1);

        assert!(
            ledger
                .record(" whatsapp ", " send-2 ", DeliveryStatus::Pending)
                .is_ok()
        );
        let record = ledger.get("whatsapp", "send-2").unwrap();
        assert_eq!(record.platform, "whatsapp");
        assert_eq!(record.idempotency_key, "send-2");
        assert!(!ledger.claim("whatsapp", "send-2"));
        assert_eq!(ledger.len(), 2);

        // Keys that are blank after trimming are still refused.
        assert!(!ledger.claim("  ", "x"));
        assert!(
            ledger
                .record("whatsapp", "\t\n", DeliveryStatus::Failed)
                .is_err()
        );
    }

    #[test]
    fn ledger_lookups_trim_platforms_and_keys_in_every_direction() {
        let ledger = DeliveryLedger::new();
        assert!(ledger.claim(" slack ", " send-1 "));
        assert!(
            ledger.contains(" slack ", " send-1 "),
            "padded contains() must match a padded claim"
        );
        assert!(
            ledger.contains("slack", "send-1"),
            "raw contains() must match a padded claim"
        );
        let record = ledger
            .get(" slack ", " send-1 ")
            .expect("padded get() must match a padded claim");
        assert_eq!(record.platform, "slack");
        assert_eq!(record.idempotency_key, "send-1");
        assert_eq!(
            ledger
                .get("slack", "send-1")
                .expect("raw get() must match")
                .status,
            DeliveryStatus::Pending
        );
        assert!(
            ledger.update_status(" slack ", " send-1 ", DeliveryStatus::Delivered),
            "padded update_status() must match a padded claim"
        );
        assert_eq!(
            ledger.get("slack", "send-1").unwrap().status,
            DeliveryStatus::Delivered
        );

        // The reverse direction: record with padded inputs, look up raw.
        ledger
            .record(" whatsapp ", " send-2 ", DeliveryStatus::Pending)
            .unwrap();
        assert!(ledger.contains(" whatsapp ", " send-2 "));
        assert!(ledger.contains("whatsapp", "send-2"));
        assert_eq!(
            ledger
                .get(" whatsapp ", " send-2 ")
                .unwrap()
                .idempotency_key,
            "send-2"
        );
        assert!(ledger.update_status("whatsapp", "send-2", DeliveryStatus::Failed));
        assert_eq!(
            ledger.get(" whatsapp ", " send-2 ").unwrap().status,
            DeliveryStatus::Failed
        );

        // Keys that are blank after trimming resolve to no entry at all.
        assert!(!ledger.contains(" slack ", " "));
        assert!(!ledger.contains("\t\n", "send-1"));
        assert!(ledger.get(" ", " send-1 ").is_none());
        assert!(!ledger.update_status("  ", " send-1 ", DeliveryStatus::Delivered));
    }

    #[test]
    fn ledger_snapshot_restores_padded_keys_onto_normalized_entries() {
        let padded = DeliveryRecord {
            platform: " slack ".to_owned(),
            idempotency_key: " send-1 ".to_owned(),
            ..DeliveryRecord::new("pad", "pad", DeliveryStatus::Pending)
        };
        let snapshot = LedgerSnapshot {
            version: LEDGER_SNAPSHOT_VERSION,
            entries: vec![padded],
        };
        let json = serde_json::to_string(&snapshot).unwrap();

        let restored = DeliveryLedger::from_json(&json).unwrap();
        assert!(restored.contains(" slack ", " send-1 "));
        assert!(restored.contains("slack", "send-1"));
        let record = restored.get("slack", "send-1").unwrap();
        assert_eq!(record.platform, "slack");
        assert_eq!(record.idempotency_key, "send-1");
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
    fn sniff_media_kind_rejects_utf16_boms_and_invalid_mpeg_headers() {
        // UTF-16LE BOM followed by NUL-interleaved `<script>` markup is not MP3.
        let mut utf16le_script = vec![0xFF, 0xFE];
        utf16le_script.extend_from_slice(b"<\0s\0c\0r\0i\0p\0t\0");
        assert_eq!(sniff_media_kind(&utf16le_script), MediaKind::Unknown);

        // UTF-16BE BOM followed by NUL-prefixed `<svg` markup is not media.
        let mut utf16be_svg = vec![0xFE, 0xFF];
        utf16be_svg.extend_from_slice(b"\0<\0s\0v\0g");
        assert_eq!(sniff_media_kind(&utf16be_svg), MediaKind::Unknown);

        // A UTF-16 BOM ahead of otherwise valid MPEG header fields is still
        // refused: the BOM outranks the frame sync.
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xFE, 0x90, 0x00]),
            MediaKind::Unknown
        );
        assert_eq!(
            sniff_media_kind(&[0xFE, 0xFF, 0x90, 0x00]),
            MediaKind::Unknown
        );

        // Full 4-byte frame headers are required...
        assert_eq!(sniff_media_kind(&[0xFF, 0xFB]), MediaKind::Unknown);
        assert_eq!(sniff_media_kind(&[0xFF, 0xFB, 0x90]), MediaKind::Unknown);
        // ...and their bitrate, layer, version, and sample-rate fields must
        // all be valid.
        assert_eq!(sniff_media_kind(&[0xFF, 0xFB, 0x90, 0x00]), MediaKind::Mp3);
        assert_eq!(sniff_media_kind(&[0xFF, 0xE5, 0x90, 0x00]), MediaKind::Mp3);
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xFB, 0x00, 0x00]),
            MediaKind::Unknown
        );
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xFB, 0xF0, 0x00]),
            MediaKind::Unknown
        );
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xFB, 0x9C, 0x00]),
            MediaKind::Unknown
        );
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xF9, 0x90, 0x00]),
            MediaKind::Unknown
        );
        assert_eq!(
            sniff_media_kind(&[0xFF, 0xE8, 0x90, 0x00]),
            MediaKind::Unknown
        );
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
    fn validate_media_payload_rejects_utf16_boms_and_nul_interleaved_markup() {
        let png = [0x89_u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00];

        // UTF-16LE/UTF-16BE BOMs are refused outright, including the BOM
        // ahead of bytes that would otherwise satisfy the MPEG frame sync.
        let mut utf16le_script = vec![0xFF, 0xFE];
        utf16le_script.extend_from_slice(b"<\0s\0c\0r\0i\0p\0t\0");
        let mut utf16be_html = vec![0xFE, 0xFF];
        utf16be_html.extend_from_slice(b"\0<\0h\0t\0m\0l\0");
        for bom_payload in [
            utf16le_script.as_slice(),
            utf16be_html.as_slice(),
            [0xFF, 0xFE, 0x90, 0x00].as_slice(),
        ] {
            let error = validate_media_payload(bom_payload, 1024).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "UTF-16 BOM payload must be blocked: {bom_payload:?}"
            );
        }

        // Newly forbidden active HTML prologues are refused raw and
        // case-insensitively, standalone and buried inside a valid PNG.
        for tag in [
            b"<body".as_slice(),
            b"<object".as_slice(),
            b"<embed".as_slice(),
            b"<!doctype".as_slice(),
            b"<img".as_slice(),
            b"<details".as_slice(),
            b"<marquee".as_slice(),
        ] {
            let upper: Vec<u8> = tag.iter().map(u8::to_ascii_uppercase).collect();
            for attack in [tag, upper.as_slice()] {
                let error = validate_media_payload(attack, 1024).unwrap_err();
                assert!(
                    matches!(error, HermesError::Security(_)),
                    "standalone attack should be blocked: {attack:?}"
                );
            }
            let mut buried = png.to_vec();
            buried.extend_from_slice(tag);
            let error = validate_media_payload(&buried, 1024).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "PNG polyglot should be blocked: {tag:?}"
            );
        }

        // NUL-interleaved UTF-16LE and UTF-16BE spellings are refused inside
        // otherwise valid PNG bytes.
        for tag in [
            b"<script".as_slice(),
            b"<iframe".as_slice(),
            b"<!doctype".as_slice(),
        ] {
            let mut utf16le = png.to_vec();
            let mut big_endian_utf16 = png.to_vec();
            for &byte in tag {
                utf16le.extend_from_slice(&[byte, 0x00]);
                big_endian_utf16.extend_from_slice(&[0x00, byte]);
            }
            for carrier in [utf16le.as_slice(), big_endian_utf16.as_slice()] {
                let error = validate_media_payload(carrier, 1024).unwrap_err();
                assert!(
                    matches!(error, HermesError::Security(_)),
                    "NUL-interleaved attack should be blocked: {carrier:?}"
                );
            }
        }

        // A scrambled spelling that merely interleaves other bytes is not a
        // NUL-interleaved match and stays a valid PNG.
        let mut scrambled = png.to_vec();
        scrambled.extend_from_slice(b"<xscript");
        assert!(validate_media_payload(&scrambled, 1024).is_ok());
    }

    #[test]
    fn nul_ignoring_matcher_handles_overlaps_restarts_and_case() {
        // NUL-interleaved UTF-16LE/UTF-16BE spellings match.
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"<\0s\0c\0r\0i\0p\0t",
            b"<script"
        ));
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"\0<\0s\0c\0r\0i\0p\0t",
            b"<script"
        ));
        // Matching is ASCII case-insensitive.
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"<\0S\0C\0R\0I\0P\0T",
            b"<script"
        ));
        // Overlapping prefixes restart correctly after a mismatch.
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"<<script",
            b"<script"
        ));
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"<scr<script>",
            b"<script"
        ));
        assert!(contains_ascii_ignore_case_ignoring_nuls(
            b"a\0a\0a\0b",
            b"aab"
        ));
        assert!(contains_ascii_ignore_case_ignoring_nuls(b"aab", b"aab"));
        // Non-NUL interruptions do not match: the matcher looks for a
        // substring of the NUL-stripped stream, not a subsequence.
        assert!(!contains_ascii_ignore_case_ignoring_nuls(
            b"<xscript",
            b"<script"
        ));
        assert!(!contains_ascii_ignore_case_ignoring_nuls(
            b"<scrip", b"<script"
        ));
        assert!(!contains_ascii_ignore_case_ignoring_nuls(
            b"script>", b"<script"
        ));
        // Empty and oversized needles never match.
        assert!(!contains_ascii_ignore_case_ignoring_nuls(b"anything", b""));
        let oversized_needle = [b'x'; MAX_MARKUP_TAG_LEN + 1];
        assert!(!contains_ascii_ignore_case_ignoring_nuls(
            b"padding",
            &oversized_needle
        ));
    }

    #[test]
    fn forbidden_markup_tags_fit_the_nul_ignoring_matcher() {
        assert_eq!(FORBIDDEN_MARKUP_TAGS.len(), 12);
        for tag in FORBIDDEN_MARKUP_TAGS {
            assert!(!tag.is_empty());
            assert!(
                tag.len() <= MAX_MARKUP_TAG_LEN,
                "{tag:?} exceeds the on-stack failure table"
            );
            assert!(!tag.contains(&0x00), "{tag:?} contains a NUL byte");
            assert!(
                tag.iter().all(|byte| byte.to_ascii_lowercase() == *byte),
                "{tag:?} must be ASCII lowercase"
            );
            assert!(tag.starts_with(b"<"), "{tag:?} must be a tag prologue");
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

    #[test]
    fn media_markers_apply_ssrf_policy_to_http_urls() {
        let private_10 = format!("http://{}/a.png", std::net::Ipv4Addr::new(10, 0, 0, 1));
        let private_172 = format!("http://{}/a.png", std::net::Ipv4Addr::new(172, 16, 0, 1));
        let private_192 = format!("http://{}/a.png", std::net::Ipv4Addr::new(192, 168, 1, 1));
        let cred_url = concat!("https://user:pass", "@", "example.com/a.png");
        let markers = vec![
            "https://example.com/a.png".to_owned(),
            "http://example.com/b.png".to_owned(),
            "http://127.0.0.1:8080/secret.png".to_owned(),
            "HTTP://127.0.0.1/secret.png".to_owned(),
            "http://[::1]/secret.png".to_owned(),
            private_10.clone(),
            private_172.clone(),
            private_192.clone(),
            "http://localhost/admin.png".to_owned(),
            "http://169.254.169.254/latest/meta-data/".to_owned(),
            cred_url.to_owned(),
            "http://".to_owned(),
        ];
        let allowed = vec![
            "https://example.com/a.png".to_owned(),
            "http://example.com/b.png".to_owned(),
        ];
        assert_eq!(filter_safe_media_markers(markers, None), allowed);
        let blocked_markers = vec![
            " http://example.com/a.png".to_owned(),
            "http://example.com/a.png ".to_owned(),
        ];
        assert_eq!(
            filter_safe_media_markers(blocked_markers, None),
            Vec::<String>::new()
        );

        let text = format!(
            "before\n\
            MEDIA:https://example.com/a.png\n\
            MEDIA:http://example.com/b.png\n\
            MEDIA:http://127.0.0.1:8080/secret.png\n\
            MEDIA:HTTP://127.0.0.1/secret.png\n\
            MEDIA:http://[::1]/secret.png\n\
            MEDIA:{private_10}\n\
            MEDIA:{private_172}\n\
            MEDIA:{private_192}\n\
            MEDIA:http://localhost/admin.png\n\
            MEDIA:http://169.254.169.254/latest/meta-data/\n\
            MEDIA:{cred_url}\n\
            MEDIA:http://\n\
            after"
        );
        let fixture = OutboundFixture::new();
        let (cleaned, extracted) = extract_safe_media_markers_with_policy(&text, &fixture.policy);
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(extracted, allowed);

        let (cleaned, extracted) = extract_safe_media_markers(&text, None);
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(extracted, allowed);
    }

    #[test]
    fn policy_marker_filter_blocks_broad_roots_credentials_and_device_paths() {
        let fixture = OutboundFixture::new();
        let workspace_file = path_string(&fixture.workspace.join("report.png"));
        let blocked = vec![
            "/".to_owned(),
            path_string(&fixture.home),
            path_string(&fixture.active_profile),
            path_string(&fixture.home.join("backup/.ssh/id_ed25519")),
            path_string(&fixture.workspace.join("_netrc")),
            path_string(&fixture.workspace.join(".bashrc")),
            path_string(&fixture.workspace.join(".zshrc")),
            path_string(&fixture.workspace.join(".profile")),
            r"\??\C:\secret.txt".to_owned(),
            r"\\server\share\report.png".to_owned(),
            "//server/share/report.png".to_owned(),
            "C:CON".to_owned(),
            "report/PRN.txt".to_owned(),
        ];
        let kept = filter_safe_media_markers_with_policy(blocked, &fixture.policy);
        assert!(kept.is_empty(), "unexpected markers kept: {kept:?}");

        let allowed =
            filter_safe_media_markers_with_policy(vec![workspace_file.clone()], &fixture.policy);
        assert_eq!(allowed, vec![workspace_file]);
    }

    #[test]
    fn policy_marker_filter_blocks_active_root_and_sibling_hermes_stores() {
        let fixture = OutboundFixture::new();
        let protected = [
            "config.yaml",
            "sessions/session.json",
            "browser-profile/default/preferences.json",
            "platforms/pairing/request.json",
            "skills/.hub/token.json",
        ];
        let mut markers = Vec::new();
        for root in [
            &fixture.active_profile,
            &fixture.root_profile,
            &fixture.sibling_profile,
        ] {
            for relative in protected {
                markers.push(path_string(&root.join(relative)));
            }
        }
        let kept = filter_safe_media_markers_with_policy(markers, &fixture.policy);
        assert!(kept.is_empty(), "unexpected markers kept: {kept:?}");
    }

    #[test]
    fn policy_marker_filter_allows_http_urls_and_workspace_files() {
        let fixture = OutboundFixture::new();
        let report = path_string(&fixture.workspace.join("report.png"));
        let markers = vec![
            "https://example.com/report.png".to_owned(),
            report.clone(),
            "http://example.com/chart.png".to_owned(),
        ];
        let kept = filter_safe_media_markers_with_policy(markers.clone(), &fixture.policy);
        assert_eq!(kept, markers);
    }

    #[test]
    fn extract_safe_media_markers_with_policy_strips_tokens_and_filters_targets() {
        let fixture = OutboundFixture::new();
        let report = path_string(&fixture.workspace.join("report.png"));
        let hermes_config = path_string(&fixture.active_profile.join("config.yaml"));
        let text = format!(
            "before\nMEDIA:{report}\nMEDIA:{hermes_config}\nMEDIA:https://example.com/report.png\nafter"
        );
        let (cleaned, markers) = extract_safe_media_markers_with_policy(&text, &fixture.policy);
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(
            markers,
            vec![report, "https://example.com/report.png".to_owned()]
        );
    }

    #[test]
    fn policy_only_marker_filter_rejects_every_tilde_local_marker() {
        let fixture = OutboundFixture::new();
        let tilde_markers = vec![
            "~".to_owned(),
            "~/report.png".to_owned(),
            r"~\report.png".to_owned(),
            "~user/report.png".to_owned(),
            "~/.hermes/profiles/work/sessions/session.json".to_owned(),
            r"~\.hermes\profiles\work\sessions\session.json".to_owned(),
            "~/.hermes/platforms/pairing/tokens.json".to_owned(),
            "~/.hermes/browser-profile/Cookies".to_owned(),
            "~/.hermes/state.db".to_owned(),
        ];
        let kept = filter_safe_media_markers_with_policy(tilde_markers.clone(), &fixture.policy);
        assert!(kept.is_empty(), "unexpected markers kept: {kept:?}");

        let mut text = String::from("before\n");
        for marker in &tilde_markers {
            text.push_str("MEDIA:");
            text.push_str(marker);
            text.push('\n');
        }
        text.push_str("MEDIA:https://example.com/safe.png\nafter");
        let (cleaned, extracted) = extract_safe_media_markers_with_policy(&text, &fixture.policy);
        assert_eq!(cleaned, "before\nafter");
        assert_eq!(extracted, vec!["https://example.com/safe.png".to_owned()]);
    }

    #[test]
    fn home_marker_filter_blocks_unexpanded_tilde_user_and_bare_tilde() {
        let fixture = OutboundFixture::new();
        let blocked = vec![
            "~".to_owned(),
            "~root/.ssh/id_rsa".to_owned(),
            "~root/report.png".to_owned(),
            "~otheruser/chart.png".to_owned(),
        ];
        let kept = filter_safe_media_markers(blocked, Some(&fixture.home));
        assert!(kept.is_empty(), "unexpected markers kept: {kept:?}");

        // `~/` and `~\` markers keep flowing through home expansion instead
        // of the blanket tilde refusal.
        let expandable = vec!["~/chart.png".to_owned(), r"~\chart.png".to_owned()];
        assert_eq!(
            filter_safe_media_markers(expandable.clone(), Some(&fixture.home)),
            expandable
        );

        // Without a home every tilde marker stays refused, including the
        // expandable spellings.
        let no_home = vec![
            "~/chart.png".to_owned(),
            "~root/x.png".to_owned(),
            "~".to_owned(),
        ];
        assert_eq!(
            filter_safe_media_markers(no_home, None),
            Vec::<String>::new()
        );
    }

    #[test]
    fn home_marker_filter_blocks_policy_roots_rc_files_devices_and_hermes_stores() {
        let fixture = OutboundFixture::new();
        let workspace_file = path_string(&fixture.workspace.join("report.png"));
        let mut markers = vec![
            "/".to_owned(),
            path_string(&fixture.home),
            path_string(&fixture.home.join("_netrc")),
            path_string(&fixture.home.join(".bashrc")),
            path_string(&fixture.home.join(".zshrc")),
            path_string(&fixture.home.join(".profile")),
            r"\??\C:\secret.txt".to_owned(),
            r"\\server\share\payload.png".to_owned(),
            "C:CON".to_owned(),
            path_string(&fixture.home.join(".hermes/config.yaml")),
            path_string(&fixture.home.join(".hermes/sessions/session.json")),
            path_string(
                &fixture
                    .home
                    .join(".hermes/browser-profile/preferences.json"),
            ),
            path_string(&fixture.home.join(".hermes/platforms/pairing/request.json")),
            path_string(&fixture.home.join(".hermes/skills/.hub/token.json")),
        ];
        markers.push(workspace_file.clone());
        markers.push("https://example.com/report.png".to_owned());
        let kept = filter_safe_media_markers(markers, Some(&fixture.home));
        assert_eq!(
            kept,
            vec![workspace_file, "https://example.com/report.png".to_owned()]
        );
    }

    #[test]
    fn default_home_policy_marks_incomplete_profile_discovery() {
        let fixture = OutboundFixture::new();
        let defaults = default_outbound_policy(Some(&fixture.home));
        assert!(!defaults.incomplete_profiles);

        let hermes = fixture.home.join(".hermes");
        std::fs::create_dir_all(&hermes).unwrap();
        std::fs::write(hermes.join("profiles"), b"not a directory").unwrap();
        let incomplete = default_outbound_policy(Some(&fixture.home));
        assert!(incomplete.incomplete_profiles);
    }

    #[test]
    fn incomplete_profile_discovery_fails_closed_for_all_local_markers() {
        let fixture = OutboundFixture::new();
        let external_profile = fixture.temporary_directory.path().join("external-profile");
        write_outbound_file(
            &external_profile.join("sessions/session.json"),
            b"{\"secret\":true}",
        );
        write_outbound_file(&fixture.workspace.join("report.png"), PNG_PAYLOAD);

        let hermes = fixture.home.join(".hermes");
        let profiles_dir = hermes.join("profiles");
        std::fs::create_dir_all(&hermes).unwrap();
        std::fs::write(&profiles_dir, b"not a directory").unwrap();

        let external_marker = path_string(&external_profile.join("sessions/session.json"));
        let private_marker = "/srv/private/sessions/session.json".to_owned();
        let workspace_marker = path_string(&fixture.workspace.join("report.png"));
        let nested_marker = path_string(&profiles_dir.join("work/sessions/session.json"));
        let remote_marker = "https://example.com/chart.png".to_owned();
        let kept = filter_safe_media_markers(
            vec![
                external_marker,
                private_marker,
                workspace_marker,
                nested_marker,
                remote_marker.clone(),
            ],
            Some(&fixture.home),
        );
        assert_eq!(kept, vec![remote_marker]);
    }

    #[cfg(unix)]
    #[test]
    fn default_home_marker_filter_blocks_symlinked_profiles_and_resolved_targets() {
        let fixture = OutboundFixture::new();
        let external_profile = fixture.temporary_directory.path().join("external-profile");
        let external_session = external_profile.join("sessions/session.json");
        write_outbound_file(&external_session, b"{\"secret\":true}");
        let profiles_dir = fixture.home.join(".hermes/profiles");
        std::fs::create_dir_all(&profiles_dir).unwrap();
        let work_profile = profiles_dir.join("work");
        symlink(&external_profile, &work_profile).unwrap();

        let lexical_marker = path_string(&work_profile.join("sessions/session.json"));
        let resolved_marker = path_string(&external_session);
        let kept = filter_safe_media_markers(
            vec![
                lexical_marker.clone(),
                resolved_marker.clone(),
                "https://example.com/report.png".to_owned(),
            ],
            Some(&fixture.home),
        );
        assert_eq!(kept, vec!["https://example.com/report.png".to_owned()]);

        let text = format!("MEDIA:{lexical_marker}\nMEDIA:{resolved_marker}\nbody");
        let (cleaned, extracted) = extract_safe_media_markers(&text, Some(&fixture.home));
        assert_eq!(cleaned, "body");
        assert!(
            extracted.is_empty(),
            "unexpected markers kept: {extracted:?}"
        );
    }

    #[test]
    fn read_safe_outbound_media_file_accepts_valid_png_and_pdf() {
        let fixture = OutboundFixture::new();
        let image_path = fixture.workspace.join("report.png");
        let document_path = fixture.workspace.join("report.pdf");
        write_outbound_file(&image_path, PNG_PAYLOAD);
        write_outbound_file(&document_path, PDF_DOCUMENT);

        let png = read_safe_outbound_media_file(&image_path, &fixture.policy, 1024).unwrap();
        assert_eq!(
            png.canonical_path,
            std::fs::canonicalize(&image_path).unwrap()
        );
        assert_eq!(png.kind, MediaKind::Png);
        assert_eq!(png.bytes, PNG_PAYLOAD);

        let pdf = read_safe_outbound_media_file(&document_path, &fixture.policy, 1024).unwrap();
        assert_eq!(
            pdf.canonical_path,
            std::fs::canonicalize(&document_path).unwrap()
        );
        assert_eq!(pdf.kind, MediaKind::Pdf);
        assert_eq!(pdf.bytes, PDF_DOCUMENT);

        assert!(matches!(
            read_safe_outbound_media_file(&image_path, &fixture.policy, 0),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            read_safe_outbound_media_file(
                &fixture.workspace.join("missing.png"),
                &fixture.policy,
                1024
            ),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn read_safe_outbound_media_file_rejects_credentials_and_symlinks_to_secrets() {
        let fixture = OutboundFixture::new();
        let ssh_key = fixture.home.join(".ssh/id_ed25519");
        let env_file = fixture.workspace.join(".env");
        let hermes_config = fixture.active_profile.join("config.yaml");
        write_outbound_file(&ssh_key, PNG_PAYLOAD);
        write_outbound_file(&env_file, PNG_PAYLOAD);
        write_outbound_file(&hermes_config, PDF_DOCUMENT);

        let home_string = path_string(&fixture.home);
        for blocked in [&ssh_key, &env_file, &hermes_config] {
            let error = read_safe_outbound_media_file(blocked, &fixture.policy, 1024).unwrap_err();
            let message = error.to_string();
            assert!(matches!(error, HermesError::Security(_)), "{message}");
            assert!(!message.contains(home_string.as_str()), "{message}");
        }

        #[cfg(unix)]
        {
            let credential_alias = fixture.workspace.join("innocent.png");
            symlink(&ssh_key, &credential_alias).unwrap();
            let error = read_safe_outbound_media_file(&credential_alias, &fixture.policy, 1024)
                .unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error:?}");

            let source_image = fixture.workspace.join("real.png");
            write_outbound_file(&source_image, PNG_PAYLOAD);
            let linked_image = fixture.workspace.join("linked.png");
            symlink(&source_image, &linked_image).unwrap();
            let loaded =
                read_safe_outbound_media_file(&linked_image, &fixture.policy, 1024).unwrap();
            assert_eq!(
                loaded.canonical_path,
                std::fs::canonicalize(&source_image).unwrap()
            );
            assert_eq!(loaded.kind, MediaKind::Png);
        }
    }

    #[test]
    fn read_safe_outbound_media_file_rejects_empty_and_oversized_files() {
        let fixture = OutboundFixture::new();
        let empty_path = fixture.workspace.join("empty.png");
        write_outbound_file(&empty_path, b"");
        assert!(matches!(
            read_safe_outbound_media_file(&empty_path, &fixture.policy, 1024),
            Err(HermesError::Validation(_))
        ));

        let mut oversized_payload = PNG_PAYLOAD.to_vec();
        oversized_payload.extend_from_slice(&[0_u8; 128]);
        let oversized_path = fixture.workspace.join("large.png");
        write_outbound_file(&oversized_path, &oversized_payload);
        assert!(matches!(
            read_safe_outbound_media_file(&oversized_path, &fixture.policy, 64),
            Err(HermesError::Validation(_))
        ));

        let boundary_path = fixture.workspace.join("boundary.png");
        write_outbound_file(&boundary_path, PNG_PAYLOAD);
        let loaded =
            read_safe_outbound_media_file(&boundary_path, &fixture.policy, PNG_PAYLOAD.len())
                .unwrap();
        assert_eq!(loaded.bytes, PNG_PAYLOAD);
        assert!(matches!(
            read_safe_outbound_media_file(&boundary_path, &fixture.policy, PNG_PAYLOAD.len() - 1),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn read_safe_outbound_media_file_rejects_executables_and_markup_polyglots() {
        let fixture = OutboundFixture::new();

        let elf_path = fixture.workspace.join("tool.png");
        write_outbound_file(&elf_path, b"\x7fELF\x02\x01\x01\x00");
        let elf_error =
            read_safe_outbound_media_file(&elf_path, &fixture.policy, 1024).unwrap_err();
        assert!(
            matches!(elf_error, HermesError::Security(_)),
            "{elf_error:?}"
        );

        let script_path = fixture.workspace.join("script.png");
        write_outbound_file(&script_path, b"#!/bin/sh\nrm -rf /\n");
        assert!(matches!(
            read_safe_outbound_media_file(&script_path, &fixture.policy, 1024),
            Err(HermesError::Security(_))
        ));

        let mut polyglot = PNG_PAYLOAD.to_vec();
        polyglot.extend_from_slice(b"<script>alert(1)</script>");
        let polyglot_path = fixture.workspace.join("polyglot.png");
        write_outbound_file(&polyglot_path, &polyglot);
        let polyglot_error =
            read_safe_outbound_media_file(&polyglot_path, &fixture.policy, 1024).unwrap_err();
        assert!(
            matches!(polyglot_error, HermesError::Security(_)),
            "{polyglot_error:?}"
        );

        let mut svg_polyglot = PNG_PAYLOAD.to_vec();
        svg_polyglot.extend_from_slice(b"<svg onload=alert(1)>");
        let svg_path = fixture.workspace.join("vector.png");
        write_outbound_file(&svg_path, &svg_polyglot);
        assert!(matches!(
            read_safe_outbound_media_file(&svg_path, &fixture.policy, 1024),
            Err(HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn open_verified_outbound_regular_file_rejects_swaps_after_initial_policy_check() {
        let fixture = OutboundFixture::new();

        // Symlink replacement after initial validation fails O_NOFOLLOW open.
        let symlink_target = fixture.workspace.join("symlink-target.png");
        let symlink_benign = fixture.workspace.join("symlink-benign.png");
        write_outbound_file(&symlink_target, PNG_PAYLOAD);
        write_outbound_file(&symlink_benign, PNG_PAYLOAD);
        let symlink_error = open_verified_outbound_regular_file_with_hooks(
            &symlink_benign,
            &fixture.policy,
            || {
                std::fs::remove_file(&symlink_benign).unwrap();
                symlink(&symlink_target, &symlink_benign).unwrap();
            },
            || {},
        )
        .unwrap_err();
        assert!(
            matches!(symlink_error, HermesError::Security(_)),
            "{symlink_error:?}"
        );

        // Regular-file replacement after initial validation changes the inode.
        let swap_benign = fixture.workspace.join("swap-benign.png");
        let swap_replacement = fixture.workspace.join("swap-replacement.png");
        write_outbound_file(&swap_benign, PNG_PAYLOAD);
        write_outbound_file(&swap_replacement, PDF_DOCUMENT);
        let regular_error = open_verified_outbound_regular_file_with_hooks(
            &swap_benign,
            &fixture.policy,
            || {
                std::fs::rename(&swap_replacement, &swap_benign).unwrap();
            },
            || {},
        )
        .unwrap_err();
        assert!(
            matches!(regular_error, HermesError::Security(_)),
            "{regular_error:?}"
        );

        // An unmodified path still opens through the same helper.
        let clean = fixture.workspace.join("clean.png");
        write_outbound_file(&clean, PNG_PAYLOAD);
        let (canonical, mut file) =
            open_verified_outbound_regular_file(&clean, &fixture.policy).unwrap();
        assert_eq!(canonical, std::fs::canonicalize(&clean).unwrap());
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut bytes).unwrap();
        assert_eq!(bytes, PNG_PAYLOAD);
    }

    #[cfg(unix)]
    #[test]
    fn open_verified_outbound_regular_file_rejects_swaps_after_open_before_recheck() {
        let fixture = OutboundFixture::new();

        // Replacing the path with another regular file after open changes the
        // inode behind the descriptor before the post-open recheck.
        let regular_benign = fixture.workspace.join("post-open-benign.png");
        let regular_replacement = fixture.workspace.join("post-open-replacement.png");
        write_outbound_file(&regular_benign, PNG_PAYLOAD);
        write_outbound_file(&regular_replacement, PDF_DOCUMENT);
        let regular_error = open_verified_outbound_regular_file_with_hooks(
            &regular_benign,
            &fixture.policy,
            || {},
            || {
                std::fs::rename(&regular_replacement, &regular_benign).unwrap();
            },
        )
        .unwrap_err();
        assert!(
            matches!(regular_error, HermesError::Security(_)),
            "{regular_error:?}"
        );

        // Replacing the path with a symlink after open changes what the caller
        // path resolves to before the post-open recheck.
        let symlink_target = fixture.workspace.join("post-open-target.png");
        let symlink_benign = fixture.workspace.join("post-open-symlink.png");
        write_outbound_file(&symlink_target, PNG_PAYLOAD);
        write_outbound_file(&symlink_benign, PNG_PAYLOAD);
        let symlink_error = open_verified_outbound_regular_file_with_hooks(
            &symlink_benign,
            &fixture.policy,
            || {},
            || {
                std::fs::remove_file(&symlink_benign).unwrap();
                symlink(&symlink_target, &symlink_benign).unwrap();
            },
        )
        .unwrap_err();
        assert!(
            matches!(symlink_error, HermesError::Security(_)),
            "{symlink_error:?}"
        );
    }

    #[test]
    fn open_safe_profile_export_files_opens_safe_documents_and_skips_sensitive_entries() {
        let fixture = OutboundFixture::new();
        let safe_doc = fixture.workspace.join("report.md");
        let notes = fixture.workspace.join("notes.txt");
        let profile_doc = fixture.active_profile.join("profile-notes.md");
        write_outbound_file(&safe_doc, b"# Report\n");
        write_outbound_file(&notes, b"notes\n");
        write_outbound_file(&profile_doc, b"# Profile\n");

        let blocked = [
            fixture.home.join(".env"),
            fixture.active_profile.join("config.yaml"),
            fixture.active_profile.join("sessions/session.json"),
            fixture
                .active_profile
                .join("browser-profile/default/preferences.json"),
            fixture
                .active_profile
                .join("platforms/pairing/request.json"),
            fixture.home.join(".ssh/id_ed25519"),
            fixture.home.join("_netrc"),
            fixture.home.join(".zshrc"),
        ];
        for path in &blocked {
            write_outbound_file(path, b"sensitive\n");
        }

        let directories = [
            fixture.workspace.clone(),
            fixture.home.clone(),
            fixture.active_profile.clone(),
            fixture.active_profile.join("sessions"),
            fixture.active_profile.join("browser-profile"),
            fixture.active_profile.join("platforms/pairing"),
        ];
        let missing = fixture.workspace.join("missing.md");

        let mut candidates = vec![
            fixture.active_profile.clone(),
            missing,
            safe_doc.clone(),
            blocked[0].clone(),
            notes.clone(),
            safe_doc.clone(),
        ];
        candidates.extend(directories);
        candidates.extend(blocked[1..].iter().cloned());
        #[cfg(unix)]
        {
            let hard_link = fixture.workspace.join("report-hardlink.md");
            std::fs::hard_link(&safe_doc, &hard_link).unwrap();
            candidates.push(hard_link);
        }
        candidates.push(profile_doc.clone());

        let mut opened = open_safe_profile_export_files(candidates, &fixture.policy);
        let paths = opened
            .iter()
            .map(|entry| entry.canonical_path.clone())
            .collect::<Vec<_>>();
        assert_eq!(
            paths,
            vec![
                std::fs::canonicalize(&safe_doc).unwrap(),
                std::fs::canonicalize(&notes).unwrap(),
                std::fs::canonicalize(&profile_doc).unwrap(),
            ]
        );

        let mut report_bytes = Vec::new();
        std::io::Read::read_to_end(&mut opened[0].file, &mut report_bytes).unwrap();
        assert_eq!(report_bytes, b"# Report\n");
        let mut note_bytes = Vec::new();
        std::io::Read::read_to_end(&mut opened[1].file, &mut note_bytes).unwrap();
        assert_eq!(note_bytes, b"notes\n");
        let mut profile_bytes = Vec::new();
        std::io::Read::read_to_end(&mut opened[2].file, &mut profile_bytes).unwrap();
        assert_eq!(profile_bytes, b"# Profile\n");
    }

    #[cfg(unix)]
    #[test]
    fn open_safe_profile_export_files_skips_symlinks() {
        let fixture = OutboundFixture::new();
        let safe_doc = fixture.workspace.join("report.md");
        write_outbound_file(&safe_doc, b"# Report\n");
        let secret = fixture.home.join(".ssh/id_ed25519");
        write_outbound_file(&secret, b"secret\n");

        let credential_link = fixture.workspace.join("secret-link.md");
        symlink(&secret, &credential_link).unwrap();
        let linked_doc = fixture.workspace.join("safe-link.md");
        symlink(&safe_doc, &linked_doc).unwrap();

        let mut opened = open_safe_profile_export_files(
            [linked_doc, credential_link, safe_doc.clone()],
            &fixture.policy,
        );
        assert_eq!(opened.len(), 1);
        assert_eq!(
            opened[0].canonical_path,
            std::fs::canonicalize(&safe_doc).unwrap()
        );
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut opened[0].file, &mut bytes).unwrap();
        assert_eq!(bytes, b"# Report\n");
    }
    #[test]
    fn read_safe_outbound_media_file_with_secrets_rejects_embedded_credentials() {
        let fixture = OutboundFixture::new();
        let mut secret_png = PNG_PAYLOAD.to_vec();
        secret_png.extend_from_slice(b"synth-media-secret-99");
        let secret_path = fixture.workspace.join("carrier.png");
        write_outbound_file(&secret_path, &secret_png);

        let mut scope = SecretScope::in_memory();
        scope
            .set("SYNTHETIC_MEDIA_SECRET", "synth-media-secret-99")
            .unwrap();

        // The scoped-secret scan runs before payload validation, so a payload
        // that is a valid PNG on its own is refused once it carries the value.
        assert!(matches!(
            read_safe_outbound_media_file_with_secrets(&secret_path, &fixture.policy, &scope, 1024),
            Err(HermesError::Security(_))
        ));
        assert!(
            read_safe_outbound_media_file_with_secrets(
                &secret_path,
                &fixture.policy,
                &SecretScope::in_memory(),
                1024
            )
            .is_ok()
        );

        // A private-key header embedded in a valid PNG is refused.
        let mut keyed_png = PNG_PAYLOAD.to_vec();
        keyed_png.extend_from_slice(
            concat!(
                "-----BEGIN ",
                "RSA PRIVATE KEY-----\nsynthetic\n-----END ",
                "RSA PRIVATE KEY-----\n"
            )
            .as_bytes(),
        );
        let keyed_path = fixture.workspace.join("keyed.png");
        write_outbound_file(&keyed_path, &keyed_png);
        assert!(matches!(
            read_safe_outbound_media_file_with_secrets(
                &keyed_path,
                &fixture.policy,
                &SecretScope::default(),
                1024
            ),
            Err(HermesError::Security(_))
        ));

        // Oversized and empty payloads keep their existing validation errors.
        assert!(matches!(
            read_safe_outbound_media_file_with_secrets(
                &secret_path,
                &fixture.policy,
                &SecretScope::in_memory(),
                4
            ),
            Err(HermesError::Validation(_))
        ));
        let empty_path = fixture.workspace.join("empty.png");
        write_outbound_file(&empty_path, b"");
        assert!(matches!(
            read_safe_outbound_media_file_with_secrets(
                &empty_path,
                &fixture.policy,
                &SecretScope::in_memory(),
                1024
            ),
            Err(HermesError::Validation(_))
        ));
    }
}
