#![forbid(unsafe_code)]

//! Pure-Rust `multipart/form-data` transport for verified outbound media.
//!
//! Every upload starts from [`prepare_telegram_outbound_upload`], which runs
//! [`OutboundUploadScanner::scan_and_read_file`] before any byte reaches the
//! wire. The resulting [`PreparedOutboundUpload`] pins the verified canonical
//! path, the scanned SHA-256 digest, and the exact bytes that passed the guard,
//! so an attachment cannot be swapped between validation and encoding.
//!
//! [`PreparedOutboundUpload`] can only be produced by the scanner; there is no
//! other constructor. Media classification is fail-closed: executables,
//! scripts, and HTML/SVG/XML markup are refused instead of being downgraded to
//! a document upload.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope};
use hermes_security::{OutboundSafetyPolicy, OutboundUploadScanner, UploadScanOutcome};
use tokio::sync::Semaphore;
use uuid::Uuid;

/// Maximum attachment filename length retained in a multipart header.
const MAX_UPLOAD_FILENAME_CHARS: usize = 128;

/// Maximum number of boundary candidates tried before failing closed.
const MAX_BOUNDARY_ATTEMPTS: usize = 16;

/// Fixed prefix shared by every generated multipart boundary.
const BOUNDARY_PREFIX: &str = "----hermesFormBoundary";

/// Maximum accepted multipart boundary length per RFC 2046.
const MAX_BOUNDARY_CHARS: usize = 70;

/// Fallback attachment filename used when the source name sanitizes to empty.
const DEFAULT_UPLOAD_FILENAME: &str = "attachment";

/// Maximum direct sibling profiles inspected beneath one Hermes root.
const MAX_DISCOVERED_HERMES_PROFILES: usize = 256;

/// Default size limit for one Telegram media attachment.
pub const DEFAULT_OUTBOUND_MEDIA_MAX_BYTES: usize = 20 * 1024 * 1024;

/// Default number of concurrent blocking media preparations per guard.
pub const DEFAULT_MEDIA_PREPARATION_PERMITS: usize = 4;

/// Binary executable magics rejected at byte zero.
const REJECTED_BINARY_PREFIXES: [&[u8]; 11] = [
    b"\x7FELF",
    b"MZ",
    &[0xFE, 0xED, 0xFA, 0xCE],
    &[0xFE, 0xED, 0xFA, 0xCF],
    &[0xCE, 0xFA, 0xED, 0xFE],
    &[0xCF, 0xFA, 0xED, 0xFE],
    &[0xCA, 0xFE, 0xBA, 0xBE],
    &[0xBE, 0xBA, 0xFE, 0xCA],
    &[0xCA, 0xFE, 0xBA, 0xBF],
    &[0xBF, 0xBA, 0xFE, 0xCA],
    &[0xBE, 0xBA, 0xFE, 0xCA],
];

/// Active markup fragments rejected case-insensitively anywhere in a payload.
const FORBIDDEN_MARKUP: [&[u8]; 21] = [
    b"<!doctype",
    b"<html",
    b"<head",
    b"<body",
    b"<script",
    b"<svg",
    b"<xml",
    b"<?xml",
    b"<iframe",
    b"<object",
    b"<embed",
    b"<img",
    b"<math",
    b"<style",
    b"<link",
    b"<meta",
    b"<form",
    b"javascript:",
    b"vbscript:",
    b"data:text/html",
    b"<base",
];

/// Inline HTML event handlers rejected when followed by optional whitespace and `=`.
const HTML_EVENT_HANDLERS: [&[u8]; 34] = [
    b"onabort",
    b"onblur",
    b"onchange",
    b"onclick",
    b"oncontextmenu",
    b"ondblclick",
    b"ondrag",
    b"ondragend",
    b"ondragenter",
    b"ondragleave",
    b"ondragover",
    b"ondragstart",
    b"ondrop",
    b"onerror",
    b"onfocus",
    b"oninput",
    b"oninvalid",
    b"onkeydown",
    b"onkeypress",
    b"onkeyup",
    b"onload",
    b"onmousedown",
    b"onmouseenter",
    b"onmouseleave",
    b"onmousemove",
    b"onmouseout",
    b"onmouseover",
    b"onmouseup",
    b"onreset",
    b"onscroll",
    b"onselect",
    b"onsubmit",
    b"ontouchstart",
    b"onwheel",
];

/// Filename extensions that can be opened as active web or script content.
const ACTIVE_SCRIPT_EXTENSIONS: [&str; 18] = [
    "html", "htm", "xhtml", "svg", "xml", "js", "mjs", "cjs", "sh", "bash", "zsh", "ps1", "bat",
    "cmd", "exe", "dll", "so", "dylib",
];

/// Media class carried by one Telegram Bot API upload call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramMediaKind {
    /// A PNG, JPEG, GIF, or WebP image sent with `sendPhoto`.
    Photo,
    /// An MP3, WAV, FLAC, M4A, or non-Opus Ogg payload sent with `sendAudio`.
    Audio,
    /// An Opus voice note sent with `sendVoice`.
    Voice,
    /// A PDF, plain-text, or otherwise safe payload sent with `sendDocument`.
    Document,
}

impl TelegramMediaKind {
    /// Return the Bot API method that carries this media kind.
    pub fn telegram_method(self) -> &'static str {
        match self {
            Self::Photo => "sendPhoto",
            Self::Audio => "sendAudio",
            Self::Voice => "sendVoice",
            Self::Document => "sendDocument",
        }
    }

    /// Return the Bot API form field that carries this media kind.
    pub fn telegram_field(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Audio => "audio",
            Self::Voice => "voice",
            Self::Document => "document",
        }
    }
}

/// Verified outbound upload ready for multipart encoding.
///
/// Every field is private: the only constructor is
/// [`prepare_telegram_outbound_upload`], which requires a clean
/// [`OutboundUploadScanner`] scan.
pub struct PreparedOutboundUpload {
    canonical_path: PathBuf,
    filename: String,
    kind: TelegramMediaKind,
    mime_type: &'static str,
    sha256_hex: String,
    bytes: Vec<u8>,
}

impl PreparedOutboundUpload {
    /// Canonical path whose identity and content were verified.
    pub fn canonical_path(&self) -> &Path {
        &self.canonical_path
    }

    /// Sanitized attachment filename used in the multipart header.
    pub fn filename(&self) -> &str {
        &self.filename
    }

    /// Classified media kind of the verified payload.
    pub fn kind(&self) -> TelegramMediaKind {
        self.kind
    }

    /// Canonical MIME type of the verified payload.
    pub fn mime_type(&self) -> &'static str {
        self.mime_type
    }

    /// Lowercase hexadecimal SHA-256 digest of the verified payload.
    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    /// Exact bytes that passed outbound scanning.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl fmt::Debug for PreparedOutboundUpload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedOutboundUpload")
            .field("canonical_path", &self.canonical_path)
            .field("filename", &self.filename)
            .field("kind", &self.kind)
            .field("mime_type", &self.mime_type)
            .field("sha256_hex", &self.sha256_hex)
            .field("size_bytes", &self.bytes.len())
            .finish()
    }
}

/// Outbound media guard shared by every local-attachment delivery path.
///
/// The policy carries the authoritative workspace, home, and Hermes roots. The
/// secret scopes are re-applied to every scanned payload so a copied credential
/// cannot ride along inside an otherwise valid image or archive. Two scopes can
/// be held side by side so profile `.env` values and gateway platform
/// credentials are both enforced over the same bytes without copying either
/// store into a combined map.
#[derive(Debug, Clone)]
pub struct OutboundMediaGuard {
    policy: OutboundSafetyPolicy,
    secrets: Arc<SecretScope>,
    additional_secrets: Option<Arc<SecretScope>>,
    max_bytes: usize,
}

impl OutboundMediaGuard {
    /// Bundle a validated policy with the scopes it re-checks.
    ///
    /// `secrets` is required: there is no implicit empty production scope. A
    /// second, independent scope can be supplied for gateway credentials.
    #[must_use]
    pub fn new(
        policy: OutboundSafetyPolicy,
        secrets: Arc<SecretScope>,
        additional_secrets: Option<Arc<SecretScope>>,
    ) -> Self {
        Self {
            policy,
            secrets,
            additional_secrets,
            max_bytes: DEFAULT_OUTBOUND_MEDIA_MAX_BYTES,
        }
    }

    /// Replace the maximum accepted attachment size.
    #[must_use]
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Borrow the outbound path and content policy.
    pub fn policy(&self) -> &OutboundSafetyPolicy {
        &self.policy
    }

    /// Borrow the primary scoped secrets re-checked for every payload.
    pub fn secrets(&self) -> &SecretScope {
        self.secrets.as_ref()
    }

    /// Borrow the optional independent secret scope re-checked for every payload.
    pub fn additional_secrets(&self) -> Option<&SecretScope> {
        self.additional_secrets.as_deref()
    }

    /// Maximum accepted attachment size in bytes.
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Verify, classify, and prepare one local file on the calling thread.
    pub fn prepare_upload(&self, path: &Path) -> HermesResult<PreparedOutboundUpload> {
        prepare_telegram_outbound_upload_scoped(
            path,
            &self.policy,
            self.secrets.as_ref(),
            self.additional_secrets.as_deref(),
            self.max_bytes,
        )
    }

    /// Verify, classify, and prepare one local file on the blocking pool.
    ///
    /// The blocking permit is acquired before submission, moved into the
    /// closure, and held for the entire read/hash/scan operation. It is dropped
    /// as soon as the blocking closure returns, before any network upload is
    /// awaited by the caller.
    pub async fn prepare_upload_async(
        &self,
        path: PathBuf,
        permits: Arc<Semaphore>,
    ) -> HermesResult<PreparedOutboundUpload> {
        let permit = permits.acquire_owned().await.map_err(|_| {
            HermesError::Security("outbound media preparation permits are closed".to_owned())
        })?;
        let policy = self.policy.clone();
        let secrets = Arc::clone(&self.secrets);
        let additional_secrets = self.additional_secrets.clone();
        let max_bytes = self.max_bytes;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            prepare_telegram_outbound_upload_scoped(
                &path,
                &policy,
                secrets.as_ref(),
                additional_secrets.as_deref(),
                max_bytes,
            )
        })
        .await
        .map_err(|error| {
            HermesError::Security(format!("outbound media preparation task failed: {error}"))
        })?
    }
}

/// Build the outbound media guard for one authoritative file context.
///
/// The caller must supply the authoritative secret scope; there is no silent
/// empty-scope fallback in production. The workspace root is treated as an
/// operator home so credential directories such as `.ssh` cannot hide inside
/// it. Hermes roots include the workspace-local `.hermes` tree, the
/// authoritative profile home, its base root when nested under `profiles/`, and
/// every direct sibling profile. Discovery fails closed on any unreadable
/// entry, dangling `profiles` symlink, or more than
/// [`MAX_DISCOVERED_HERMES_PROFILES`] entries.
pub fn outbound_media_guard_for(
    workspace_root: &Path,
    hermes_home: Option<&HermesHome>,
    secrets: Arc<SecretScope>,
    additional_secrets: Option<Arc<SecretScope>>,
) -> HermesResult<OutboundMediaGuard> {
    let mut homes = vec![workspace_root.to_path_buf()];
    if let Some(home) = std::env::var_os("HOME").filter(|value| !value.is_empty()) {
        homes.push(PathBuf::from(home));
    }
    let mut hermes_roots = Vec::new();
    push_unique_root(&mut hermes_roots, workspace_root.join(".hermes"));
    if let Some(home) = hermes_home {
        push_unique_root(&mut hermes_roots, home.root().to_path_buf());
        if let Some(base) = parent_hermes_base_root(home.root()) {
            push_unique_root(&mut hermes_roots, base);
        }
    }
    let discovery_roots = hermes_roots.clone();
    for discovery_root in discovery_roots {
        for profile in discover_direct_profiles(&discovery_root)? {
            push_unique_root(&mut hermes_roots, profile);
        }
    }
    Ok(OutboundMediaGuard::new(
        OutboundSafetyPolicy::new(homes, hermes_roots),
        secrets,
        additional_secrets,
    ))
}

fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !roots.iter().any(|root| root == &candidate) {
        roots.push(candidate);
    }
}

/// Return the base Hermes home for a named profile root `<base>/profiles/<name>`.
fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
    let profiles_dir = path.parent()?;
    if profiles_dir.file_name() == Some(std::ffi::OsStr::new("profiles")) {
        profiles_dir.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Discover direct sibling profiles beneath one Hermes root, failing closed.
fn discover_direct_profiles(root: &Path) -> HermesResult<Vec<PathBuf>> {
    let profiles_dir = root.join("profiles");
    let entries = match std::fs::read_dir(&profiles_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            match std::fs::symlink_metadata(&profiles_dir) {
                Err(metadata_error) if metadata_error.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(Vec::new());
                }
                Ok(_) | Err(_) => {
                    return Err(HermesError::Security(
                        "sibling profile discovery could not be completed".to_owned(),
                    ));
                }
            }
        }
        Err(_) => {
            return Err(HermesError::Security(
                "sibling profile discovery could not be completed".to_owned(),
            ));
        }
    };
    let mut profiles = vec![profiles_dir];
    let mut count = 0_usize;
    for entry in entries {
        let entry = entry.map_err(|_| {
            HermesError::Security("sibling profile discovery could not be completed".to_owned())
        })?;
        count = count.saturating_add(1);
        if count > MAX_DISCOVERED_HERMES_PROFILES {
            return Err(HermesError::Security(
                "sibling profile discovery exceeded its entry budget".to_owned(),
            ));
        }
        profiles.push(entry.path());
    }
    Ok(profiles)
}

/// Verify, classify, and prepare one local file for a media upload.
///
/// The file is validated by [`OutboundUploadScanner`], so credential stores,
/// sensitive home directories, protected filenames, private-key material,
/// scoped secrets, and payloads above `max_bytes` are refused before any byte
/// is retained. A zero limit, an empty file, and a refused scan all fail
/// closed.
pub fn prepare_telegram_outbound_upload(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    prepare_telegram_outbound_upload_scoped(path, policy, secrets, None, max_bytes)
}

/// Verify, classify, and prepare one local file against two independent scopes.
fn prepare_telegram_outbound_upload_scoped(
    path: &Path,
    policy: &OutboundSafetyPolicy,
    secrets: &SecretScope,
    additional_secrets: Option<&SecretScope>,
    max_bytes: usize,
) -> HermesResult<PreparedOutboundUpload> {
    if max_bytes == 0 {
        return Err(HermesError::Validation(
            "outbound media size limit must be greater than zero".to_owned(),
        ));
    }
    let scanner = OutboundUploadScanner::with_max_bytes(policy, Some(secrets), max_bytes)?;
    let payload = scanner
        .scan_and_read_file(path)
        .map_err(upload_scan_error)?;
    if let Some(additional) = additional_secrets
        && let Err(rule) = scanner.scan_bytes_with_scope(&payload.bytes, Some(additional))
    {
        return Err(upload_scan_error(UploadScanOutcome::BlockedSecretContent {
            rule,
        }));
    }
    let (kind, mime_type) = classify_telegram_media_with_filename(
        &payload.bytes,
        path.file_name().and_then(std::ffi::OsStr::to_str),
    )?;
    let filename = sanitize_upload_filename(path.file_name().and_then(std::ffi::OsStr::to_str));
    Ok(PreparedOutboundUpload {
        canonical_path: payload.canonical_path,
        filename,
        kind,
        mime_type,
        sha256_hex: payload.sha256,
        bytes: payload.bytes,
    })
}

/// Convert a refused scan into a neutral, path-redacted error.
#[allow(clippy::needless_pass_by_value)]
fn upload_scan_error(outcome: UploadScanOutcome) -> HermesError {
    match outcome {
        UploadScanOutcome::BlockedPath(denial) => {
            HermesError::Security(format!("outbound media attachment refused: {denial}"))
        }
        UploadScanOutcome::BlockedSecretContent { .. } => HermesError::Security(
            "outbound media attachment contains credential-shaped content".to_owned(),
        ),
        UploadScanOutcome::FileTooLarge { max_bytes } => HermesError::Validation(format!(
            "outbound media attachment exceeds the {max_bytes}-byte limit"
        )),
        UploadScanOutcome::Clean { .. } => {
            HermesError::Security("outbound media attachment could not be verified".to_owned())
        }
    }
}

/// Classify verified bytes into a Telegram media kind and canonical MIME type.
///
/// Executable, script, active-markup, and event-handler payloads are refused
/// after an optional UTF-8 BOM and leading ASCII whitespace are stripped.
/// Unrecognized binary payloads fail closed instead of being uploaded as opaque
/// `application/octet-stream` documents. Only verified images, audio
/// containers, PDFs, ZIP archives, and safe plain UTF-8 text are accepted.
pub fn classify_telegram_media(bytes: &[u8]) -> HermesResult<(TelegramMediaKind, &'static str)> {
    classify_telegram_media_with_filename(bytes, None)
}

/// Classify verified bytes, applying active-content filename checks to text.
pub fn classify_telegram_media_with_filename(
    bytes: &[u8],
    file_name: Option<&str>,
) -> HermesResult<(TelegramMediaKind, &'static str)> {
    if bytes.is_empty() {
        return Err(HermesError::Validation(
            "outbound media attachment must not be empty".to_owned(),
        ));
    }

    let trimmed = trim_leading_bom_and_whitespace(bytes);
    if REJECTED_BINARY_PREFIXES
        .iter()
        .any(|prefix| bytes.starts_with(prefix))
    {
        return Err(HermesError::Security(
            "outbound media attachment looks like an executable".to_owned(),
        ));
    }
    if trimmed.starts_with(b"#!") {
        return Err(HermesError::Security(
            "outbound media attachment looks like a script".to_owned(),
        ));
    }
    if FORBIDDEN_MARKUP
        .iter()
        .any(|markup| contains_ascii_ignore_case(trimmed, markup))
        || contains_html_event_handler(trimmed)
    {
        return Err(HermesError::Security(
            "outbound media attachment contains active HTML, SVG, or XML content".to_owned(),
        ));
    }

    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok((TelegramMediaKind::Photo, "image/png"));
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok((TelegramMediaKind::Photo, "image/jpeg"));
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Ok((TelegramMediaKind::Photo, "image/gif"));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Ok((TelegramMediaKind::Photo, "image/webp"));
    }
    if bytes.starts_with(b"OggS") {
        return if is_opus_ogg(bytes) {
            Ok((TelegramMediaKind::Voice, "audio/ogg"))
        } else {
            Ok((TelegramMediaKind::Audio, "audio/ogg"))
        };
    }
    if bytes.starts_with(b"ID3") || is_mpeg_audio_frame(bytes) {
        return Ok((TelegramMediaKind::Audio, "audio/mpeg"));
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        return Ok((TelegramMediaKind::Audio, "audio/wav"));
    }
    if bytes.starts_with(b"fLaC") {
        return Ok((TelegramMediaKind::Audio, "audio/flac"));
    }
    if is_iso_audio_container(bytes) {
        return Ok((TelegramMediaKind::Audio, "audio/mp4"));
    }
    if bytes.starts_with(b"%PDF-") {
        return Ok((TelegramMediaKind::Document, "application/pdf"));
    }
    if bytes.starts_with(b"PK\x03\x04") {
        return Ok((TelegramMediaKind::Document, "application/zip"));
    }
    if !bytes.contains(&0)
        && std::str::from_utf8(bytes).is_ok()
        && !has_active_script_extension(file_name)
    {
        return Ok((TelegramMediaKind::Document, "text/plain"));
    }
    Err(HermesError::Security(
        "outbound media attachment does not match an allowed media format".to_owned(),
    ))
}

/// Strip one optional UTF-8 BOM and leading ASCII whitespace.
fn trim_leading_bom_and_whitespace(bytes: &[u8]) -> &[u8] {
    let bytes = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes);
    let mut start = 0_usize;
    while let Some(byte) = bytes.get(start) {
        if matches!(*byte, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C) {
            start = start.saturating_add(1);
        } else {
            break;
        }
    }
    &bytes[start..]
}

/// Whether any inline HTML event handler is followed by optional whitespace and `=`.
fn contains_html_event_handler(bytes: &[u8]) -> bool {
    for handler in HTML_EVENT_HANDLERS {
        if bytes.len() < handler.len() {
            continue;
        }
        for start in 0..=bytes.len().saturating_sub(handler.len()) {
            let Some(candidate) = bytes.get(start..start.saturating_add(handler.len())) else {
                continue;
            };
            if !candidate.eq_ignore_ascii_case(handler) {
                continue;
            }
            let mut cursor = start.saturating_add(handler.len());
            while bytes.get(cursor).is_some_and(u8::is_ascii_whitespace) {
                cursor = cursor.saturating_add(1);
            }
            if bytes.get(cursor) == Some(&b'=') {
                return true;
            }
        }
    }
    false
}

/// Whether a filename carries an active web or script extension.
fn has_active_script_extension(file_name: Option<&str>) -> bool {
    let Some(file_name) = file_name else {
        return false;
    };
    let trimmed = file_name.trim_end_matches(|ch: char| ch.is_ascii_whitespace() || ch == '.');
    let Some((_, extension)) = trimmed.rsplit_once('.') else {
        return false;
    };
    ACTIVE_SCRIPT_EXTENSIONS
        .iter()
        .any(|active| extension.eq_ignore_ascii_case(active))
}

/// Whether an Ogg stream's first BOS packet is an RFC 7845 `OpusHead`.
fn is_opus_ogg(bytes: &[u8]) -> bool {
    const OPUS_HEAD_MIN_BYTES: usize = 19;
    if bytes.len() < 27 {
        return false;
    }
    if &bytes[0..4] != b"OggS" || bytes[4] != 0 || (bytes[5] & 0x02) == 0 {
        return false;
    }
    if u32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]) != 0 {
        return false;
    }
    let page_segments = usize::from(bytes[26]);
    let payload_offset = 27_usize.saturating_add(page_segments);
    let Some(segment_table) = bytes.get(27..payload_offset) else {
        return false;
    };
    let mut packet_len = 0_usize;
    for lace in segment_table {
        packet_len = packet_len.saturating_add(usize::from(*lace));
        if *lace < 255 {
            break;
        }
    }
    if packet_len < OPUS_HEAD_MIN_BYTES {
        return false;
    }
    let Some(payload) = bytes.get(payload_offset..) else {
        return false;
    };
    payload.len() >= packet_len && payload.starts_with(b"OpusHead")
}

/// Whether `bytes` begins with a raw MPEG audio frame header.
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    bytes.len() >= 2
        && bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && (bytes[1] & 0x18) != 0x08
        && (bytes[1] & 0x06) != 0
}

/// Whether `bytes` is an ISO base media file carrying an M4A audio brand.
fn is_iso_audio_container(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let brand = &bytes[8..12];
    brand == b"M4A " || brand == b"M4B " || brand == b"M4P "
}

fn contains_ascii_ignore_case(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window.eq_ignore_ascii_case(needle))
}

/// Sanitize one attachment filename for a `Content-Disposition` header.
///
/// Quotes, backslashes, slashes, CR, LF, NUL, and every other control character
/// are removed. A blank or all-dot result falls back to
/// [`DEFAULT_UPLOAD_FILENAME`].
fn sanitize_upload_filename(raw: Option<&str>) -> String {
    let mut cleaned = String::new();
    let mut retained = 0_usize;
    for character in raw.unwrap_or_default().chars() {
        if character.is_control() || matches!(character, '"' | '\\' | '/' | '\0') {
            continue;
        }
        if retained >= MAX_UPLOAD_FILENAME_CHARS {
            break;
        }
        cleaned.push(character);
        retained = retained.saturating_add(1);
    }
    let trimmed = cleaned.trim_matches(['.', ' ']);
    if trimmed.is_empty() {
        DEFAULT_UPLOAD_FILENAME.to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// One text field in a multipart form body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartField {
    name: String,
    value: String,
}

impl MultipartField {
    /// Build one `form-data` text field.
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            value: value.into(),
        }
    }

    /// Return the sanitized field name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Return the field value.
    pub fn value(&self) -> &str {
        &self.value
    }
}

/// Encoded `multipart/form-data` request body and its `Content-Type`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultipartBody {
    /// Complete `Content-Type` header value including the boundary.
    pub content_type: String,
    /// Fully framed request body bytes.
    pub body: Vec<u8>,
}

/// Encode one multipart body with an injected, deterministic boundary.
///
/// The boundary is validated against RFC 2046 `bchars` before use, every field
/// name must be a non-empty token, every field value is refused when it carries
/// CR, LF, or NUL, and the attachment payload is refused when it already
/// contains the boundary so a caller cannot smuggle extra parts.
pub fn encode_telegram_multipart_with_boundary(
    fields: &[MultipartField],
    file_field: &str,
    upload: &PreparedOutboundUpload,
    boundary: &str,
) -> HermesResult<MultipartBody> {
    validate_boundary(boundary)?;
    validate_token(file_field, "multipart file field")?;
    if contains_bytes(&upload.bytes, boundary.as_bytes()) {
        return Err(HermesError::Validation(
            "multipart boundary collides with the attachment payload".to_owned(),
        ));
    }
    let mut body = Vec::new();
    for field in fields {
        validate_token(field.name(), "multipart field name")?;
        if field
            .value()
            .bytes()
            .any(|byte| matches!(byte, b'\r' | b'\n' | 0))
        {
            return Err(HermesError::Validation(
                "multipart field values must not contain CR, LF, or NUL".to_owned(),
            ));
        }
        body.extend_from_slice(b"--");
        body.extend_from_slice(boundary.as_bytes());
        body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        body.extend_from_slice(field.name().as_bytes());
        body.extend_from_slice(b"\"\r\n\r\n");
        body.extend_from_slice(field.value().as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(b"--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
    body.extend_from_slice(file_field.as_bytes());
    body.extend_from_slice(b"\"; filename=\"");
    body.extend_from_slice(upload.filename.as_bytes());
    body.extend_from_slice(b"\"\r\nContent-Type: ");
    body.extend_from_slice(upload.mime_type.as_bytes());
    body.extend_from_slice(b"\r\n\r\n");
    body.extend_from_slice(&upload.bytes);
    body.extend_from_slice(b"\r\n--");
    body.extend_from_slice(boundary.as_bytes());
    body.extend_from_slice(b"--\r\n");
    Ok(MultipartBody {
        content_type: format!("multipart/form-data; boundary={boundary}"),
        body,
    })
}

/// Encode one multipart body with a fresh CSPRNG boundary.
///
/// The boundary is a UUID v4 carrying 122 bits of randomness; a candidate is
/// regenerated whenever it appears inside the attachment payload.
pub fn encode_telegram_multipart(
    fields: &[MultipartField],
    file_field: &str,
    upload: &PreparedOutboundUpload,
) -> HermesResult<MultipartBody> {
    for _attempt in 0..MAX_BOUNDARY_ATTEMPTS {
        let boundary = format!("{BOUNDARY_PREFIX}{}", Uuid::new_v4().simple());
        if contains_bytes(&upload.bytes, boundary.as_bytes()) {
            continue;
        }
        return encode_telegram_multipart_with_boundary(fields, file_field, upload, &boundary);
    }
    Err(HermesError::Protocol(
        "unable to derive a collision-free multipart boundary".to_owned(),
    ))
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Validate one multipart boundary against the RFC 2046 `bcharsnospace` subset.
fn validate_boundary(boundary: &str) -> HermesResult<()> {
    let valid = !boundary.is_empty()
        && boundary.len() <= MAX_BOUNDARY_CHARS
        && !boundary.ends_with(' ')
        && boundary.bytes().all(|byte| {
            byte.is_ascii_alphanumeric()
                || matches!(
                    byte,
                    b'\''
                        | b'('
                        | b')'
                        | b'+'
                        | b'_'
                        | b','
                        | b'-'
                        | b'.'
                        | b'/'
                        | b':'
                        | b'='
                        | b'?'
                        | b' '
                )
        });
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(
            "multipart boundary contains unsupported characters".to_owned(),
        ))
    }
}

/// Validate one multipart token such as a field name.
fn validate_token(token: &str, label: &str) -> HermesResult<()> {
    let valid = !token.is_empty()
        && token.len() <= 64
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'));
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "{label} must be a non-empty ASCII token"
        )))
    }
}

/// Truncate one Telegram caption to the Bot API limit on a char boundary.
pub fn truncate_telegram_caption(text: &str) -> String {
    const CAPTION_MAX_CHARS: usize = 1_024;
    let mut end = text.len();
    let mut seen = 0_usize;
    for (index, _character) in text.char_indices() {
        if seen == CAPTION_MAX_CHARS {
            end = index;
            break;
        }
        seen = seen.saturating_add(1);
    }
    text.get(..end).unwrap_or_default().to_owned()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::PathBuf;
    use std::time::Duration;

    use tempfile::{TempDir, tempdir};

    use super::*;

    fn png_bytes() -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        bytes.extend_from_slice(b"synthetic-image-body");
        bytes
    }

    fn ogg_page(sequence: u32, header_type: u8, packet: &[u8]) -> Vec<u8> {
        assert!(packet.len() <= 255);
        let mut page = Vec::with_capacity(28 + packet.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(header_type);
        page.extend_from_slice(&[0_u8; 8]);
        page.extend_from_slice(&1_u32.to_le_bytes());
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0_u8; 4]);
        page.push(1);
        page.push(u8::try_from(packet.len()).unwrap());
        page.extend_from_slice(packet);
        page
    }

    fn opus_head_packet() -> Vec<u8> {
        let mut packet = b"OpusHead".to_vec();
        packet.extend_from_slice(&[1, 1, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 0]);
        packet
    }

    fn opus_ogg() -> Vec<u8> {
        ogg_page(0, 0x02, &opus_head_packet())
    }

    fn vorbis_ogg_with_opus_comment() -> Vec<u8> {
        let mut identification = vec![0x01];
        identification.extend_from_slice(b"vorbis");
        identification.resize(30, 0);
        let mut stream = ogg_page(0, 0x02, &identification);
        stream.extend_from_slice(&ogg_page(1, 0, b"OpusHead"));
        stream
    }

    fn fixture() -> (TempDir, OutboundSafetyPolicy, SecretScope, PathBuf) {
        let directory = tempdir().unwrap();
        let base = directory.path();
        let workspace = base.join("workspace");
        let home = base.join("home");
        let active = base.join("profiles/active");
        for path in [&workspace, &home, &active] {
            std::fs::create_dir_all(path).unwrap();
        }
        let policy = OutboundSafetyPolicy::new([home], [active]);
        let secrets = SecretScope::in_memory();
        (directory, policy, secrets, workspace)
    }

    #[test]
    fn classify_detects_each_media_kind() {
        assert_eq!(
            classify_telegram_media(&png_bytes()).unwrap(),
            (TelegramMediaKind::Photo, "image/png")
        );
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(b"synthetic");
        assert_eq!(
            classify_telegram_media(&gif).unwrap(),
            (TelegramMediaKind::Photo, "image/gif")
        );
        let opus = opus_ogg();
        assert_eq!(
            classify_telegram_media(&opus).unwrap(),
            (TelegramMediaKind::Voice, "audio/ogg")
        );
        let vorbis = ogg_page(0, 0x02, b"\x01vorbis synthetic");
        assert_eq!(
            classify_telegram_media(&vorbis).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(&vorbis_ogg_with_opus_comment()).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(b"%PDF-1.7 synthetic").unwrap(),
            (TelegramMediaKind::Document, "application/pdf")
        );
        assert_eq!(
            classify_telegram_media(b"synthetic plain text").unwrap(),
            (TelegramMediaKind::Document, "text/plain")
        );
    }

    #[test]
    fn classify_refuses_executables_and_markup() {
        assert!(classify_telegram_media(b"\x7FELF\x02\x01\x01").is_err());
        assert!(classify_telegram_media(b"MZ\x90\x00stub").is_err());
        assert!(classify_telegram_media(b"#!/bin/sh\nrm -rf /\n").is_err());
        assert!(classify_telegram_media(b"<html><body>evil</body></html>").is_err());
        assert!(classify_telegram_media(b"<svg></svg>").is_err());
        assert!(classify_telegram_media(b"<?xml version=\"1.0\"?>").is_err());
        assert!(classify_telegram_media(b"\xEF\xBB\xBF \t\r\n#!/bin/sh\necho active\n").is_err());
        assert!(classify_telegram_media(b"<!DOCTYPE html><img src=x onerror=alert(1)>").is_err());
        assert!(classify_telegram_media(b"plain text <object data=x>").is_err());
        assert!(classify_telegram_media(b"click <a onclick = \"x()\">here</a>").is_err());
        assert!(classify_telegram_media(b"fetch(\"JAVASCRIPT:alert(1)\")").is_err());
        assert!(classify_telegram_media(b"data:text/html,<h1>x</h1>").is_err());
        let mut polyglot = png_bytes();
        polyglot.extend_from_slice(b"<script>alert(1)</script>");
        assert!(classify_telegram_media(&polyglot).is_err());

        assert!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.html"))
                .is_err()
        );
        assert!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.SVG"))
                .is_err()
        );
        assert_eq!(
            classify_telegram_media_with_filename(b"synthetic plain text", Some("report.txt"))
                .unwrap(),
            (TelegramMediaKind::Document, "text/plain")
        );
    }

    #[test]
    fn classify_fails_closed_for_unrecognized_binary_formats() {
        assert!(classify_telegram_media(b"\x00\x01\x02\x03").is_err());
        assert!(classify_telegram_media(b"\xDE\xAD\xBE\xEF\x00").is_err());
        assert!(classify_telegram_media(&[0x1F, 0x8B, 0x08, 0x00]).is_err());
    }

    #[test]
    fn ogg_voice_requires_the_opus_identification_packet() {
        assert_eq!(
            classify_telegram_media(&opus_ogg()).unwrap(),
            (TelegramMediaKind::Voice, "audio/ogg")
        );
        assert_eq!(
            classify_telegram_media(&vorbis_ogg_with_opus_comment()).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut truncated = opus_ogg();
        truncated.truncate(30);
        assert_eq!(
            classify_telegram_media(&truncated).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut wrong_sequence = opus_ogg();
        wrong_sequence[18] = 1;
        assert_eq!(
            classify_telegram_media(&wrong_sequence).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
        let mut no_bos = opus_ogg();
        no_bos[5] = 0;
        assert_eq!(
            classify_telegram_media(&no_bos).unwrap(),
            (TelegramMediaKind::Audio, "audio/ogg")
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn prepare_upload_async_offloads_and_respects_permits() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        let mut bytes = png_bytes();
        bytes.resize(4 * 1024 * 1024, b'x');
        std::fs::write(&path, bytes).unwrap();
        let guard = OutboundMediaGuard::new(policy, Arc::new(secrets), None);
        let permits = Arc::new(Semaphore::new(1));

        let held = Arc::clone(&permits).acquire_owned().await.unwrap();
        let mut preparation =
            Box::pin(guard.prepare_upload_async(path.clone(), Arc::clone(&permits)));
        assert!(
            tokio::time::timeout(Duration::from_millis(25), &mut preparation)
                .await
                .is_err(),
            "preparation ignored the exhausted permit"
        );
        drop(held);

        let mut heartbeat = 0_usize;
        let mut completed = false;
        tokio::select! {
            biased;
            result = &mut preparation => {
                result.unwrap();
                completed = true;
            }
            () = async {
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                    heartbeat = heartbeat.saturating_add(1);
                }
            } => {}
        }
        assert!(
            heartbeat > 0,
            "blocking preparation did not yield to the async runtime"
        );
        if !completed {
            preparation.await.unwrap();
        }
    }

    #[test]
    fn sanitize_strips_header_injection_and_falls_back() {
        assert_eq!(
            sanitize_upload_filename(Some("ev\"il\r\nX: y.png")),
            "evilX: y.png"
        );
        assert_eq!(
            sanitize_upload_filename(Some("../")),
            DEFAULT_UPLOAD_FILENAME
        );
        assert_eq!(sanitize_upload_filename(None), DEFAULT_UPLOAD_FILENAME);
        assert_eq!(sanitize_upload_filename(Some(".env")), "env");
    }

    #[test]
    fn multipart_framing_is_deterministic() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [
            MultipartField::new("chat_id", "42"),
            MultipartField::new("caption", "synthetic"),
        ];
        let first = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "synthetic-boundary",
        )
        .unwrap();
        let second = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "synthetic-boundary",
        )
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first.content_type,
            "multipart/form-data; boundary=synthetic-boundary"
        );
        let framer: &[u8] = &first.body;
        let text = String::from_utf8_lossy(framer);
        assert!(text.starts_with("--synthetic-boundary\r\n"));
        assert!(text.contains("name=\"chat_id\"\r\n\r\n42\r\n"));
        assert!(text.contains("name=\"photo\"; filename=\"pixel.png\""));
        assert!(text.contains("Content-Type: image/png"));
        assert!(text.ends_with("--synthetic-boundary--\r\n"));
    }

    #[test]
    fn multipart_boundary_rejects_collisions_and_bad_chars() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [MultipartField::new("chat_id", "42")];

        let bad = encode_telegram_multipart_with_boundary(
            &fields,
            "photo",
            &upload,
            "boundary with \"quote\"",
        );
        assert!(bad.is_err());

        let newline = encode_telegram_multipart_with_boundary(&fields, "photo", &upload, "a\r\nb");
        assert!(newline.is_err());

        let mut collision = png_bytes();
        collision.extend_from_slice(b"synthetic-boundary");
        let collision_path = workspace.join("collision.png");
        std::fs::write(&collision_path, collision).unwrap();
        let collision_upload =
            prepare_telegram_outbound_upload(&collision_path, &policy, &secrets, 4096).unwrap();
        assert!(
            encode_telegram_multipart_with_boundary(
                &fields,
                "photo",
                &collision_upload,
                "synthetic-boundary"
            )
            .is_err()
        );
    }

    #[test]
    fn generated_boundaries_are_unique_and_never_in_payload() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        let upload = prepare_telegram_outbound_upload(&path, &policy, &secrets, 4096).unwrap();
        let fields = [MultipartField::new("chat_id", "42")];
        let first = encode_telegram_multipart(&fields, "photo", &upload).unwrap();
        let second = encode_telegram_multipart(&fields, "photo", &upload).unwrap();
        assert_ne!(first.content_type, second.content_type);
        assert!(
            first
                .content_type
                .starts_with("multipart/form-data; boundary=----")
        );
    }

    #[test]
    fn guard_checks_the_additional_secret_scope() {
        let (_directory, policy, secrets, workspace) = fixture();
        let mut carrier = png_bytes();
        carrier.extend_from_slice(b"gateway-scope-value-4c2a1b");
        let path = workspace.join("carrier.png");
        std::fs::write(&path, carrier).unwrap();
        let mut gateway_scope = SecretScope::in_memory();
        gateway_scope
            .set("GATEWAY_SCOPE_VALUE", "gateway-scope-value-4c2a1b")
            .unwrap();
        let guard =
            OutboundMediaGuard::new(policy, Arc::new(secrets), Some(Arc::new(gateway_scope)));
        assert!(guard.prepare_upload(&path).is_err());
    }

    #[test]
    fn prepare_refuses_secrets_oversized_and_missing_files() {
        let (_directory, policy, secrets, workspace) = fixture();
        let path = workspace.join("pixel.png");
        std::fs::write(&path, png_bytes()).unwrap();
        assert!(prepare_telegram_outbound_upload(&path, &policy, &secrets, 0).is_err());
        assert!(prepare_telegram_outbound_upload(&path, &policy, &secrets, 4).is_err());
        assert!(
            prepare_telegram_outbound_upload(
                &workspace.join("missing.png"),
                &policy,
                &secrets,
                4096
            )
            .is_err()
        );

        let mut secret_scope = SecretScope::in_memory();
        secret_scope
            .set("SYNTHETIC_PNG_SECRET", "synp-secret-42")
            .unwrap();
        let mut carrier = png_bytes();
        carrier.extend_from_slice(b"synp-secret-42");
        let carrier_path = workspace.join("carrier.png");
        std::fs::write(&carrier_path, carrier).unwrap();
        assert!(
            prepare_telegram_outbound_upload(&carrier_path, &policy, &secret_scope, 4096).is_err()
        );
    }

    #[test]
    fn caption_truncates_on_char_boundary() {
        let caption = "a".repeat(2_000);
        assert_eq!(truncate_telegram_caption(&caption).chars().count(), 1_024);
        assert_eq!(truncate_telegram_caption("short"), "short");
    }
}
