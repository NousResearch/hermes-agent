#![forbid(unsafe_code)]

//! Validation, extraction, and on-disk caching of inbound Telegram media.
//!
//! The helpers in this module operate on untrusted Telegram API update payloads.
//! They retain only bounded, printable identifiers and sanitized metadata, and
//! they reject paths that could escape a caller-controlled download directory.
//! [`TelegramMediaCache`] persists downloaded payloads under content-addressed
//! SHA-256 keys inside a quota-bounded cache root, pins the root's Unix
//! identity and fails closed whenever that root is swapped or replaced, and
//! [`TelegramFileDownloadUrl`] carries a credential-bearing download URL
//! without ever exposing the credential through `Display` or `Debug`.

use std::fmt;
use std::fs::File;
#[cfg(not(unix))]
use std::fs::OpenOptions;
use std::io::{ErrorKind, Read};
#[cfg(unix)]
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
#[cfg(not(unix))]
use std::time::UNIX_EPOCH;

#[cfg(feature = "media-stt")]
use crate::telegram_poller::TelegramVoiceTranscriber;
use hermes_core::HermesError;
#[cfg(feature = "media-stt")]
use hermes_core::HermesResult;
#[cfg(feature = "media-stt")]
use hermes_media::{AudioFormat, MAX_TRANSCRIPT_BYTES, SttProvider, SttRequest, ensure_audio_size};
use hermes_security::PathPolicy;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zeroize::Zeroizing;

use TelegramInboundMediaKind::{Animation, Audio, Document, Photo, Sticker, Video, Voice};

/// Maximum accepted size, in bytes, for one inbound Telegram media object.
pub const MAX_TELEGRAM_MEDIA_BYTES: u64 = 20 * 1024 * 1024;

/// Maximum accepted byte length of a Telegram media identifier.
pub const MAX_TELEGRAM_MEDIA_ID_LEN: usize = 256;

/// Maximum accepted byte length of a Telegram API `getFile` path.
pub const MAX_TELEGRAM_FILE_PATH_LEN: usize = 512;

/// Maximum accepted byte length of a sanitized Telegram media file name.
pub const MAX_TELEGRAM_FILE_NAME_LEN: usize = 128;

const MAX_TELEGRAM_MIME_TYPE_LEN: usize = 128;

/// Telegram message fields that can carry one inbound media reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TelegramInboundMediaKind {
    /// A voice note.
    Voice,
    /// An audio track.
    Audio,
    /// A photo size variant.
    Photo,
    /// A generic document.
    Document,
    /// A video.
    Video,
    /// An animated GIF or video.
    Animation,
    /// A sticker.
    Sticker,
}

/// A validated reference to media attached to an inbound Telegram message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelegramInboundMediaRef {
    /// The media kind that produced this reference.
    pub kind: TelegramInboundMediaKind,
    /// The opaque Telegram API identifier used to download the media.
    pub file_id: String,
    /// The stable, cross-client media identifier when Telegram supplied a valid one.
    pub file_unique_id: Option<String>,
    /// A sanitized base name for the media, without path components.
    pub file_name: Option<String>,
    /// A normalized printable MIME type.
    pub mime_type: Option<String>,
    /// The declared media size in bytes, when present and within the limit.
    pub file_size: Option<u64>,
    /// The media duration in whole seconds, when supplied by Telegram.
    pub duration_secs: Option<u64>,
}

/// Extract validated inbound media references from a Telegram message object.
///
/// References are emitted in this order: voice, audio, the largest valid photo,
/// document, video, animation, and sticker. Photo entries are compared by
/// `(file_size.unwrap_or(0), width.saturating_mul(height))`. Entries with an
/// invalid identifier, an oversized declared file size, or the wrong JSON shape
/// are skipped fail-closed.
#[must_use]
pub fn extract_telegram_media_refs(message: &Value) -> Vec<TelegramInboundMediaRef> {
    let Some(message) = message.as_object() else {
        return Vec::new();
    };

    let mut media_refs = Vec::with_capacity(7);
    for (field, kind) in [("voice", Voice), ("audio", Audio)] {
        append_single_media(&mut media_refs, message, field, kind);
    }

    if let Some(photo) = extract_largest_telegram_photo(message) {
        media_refs.push(photo);
    }

    for (field, kind) in [
        ("document", Document),
        ("video", Video),
        ("animation", Animation),
        ("sticker", Sticker),
    ] {
        append_single_media(&mut media_refs, message, field, kind);
    }

    media_refs
}

/// Validate a Telegram API `getFile` response path.
///
/// The path must be relative, use `/` separators, contain no empty, `.` or `..`
/// component, no drive-prefixed first component, and no whitespace, control
/// character, NUL, backslash, percent encoding, query, fragment, or URL scheme.
/// At most [`MAX_TELEGRAM_FILE_PATH_LEN`] bytes are accepted.
///
/// # Errors
///
/// Returns a static description when the path violates any validation rule.
pub fn validate_telegram_file_path(file_path: &str) -> Result<&str, &'static str> {
    if file_path.is_empty() {
        return Err("Telegram file path must not be empty");
    }
    if file_path.len() > MAX_TELEGRAM_FILE_PATH_LEN {
        return Err("Telegram file path exceeds the byte limit");
    }
    if file_path.contains('%') {
        return Err("Telegram file path must not contain percent encoding");
    }
    if file_path.starts_with('/') {
        return Err("Telegram file path must be relative");
    }
    if file_path
        .split('/')
        .next()
        .is_some_and(|segment| segment.contains(':'))
    {
        return Err("Telegram file path must not contain a drive prefix");
    }
    if file_path.contains('\\') {
        return Err("Telegram file path must not contain backslashes");
    }
    if file_path.contains("://") {
        return Err("Telegram file path must not contain a URL scheme");
    }
    if file_path.contains('?') || file_path.contains('#') {
        return Err("Telegram file path must not contain a query or fragment");
    }
    if file_path
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err("Telegram file path must not contain control characters or whitespace");
    }
    if file_path
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err("Telegram file path contains an unsafe component");
    }

    Ok(file_path)
}

fn append_single_media(
    media_refs: &mut Vec<TelegramInboundMediaRef>,
    message: &Map<String, Value>,
    field: &str,
    kind: TelegramInboundMediaKind,
) {
    if let Some(media_ref) = message
        .get(field)
        .and_then(Value::as_object)
        .and_then(|media| media_ref_from_object(kind, media))
    {
        media_refs.push(media_ref);
    }
}

fn extract_largest_telegram_photo(message: &Map<String, Value>) -> Option<TelegramInboundMediaRef> {
    message
        .get("photo")?
        .as_array()?
        .iter()
        .filter_map(Value::as_object)
        .filter_map(|photo| {
            let media_ref = media_ref_from_object(Photo, photo)?;
            let file_size = media_ref.file_size.unwrap_or_default();
            let width = photo
                .get("width")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            let height = photo
                .get("height")
                .and_then(Value::as_u64)
                .unwrap_or_default();
            Some((file_size, width.saturating_mul(height), media_ref))
        })
        .max_by_key(|(file_size, dimensions, _)| (*file_size, *dimensions))
        .map(|(_, _, media_ref)| media_ref)
}

fn media_ref_from_object(
    kind: TelegramInboundMediaKind,
    object: &Map<String, Value>,
) -> Option<TelegramInboundMediaRef> {
    let file_id = object.get("file_id").and_then(Value::as_str)?;
    if !is_valid_telegram_media_id(file_id) {
        return None;
    }

    let file_size = match object.get("file_size") {
        None => None,
        Some(value) => {
            let bytes = value.as_u64()?;
            if bytes > MAX_TELEGRAM_MEDIA_BYTES {
                return None;
            }
            Some(bytes)
        }
    };

    let file_unique_id = object
        .get("file_unique_id")
        .and_then(Value::as_str)
        .filter(|value| is_valid_telegram_media_id(value))
        .map(str::to_owned);
    let file_name = object
        .get("file_name")
        .and_then(Value::as_str)
        .and_then(sanitize_telegram_file_name);
    let mime_type = object
        .get("mime_type")
        .and_then(Value::as_str)
        .and_then(sanitize_telegram_mime_type);

    Some(TelegramInboundMediaRef {
        kind,
        file_id: file_id.to_owned(),
        file_unique_id,
        file_name,
        mime_type,
        file_size,
        duration_secs: object.get("duration").and_then(Value::as_u64),
    })
}

pub(crate) fn is_valid_telegram_media_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_TELEGRAM_MEDIA_ID_LEN
        && value.bytes().all(|byte| byte.is_ascii_graphic())
}

pub(crate) fn sanitize_telegram_inline_text(text: &str, max_bytes: usize) -> String {
    let mut out = String::with_capacity(text.len().min(max_bytes));
    for character in text.chars() {
        let mapped = match character {
            '\r' | '\n' | '\t' | '\u{0085}' | '\u{2028}' | '\u{2029}' => ' ',
            '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200B}'..='\u{200D}'
            | '\u{2060}'..='\u{2064}'
            | '\u{FEFF}'
            | '\u{E0000}'..='\u{E007F}' => continue,
            character if character.is_control() => continue,
            character => character,
        };
        if out.len().saturating_add(mapped.len_utf8()) > max_bytes {
            break;
        }
        out.push(mapped);
    }
    out
}

fn sanitize_telegram_file_name(raw: &str) -> Option<String> {
    let final_segment = raw
        .split(['/', '\\'])
        .rfind(|segment| !segment.is_empty())?;
    if final_segment == "." || final_segment == ".." {
        return None;
    }

    let sanitized = sanitize_telegram_inline_text(final_segment, MAX_TELEGRAM_FILE_NAME_LEN);
    (!sanitized.is_empty()).then_some(sanitized)
}

fn sanitize_telegram_mime_type(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.len() > MAX_TELEGRAM_MIME_TYPE_LEN
        || !trimmed.bytes().all(|byte| byte.is_ascii_graphic())
    {
        return None;
    }

    Some(trimmed.to_owned())
}

/// Default total byte quota for a [`TelegramMediaCache`] (256 MiB).
pub const DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES: u64 = 256 * 1024 * 1024;

/// Name of the advisory lock file serializing cache mutations.
const CACHE_LOCK_FILE_NAME: &str = ".cache.lock";

/// Prefix of historical unpublished temporary files inside the cache root;
/// such entries are never counted toward the quota and never evicted.
const CACHE_TEMP_FILE_PREFIX: &str = ".tmp-";

/// Placeholder substituted for the credential in every formatted output.
const REDACTED_PLACEHOLDER: &str = "<redacted>";

/// Errors raised while opening, populating, or reading a Telegram media cache.
#[derive(Debug, Error)]
pub enum TelegramMediaCacheError {
    /// The payload, or a cached entry, exceeds the per-object media byte limit.
    #[error(
        "Telegram media of {actual_bytes} bytes exceeds the per-object byte limit of {limit_bytes} bytes"
    )]
    MediaTooLarge {
        /// The offending payload or entry size in bytes.
        actual_bytes: u64,
        /// The enforced per-object limit in bytes.
        limit_bytes: u64,
    },

    /// The payload exceeds the total cache quota before any eviction could help.
    #[error(
        "Telegram media of {actual_bytes} bytes exceeds the cache quota of {quota_bytes} bytes"
    )]
    ExceedsQuota {
        /// The rejected payload size in bytes.
        actual_bytes: u64,
        /// The configured cache quota in bytes.
        quota_bytes: u64,
    },

    /// Eviction could not free enough existing entries for the payload.
    #[error(
        "Telegram media cache could not free enough space for {needed_bytes} bytes within the {quota_bytes}-byte quota"
    )]
    QuotaUnsatisfiable {
        /// The payload size that could not be fit, in bytes.
        needed_bytes: u64,
        /// The configured cache quota in bytes.
        quota_bytes: u64,
    },

    /// Summing cache entry sizes overflowed 64-bit arithmetic.
    #[error("Telegram media cache byte accounting overflowed")]
    AccountingOverflow,

    /// A cache key was not exactly 64 lowercase ASCII hex digits.
    #[error("Telegram media cache key must be 64 lowercase ASCII hex digits")]
    InvalidCacheKey,

    /// A cached entry failed its content integrity check.
    #[error("cached Telegram media failed its SHA-256 integrity check")]
    ChecksumMismatch,

    /// The configured cache quota must be a positive number of bytes.
    #[error("Telegram media cache quota must be greater than zero")]
    ZeroQuota,

    /// The cache root exists but is not a usable directory.
    #[error("Telegram media cache root is not a usable directory: {0}")]
    InvalidRoot(String),

    /// The cache root path was replaced by a symlink after the cache was opened.
    #[error("Telegram media cache root path was replaced by a symlink")]
    Symlink,

    /// The cache root path no longer names the pinned cache root directory.
    #[error("Telegram media cache root path no longer names the pinned root")]
    RootReplaced,

    /// A path or entry violated a cache security boundary.
    #[error("Telegram media cache security refusal: {0}")]
    Security(String),

    /// Filesystem or operating system I/O failure.
    #[error("Telegram media cache I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<HermesError> for TelegramMediaCacheError {
    fn from(error: HermesError) -> Self {
        match error {
            HermesError::Io(io_error) => Self::Io(io_error),
            HermesError::Security(message) => Self::Security(message),
            other => Self::Io(std::io::Error::other(other.to_string())),
        }
    }
}

/// A media payload published into a [`TelegramMediaCache`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedTelegramMedia {
    /// Lowercase SHA-256 hex digest of the cached bytes; also the cache key.
    pub sha256_hex: String,
    /// Size of the cached payload in bytes.
    pub byte_len: u64,
    /// Resolved path of the cached file inside the cache root.
    pub path: PathBuf,
}

/// One scanned cache entry tracked for quota accounting and eviction.
struct CacheEntry {
    name: String,
    #[cfg(not(unix))]
    path: PathBuf,
    byte_len: u64,
    modified: SystemTime,
}

/// Unix identity of the pinned cache root directory.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PinnedRootIdentity {
    /// Device id holding the pinned cache root directory.
    dev: u64,
    /// Inode number of the pinned cache root directory.
    ino: u64,
}

#[cfg(unix)]
impl PinnedRootIdentity {
    /// Capture the identity carried by `metadata`.
    fn of(metadata: &std::fs::Metadata) -> Self {
        use std::os::unix::fs::MetadataExt;

        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        }
    }
}

/// A content-addressed, quota-bounded on-disk cache for Telegram media.
///
/// Entries live directly inside a canonical, non-symlink cache root as
/// `<sha256>.bin` files: remote-supplied file names are never used on disk. On
/// Unix, an open root descriptor is pinned at construction and every lock,
/// scan, eviction, read, permission change, and publish is descriptor-relative.
/// Pathname identity checks fail closed when the external root is replaced.
/// Mutations hold an advisory exclusive lock on `.cache.lock` inside the root
/// so the quota scan, oldest-modified eviction, and atomic publish serialize
/// across processes. [`DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES`] is the intended
/// default quota.
#[derive(Debug)]
pub struct TelegramMediaCache {
    policy: PathPolicy,
    max_total_bytes: u64,
    #[cfg(unix)]
    root_fd: OwnedFd,
    #[cfg(unix)]
    pinned_root: PinnedRootIdentity,
}

impl TelegramMediaCache {
    /// Open (or create) a media cache rooted at `root` with a total byte quota.
    ///
    /// A missing root is created with mode `0o700` on Unix; an existing root
    /// must be a real directory, never a symlink, and is tightened to `0o700`
    /// through its pinned descriptor. The root is canonicalized and pinned
    /// through [`PathPolicy`], and its Unix `(dev, ino)` identity is captured
    /// so every later operation can fail closed if the root path is replaced.
    ///
    /// # Errors
    ///
    /// Returns [`TelegramMediaCacheError::ZeroQuota`] when `max_total_bytes`
    /// is zero, [`TelegramMediaCacheError::Security`] for a symlinked root,
    /// [`TelegramMediaCacheError::InvalidRoot`] when the root is not a
    /// directory, or an I/O error when opening or tightening the root fails.
    pub fn new(
        root: impl AsRef<Path>,
        max_total_bytes: u64,
    ) -> Result<Self, TelegramMediaCacheError> {
        if max_total_bytes == 0 {
            return Err(TelegramMediaCacheError::ZeroQuota);
        }
        let root = root.as_ref();
        #[cfg(unix)]
        let (root_fd, pinned_root) = {
            let root_fd = PathPolicy::open_or_create_private_dir(root).map_err(|error| {
                match error.kind() {
                    ErrorKind::InvalidData => TelegramMediaCacheError::Security(format!(
                        "Telegram media cache root '{}' failed its descriptor safety check: {error}",
                        root.display()
                    )),
                    ErrorKind::InvalidInput | ErrorKind::NotADirectory => {
                        TelegramMediaCacheError::InvalidRoot(format!(
                            "Telegram media cache root '{}' must be a directory: {error}",
                            root.display()
                        ))
                    }
                    _ => TelegramMediaCacheError::Io(error),
                }
            })?;
            let root_file = File::from(root_fd);
            let pinned_root = PinnedRootIdentity::of(&root_file.metadata()?);
            (OwnedFd::from(root_file), pinned_root)
        };
        #[cfg(not(unix))]
        ensure_cache_root(root)?;
        #[cfg(unix)]
        let policy = PathPolicy::new(root).map_err(|_| TelegramMediaCacheError::RootReplaced)?;
        #[cfg(not(unix))]
        let policy = PathPolicy::new(root).map_err(TelegramMediaCacheError::from)?;
        #[cfg(unix)]
        {
            let (opened_root_fd, _) = policy
                .open_dir(policy.root())
                .map_err(|_| TelegramMediaCacheError::RootReplaced)?;
            let opened_root = PinnedRootIdentity::of(&File::from(opened_root_fd).metadata()?);
            if opened_root != pinned_root {
                return Err(TelegramMediaCacheError::RootReplaced);
            }
            Ok(Self {
                policy,
                max_total_bytes,
                root_fd,
                pinned_root,
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                policy,
                max_total_bytes,
            })
        }
    }

    /// Store `bytes` in the cache under their SHA-256 content key.
    ///
    /// Payloads above [`MAX_TELEGRAM_MEDIA_BYTES`] or above the configured
    /// quota are rejected before any existing entry is read, touched, or
    /// evicted. The pinned root is re-verified before and after the advisory
    /// lock is acquired. On Unix, the lock, scan, eviction, temporary file,
    /// mode change, atomic rename, and directory sync all use the pinned root
    /// descriptor. Re-storing already-cached content charges only the net size
    /// delta and excludes the replaced key from eviction candidates; otherwise
    /// the oldest-modified entries are evicted when the quota would be exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`TelegramMediaCacheError`] when the payload is rejected, the
    /// cache cannot free enough space, the pinned root was swapped, or any
    /// filesystem step fails.
    pub fn store(&self, bytes: &[u8]) -> Result<CachedTelegramMedia, TelegramMediaCacheError> {
        let incoming_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if incoming_bytes > MAX_TELEGRAM_MEDIA_BYTES {
            return Err(TelegramMediaCacheError::MediaTooLarge {
                actual_bytes: incoming_bytes,
                limit_bytes: MAX_TELEGRAM_MEDIA_BYTES,
            });
        }
        if incoming_bytes > self.max_total_bytes {
            return Err(TelegramMediaCacheError::ExceedsQuota {
                actual_bytes: incoming_bytes,
                quota_bytes: self.max_total_bytes,
            });
        }

        let sha256_hex = hex::encode(Sha256::digest(bytes));
        let entry_name = format!("{sha256_hex}.bin");
        self.verify_pinned_root()?;
        #[cfg(unix)]
        let lock_file = open_cache_lock(&self.root_fd)?;
        #[cfg(not(unix))]
        let lock_file = open_cache_lock(self.policy.root())?;
        self.verify_pinned_root()?;
        let stored = self.store_locked(bytes, &sha256_hex, &entry_name, incoming_bytes);
        drop(lock_file);
        stored
    }

    /// Load the cached payload stored under `sha256_hex`, when present.
    ///
    /// `sha256_hex` must be exactly 64 lowercase ASCII hex digits. The pinned
    /// root is re-verified first, then the entry is opened with `O_NOFOLLOW`
    /// on Unix through the pinned root descriptor, must be a regular file of
    /// at most [`MAX_TELEGRAM_MEDIA_BYTES`], and its contents must re-hash to
    /// `sha256_hex`; any mismatch or corruption fails closed.
    ///
    /// # Errors
    ///
    /// Returns [`TelegramMediaCacheError`] for an invalid key, a swapped root,
    /// a symlinked or oversized entry, a hash mismatch, or any filesystem
    /// failure.
    pub fn load(&self, sha256_hex: &str) -> Result<Option<Vec<u8>>, TelegramMediaCacheError> {
        validate_cache_key(sha256_hex)?;
        self.verify_pinned_root()?;
        let entry_name = format!("{sha256_hex}.bin");
        #[cfg(unix)]
        let file = PathPolicy::open_regular_read_in_dir(&self.root_fd, &entry_name).map_err(
            |error| {
                if error.kind() == ErrorKind::InvalidData {
                    TelegramMediaCacheError::Security(format!(
                        "Telegram media cache entry '{entry_name}' must be a regular file, not a symlink"
                    ))
                } else {
                    TelegramMediaCacheError::Io(error)
                }
            },
        )?;
        #[cfg(not(unix))]
        let file = {
            let entry_path = self.policy.root().join(&entry_name);
            match std::fs::symlink_metadata(&entry_path) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    return Err(TelegramMediaCacheError::Security(format!(
                        "Telegram media cache entry '{entry_name}' must not be a symlink"
                    )));
                }
                Ok(metadata) if !metadata.is_file() => {
                    return Err(TelegramMediaCacheError::Security(format!(
                        "Telegram media cache entry '{entry_name}' must be a regular file"
                    )));
                }
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(error.into()),
            }
            match self.policy.open_read_resolved(Path::new(&entry_name)) {
                Ok((file, _)) => Some(file),
                Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => None,
                Err(error) => return Err(TelegramMediaCacheError::from(error)),
            }
        };
        let Some(file) = file else {
            return Ok(None);
        };
        let metadata = file.metadata()?;
        if metadata.len() > MAX_TELEGRAM_MEDIA_BYTES {
            return Err(TelegramMediaCacheError::MediaTooLarge {
                actual_bytes: metadata.len(),
                limit_bytes: MAX_TELEGRAM_MEDIA_BYTES,
            });
        }

        let mut bytes = Vec::with_capacity(usize::try_from(metadata.len()).unwrap_or(0));
        file.take(MAX_TELEGRAM_MEDIA_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)?;
        let actual_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if actual_bytes > MAX_TELEGRAM_MEDIA_BYTES {
            return Err(TelegramMediaCacheError::MediaTooLarge {
                actual_bytes,
                limit_bytes: MAX_TELEGRAM_MEDIA_BYTES,
            });
        }
        if hex::encode(Sha256::digest(&bytes)) != sha256_hex {
            return Err(TelegramMediaCacheError::ChecksumMismatch);
        }
        Ok(Some(bytes))
    }

    fn store_locked(
        &self,
        bytes: &[u8],
        sha256_hex: &str,
        entry_name: &str,
        incoming_bytes: u64,
    ) -> Result<CachedTelegramMedia, TelegramMediaCacheError> {
        self.verify_pinned_root()?;
        let (mut entries, existing_bytes) = self.scan_entries()?;
        let existing_target_size = entries
            .iter()
            .find(|entry| entry.name == entry_name)
            .map_or(0, |entry| entry.byte_len);
        entries.retain(|entry| entry.name != entry_name);
        let mut total_bytes = existing_bytes
            .checked_sub(existing_target_size)
            .ok_or(TelegramMediaCacheError::AccountingOverflow)?
            .checked_add(incoming_bytes)
            .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
        if total_bytes > self.max_total_bytes {
            entries.sort_by(|left, right| {
                left.modified
                    .cmp(&right.modified)
                    .then_with(|| left.name.cmp(&right.name))
            });
            total_bytes = self.evict_oldest(entries, total_bytes)?;
        }
        if total_bytes > self.max_total_bytes {
            return Err(TelegramMediaCacheError::QuotaUnsatisfiable {
                needed_bytes: incoming_bytes,
                quota_bytes: self.max_total_bytes,
            });
        }

        self.write_entry_atomic(entry_name, bytes)?;
        Ok(CachedTelegramMedia {
            sha256_hex: sha256_hex.to_owned(),
            byte_len: incoming_bytes,
            path: self.policy.root().join(entry_name),
        })
    }

    #[cfg(unix)]
    fn scan_entries(&self) -> Result<(Vec<CacheEntry>, u64), TelegramMediaCacheError> {
        let mut entries = Vec::new();
        let mut total_bytes = 0_u64;
        for entry in PathPolicy::read_dir_entries_in_dir(&self.root_fd)? {
            let Some(entry_name) = entry.name().to_str() else {
                continue;
            };
            if entry_name == CACHE_LOCK_FILE_NAME || entry_name.starts_with(CACHE_TEMP_FILE_PREFIX)
            {
                continue;
            }
            if !is_cache_entry_file_name(entry_name) || !entry.is_regular_file() {
                continue;
            }
            let byte_len = entry.byte_len();
            total_bytes = total_bytes
                .checked_add(byte_len)
                .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
            entries.push(CacheEntry {
                name: entry_name.to_owned(),
                byte_len,
                modified: entry.modified(),
            });
        }
        Ok((entries, total_bytes))
    }

    #[cfg(not(unix))]
    fn scan_entries(&self) -> Result<(Vec<CacheEntry>, u64), TelegramMediaCacheError> {
        let mut entries = Vec::new();
        let mut total_bytes = 0_u64;
        for entry in std::fs::read_dir(self.policy.root())? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(entry_name) = name.to_str() else {
                continue;
            };
            if entry_name == CACHE_LOCK_FILE_NAME || entry_name.starts_with(CACHE_TEMP_FILE_PREFIX)
            {
                continue;
            }
            if !is_cache_entry_file_name(entry_name) {
                continue;
            }
            let metadata = entry.metadata()?;
            if !metadata.is_file() {
                continue;
            }
            let byte_len = metadata.len();
            total_bytes = total_bytes
                .checked_add(byte_len)
                .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
            entries.push(CacheEntry {
                path: entry.path(),
                name: entry_name.to_owned(),
                byte_len,
                modified: metadata.modified().unwrap_or(UNIX_EPOCH),
            });
        }
        Ok((entries, total_bytes))
    }

    #[cfg(unix)]
    fn evict_oldest(
        &self,
        entries: Vec<CacheEntry>,
        mut total_bytes: u64,
    ) -> Result<u64, TelegramMediaCacheError> {
        self.verify_pinned_root()?;
        for entry in entries {
            if total_bytes <= self.max_total_bytes {
                break;
            }
            PathPolicy::unlink_regular_in_dir(&self.root_fd, &entry.name)?;
            total_bytes = total_bytes
                .checked_sub(entry.byte_len)
                .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
        }
        Ok(total_bytes)
    }

    #[cfg(not(unix))]
    fn evict_oldest(
        &self,
        entries: Vec<CacheEntry>,
        mut total_bytes: u64,
    ) -> Result<u64, TelegramMediaCacheError> {
        self.verify_pinned_root()?;
        for entry in entries {
            if total_bytes <= self.max_total_bytes {
                break;
            }
            match std::fs::symlink_metadata(&entry.path) {
                Ok(metadata) if metadata.file_type().is_symlink() => continue,
                Ok(metadata) if !metadata.is_file() => continue,
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    total_bytes = total_bytes
                        .checked_sub(entry.byte_len)
                        .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
                    continue;
                }
                Err(error) => return Err(error.into()),
            }
            std::fs::remove_file(&entry.path)?;
            total_bytes = total_bytes
                .checked_sub(entry.byte_len)
                .ok_or(TelegramMediaCacheError::AccountingOverflow)?;
        }
        Ok(total_bytes)
    }

    #[cfg(unix)]
    fn write_entry_atomic(
        &self,
        entry_name: &str,
        bytes: &[u8],
    ) -> Result<(), TelegramMediaCacheError> {
        PathPolicy::write_atomic_in_dir(&self.root_fd, entry_name, bytes)?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn write_entry_atomic(
        &self,
        entry_name: &str,
        bytes: &[u8],
    ) -> Result<(), TelegramMediaCacheError> {
        self.policy
            .write_atomic(Path::new(entry_name), bytes, false)
            .map_err(TelegramMediaCacheError::from)
    }

    /// Re-verify that the cache root path still names the pinned root directory.
    ///
    /// On Unix the open root descriptor supplies the reference identity, while
    /// the external path is checked separately for root-swap detection. Actual
    /// cache operations never depend on this pathname lookup.
    fn verify_pinned_root(&self) -> Result<(), TelegramMediaCacheError> {
        #[cfg(unix)]
        {
            let root_metadata = File::from(self.root_fd.try_clone()?).metadata()?;
            if PinnedRootIdentity::of(&root_metadata) != self.pinned_root {
                return Err(TelegramMediaCacheError::RootReplaced);
            }
        }
        let path_metadata = match std::fs::symlink_metadata(self.policy.root()) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == ErrorKind::NotFound => {
                return Err(TelegramMediaCacheError::RootReplaced);
            }
            Err(error) => return Err(error.into()),
        };
        if path_metadata.file_type().is_symlink() {
            return Err(TelegramMediaCacheError::Symlink);
        }
        if !path_metadata.is_dir() {
            return Err(TelegramMediaCacheError::RootReplaced);
        }
        #[cfg(unix)]
        {
            if PinnedRootIdentity::of(&path_metadata) != self.pinned_root {
                return Err(TelegramMediaCacheError::RootReplaced);
            }
        }
        Ok(())
    }
}

/// Open and exclusively lock the advisory lock beneath a pinned cache root.
///
/// The returned [`File`] holds the exclusive advisory lock; dropping it
/// releases the lock. A symlinked or non-regular lock file is refused.
#[cfg(unix)]
fn open_cache_lock(root_fd: &OwnedFd) -> Result<File, TelegramMediaCacheError> {
    let lock_file =
        PathPolicy::open_lock_file_in_dir(root_fd, CACHE_LOCK_FILE_NAME).map_err(|error| {
            if error.kind() == ErrorKind::InvalidData {
                TelegramMediaCacheError::Security(
                    "Telegram media cache lock must be a regular file, not a symlink".to_owned(),
                )
            } else {
                TelegramMediaCacheError::Io(error)
            }
        })?;
    lock_file.lock()?;
    Ok(lock_file)
}

/// Open and exclusively lock the cache advisory lock file inside `root`.
#[cfg(not(unix))]
fn open_cache_lock(root: &Path) -> Result<File, TelegramMediaCacheError> {
    let lock_path = root.join(CACHE_LOCK_FILE_NAME);
    match std::fs::symlink_metadata(&lock_path) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            return Err(TelegramMediaCacheError::Security(format!(
                "Telegram media cache lock '{}' must not be a symlink",
                lock_path.display()
            )));
        }
        Ok(metadata) if !metadata.is_file() => {
            return Err(TelegramMediaCacheError::Security(format!(
                "Telegram media cache lock '{}' must be a regular file",
                lock_path.display()
            )));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }

    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(&lock_path)?;
    lock_file.lock()?;
    Ok(lock_file)
}

/// Verify an existing cache root or create a missing one on non-Unix platforms.
#[cfg(not(unix))]
fn ensure_cache_root(root: &Path) -> Result<(), TelegramMediaCacheError> {
    match std::fs::symlink_metadata(root) {
        Ok(metadata) if metadata.file_type().is_symlink() => {
            Err(TelegramMediaCacheError::Security(format!(
                "Telegram media cache root '{}' must not be a symlink",
                root.display()
            )))
        }
        Ok(metadata) if !metadata.is_dir() => Err(TelegramMediaCacheError::InvalidRoot(format!(
            "Telegram media cache root '{}' must be a directory",
            root.display()
        ))),
        Ok(_) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => create_cache_root(root),
        Err(error) => Err(error.into()),
    }
}

/// Create a missing cache root on non-Unix platforms.
#[cfg(not(unix))]
fn create_cache_root(root: &Path) -> Result<(), TelegramMediaCacheError> {
    match std::fs::create_dir(root) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            match std::fs::symlink_metadata(root) {
                Ok(metadata) if metadata.file_type().is_symlink() => {
                    Err(TelegramMediaCacheError::Security(format!(
                        "Telegram media cache root '{}' must not be a symlink",
                        root.display()
                    )))
                }
                Ok(metadata) if metadata.is_dir() => Ok(()),
                Ok(_) => Err(TelegramMediaCacheError::InvalidRoot(format!(
                    "Telegram media cache root '{}' must be a directory",
                    root.display()
                ))),
                Err(error) => Err(error.into()),
            }
        }
        Err(error) => Err(error.into()),
    }
}

/// Check that `name` is a content-addressed cache entry name (`<64-hex>.bin`).
fn is_cache_entry_file_name(name: &str) -> bool {
    let Some(hex_digits) = name.strip_suffix(".bin") else {
        return false;
    };
    hex_digits.len() == 64 && hex_digits.bytes().all(is_lowercase_hex_digit)
}

fn is_lowercase_hex_digit(byte: u8) -> bool {
    byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')
}

fn validate_cache_key(sha256_hex: &str) -> Result<(), TelegramMediaCacheError> {
    if sha256_hex.len() == 64 && sha256_hex.bytes().all(is_lowercase_hex_digit) {
        Ok(())
    } else {
        Err(TelegramMediaCacheError::InvalidCacheKey)
    }
}

/// A Telegram API file download URL that never leaks its credential by default.
///
/// The credential segment is held zeroized and redacted across [`fmt::Display`]
/// and [`fmt::Debug`] alike; only [`TelegramFileDownloadUrl::expose_request_url`]
/// returns the full transport URL, exclusively for the HTTP caller.
#[derive(Clone)]
pub struct TelegramFileDownloadUrl {
    base_url: String,
    token: Zeroizing<String>,
    file_path: String,
}

fn percent_encode_token(token: &str, uppercase: bool) -> String {
    let mut encoded = String::with_capacity(token.len());
    for byte in token.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(char::from(byte));
        } else if uppercase {
            let _ = fmt::Write::write_fmt(&mut encoded, format_args!("%{byte:02X}"));
        } else {
            let _ = fmt::Write::write_fmt(&mut encoded, format_args!("%{byte:02x}"));
        }
    }
    encoded
}

impl TelegramFileDownloadUrl {
    /// Validate and assemble a file download URL from its parts.
    ///
    /// `file_path` must pass [`validate_telegram_file_path`], `token` must be
    /// non-empty and free of whitespace and control characters, and `base_url`
    /// must use the `https` scheme (a trailing `/` is trimmed).
    ///
    /// # Errors
    ///
    /// Returns a static description when any part violates validation.
    pub fn new(base_url: &str, token: &str, file_path: &str) -> Result<Self, &'static str> {
        Self::build(base_url, token, file_path, false)
    }

    /// Assemble a download URL for a loopback-only local test server.
    #[cfg(test)]
    pub(crate) fn new_for_loopback(
        base_url: &str,
        token: &str,
        file_path: &str,
    ) -> Result<Self, &'static str> {
        Self::build(base_url, token, file_path, true)
    }

    fn build(
        base_url: &str,
        token: &str,
        file_path: &str,
        allow_http_loopback: bool,
    ) -> Result<Self, &'static str> {
        validate_telegram_file_path(file_path)?;
        if token.is_empty()
            || token
                .chars()
                .any(|character| character.is_control() || character.is_whitespace())
        {
            return Err(
                "Telegram API credential must be non-empty without whitespace or control characters",
            );
        }
        if base_url
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
        {
            return Err(
                "Telegram file download base URL must not contain whitespace or control characters",
            );
        }
        let base_url = base_url.trim_end_matches('/');
        let https_with_host = base_url
            .strip_prefix("https://")
            .is_some_and(|host| !host.is_empty());
        let http_loopback_with_port = allow_http_loopback
            && ["http://127.0.0.1:", "http://[::1]:", "http://localhost:"]
                .iter()
                .any(|prefix| {
                    base_url
                        .strip_prefix(*prefix)
                        .is_some_and(|port| !port.is_empty())
                });
        if !https_with_host && !http_loopback_with_port {
            if base_url.starts_with("https://") {
                return Err("Telegram file download base URL must include a host");
            }
            return Err("Telegram file download base URL must use the https scheme");
        }
        Ok(Self {
            base_url: base_url.to_owned(),
            token: Zeroizing::new(token.to_owned()),
            file_path: file_path.to_owned(),
        })
    }

    /// Return the full transport URL, including the raw credential.
    ///
    /// This is the only way to obtain the credential-bearing URL and exists
    /// solely for the HTTP layer issuing the download request.
    pub fn expose_request_url(&self) -> Zeroizing<String> {
        Zeroizing::new(format!(
            "{}/file/bot{}/{}",
            self.base_url,
            self.token.as_str(),
            self.file_path
        ))
    }

    /// Replace raw and upper- or lower-case percent-encoded credentials in `text`.
    pub fn scrub_token(&self, text: &str) -> String {
        let token = self.token.as_str();
        let uppercase = percent_encode_token(token, true);
        let lowercase = percent_encode_token(token, false);
        let mut scrubbed = text.replace(token, REDACTED_PLACEHOLDER);
        if uppercase != token {
            scrubbed = scrubbed.replace(&uppercase, REDACTED_PLACEHOLDER);
        }
        if lowercase != token && lowercase != uppercase {
            scrubbed = scrubbed.replace(&lowercase, REDACTED_PLACEHOLDER);
        }
        scrubbed
    }
}

impl fmt::Display for TelegramFileDownloadUrl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/file/bot{REDACTED_PLACEHOLDER}/{}",
            self.scrub_token(&self.base_url),
            self.scrub_token(&self.file_path)
        )
    }
}

impl fmt::Debug for TelegramFileDownloadUrl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TelegramFileDownloadUrl")
            .field("base_url", &self.scrub_token(&self.base_url))
            .field("token", &REDACTED_PLACEHOLDER)
            .field("file_path", &self.scrub_token(&self.file_path))
            .finish()
    }
}

/// Opt-in Telegram voice transcriber backed by a [`hermes_media::SttProvider`].
///
/// The media MIME type, filename extension, and container magic bytes determine
/// the request format in that order. Voice notes without any recognizable
/// format fall back to Ogg.
#[cfg(feature = "media-stt")]
pub struct HermesMediaVoiceTranscriber<P: SttProvider> {
    provider: P,
    language: Option<String>,
}

#[cfg(feature = "media-stt")]
impl<P: SttProvider> fmt::Debug for HermesMediaVoiceTranscriber<P> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HermesMediaVoiceTranscriber")
            .field("provider", &self.provider.name())
            .field("language", &self.language)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "media-stt")]
impl<P: SttProvider> HermesMediaVoiceTranscriber<P> {
    /// Create an adapter that forwards validated requests to `provider`.
    pub fn new(provider: P) -> Self {
        Self {
            provider,
            language: None,
        }
    }

    /// Set a BCP-47/ISO language hint for every transcription request.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }
}

#[cfg(feature = "media-stt")]
#[async_trait::async_trait]
impl<P: SttProvider> TelegramVoiceTranscriber for HermesMediaVoiceTranscriber<P> {
    async fn transcribe(
        &self,
        media: &TelegramInboundMediaRef,
        _cached: &CachedTelegramMedia,
        bytes: &[u8],
    ) -> HermesResult<String> {
        ensure_audio_size(bytes.len())?;
        let format = resolve_audio_format(media, bytes).ok_or_else(|| {
            HermesError::Validation("Telegram audio format could not be determined".to_owned())
        })?;
        let mut request = SttRequest::new(bytes.to_vec(), format);
        request.language.clone_from(&self.language);
        request.filename = media
            .file_name
            .as_deref()
            .and_then(sanitized_upload_filename);
        request.validate()?;

        let response = self.provider.transcribe(&request).await?;
        if response.text.len() > MAX_TRANSCRIPT_BYTES {
            return Err(HermesError::Validation(format!(
                "STT transcript of {} bytes exceeds the {MAX_TRANSCRIPT_BYTES}-byte limit",
                response.text.len()
            )));
        }
        Ok(response.text)
    }
}

#[cfg(feature = "media-stt")]
fn resolve_audio_format(media: &TelegramInboundMediaRef, bytes: &[u8]) -> Option<AudioFormat> {
    media
        .mime_type
        .as_deref()
        .and_then(audio_format_from_mime)
        .or_else(|| {
            media
                .file_name
                .as_deref()
                .and_then(audio_format_from_filename)
        })
        .or_else(|| hermes_media::sniff_audio_format(bytes))
        .or_else(|| (media.kind == TelegramInboundMediaKind::Voice).then_some(AudioFormat::Ogg))
}

#[cfg(feature = "media-stt")]
fn audio_format_from_mime(mime_type: &str) -> Option<AudioFormat> {
    let essence = mime_type.split(';').next()?.trim();
    let (top_level, subtype) = essence.split_once('/')?;
    if !top_level.trim().eq_ignore_ascii_case("audio") {
        return None;
    }
    let subtype = subtype.trim().to_ascii_lowercase();
    let subtype = subtype
        .strip_prefix("x-")
        .or_else(|| subtype.strip_prefix("vnd."))
        .unwrap_or(subtype.as_str());
    if subtype == "l16" {
        Some(AudioFormat::Pcm16)
    } else {
        AudioFormat::from_name(subtype)
    }
}

#[cfg(feature = "media-stt")]
fn audio_format_from_filename(file_name: &str) -> Option<AudioFormat> {
    AudioFormat::from_path(Path::new(file_name))
}

#[cfg(feature = "media-stt")]
fn sanitized_upload_filename(raw: &str) -> Option<String> {
    let name = Path::new(raw).file_name()?.to_str()?;
    let valid = !name.is_empty()
        && name.len() <= MAX_TELEGRAM_FILE_NAME_LEN
        && !name.starts_with('.')
        && name.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '-' | '_')
        });
    valid.then(|| name.to_owned())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs::FileTimes;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, SystemTime};

    use serde_json::json;
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    use super::TelegramInboundMediaKind::{
        Animation, Audio, Document, Photo, Sticker, Video, Voice,
    };
    use super::{
        DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES, MAX_TELEGRAM_FILE_NAME_LEN, MAX_TELEGRAM_FILE_PATH_LEN,
        MAX_TELEGRAM_MEDIA_BYTES, MAX_TELEGRAM_MEDIA_ID_LEN, MAX_TELEGRAM_MIME_TYPE_LEN,
        REDACTED_PLACEHOLDER, TelegramFileDownloadUrl, TelegramInboundMediaRef, TelegramMediaCache,
        TelegramMediaCacheError, extract_telegram_media_refs, validate_telegram_file_path,
    };

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn extracts_all_media_kinds_in_required_order() {
        let message = json!({
            "voice": {
                "file_id": "voice-1",
                "file_unique_id": "voice-unique-1",
                "file_name": "note.ogg",
                "mime_type": "audio/ogg",
                "file_size": 100,
                "duration": 3
            },
            "audio": {
                "file_id": "audio-1",
                "file_unique_id": "audio-unique-1",
                "file_name": "song.mp3",
                "mime_type": "audio/mpeg",
                "file_size": 200,
                "duration": 120
            },
            "photo": [
                {
                    "file_id": "photo-small",
                    "file_size": 50,
                    "width": 90,
                    "height": 90
                },
                {
                    "file_id": "photo-large",
                    "file_unique_id": "photo-unique-1",
                    "file_size": 150,
                    "width": 640,
                    "height": 480
                }
            ],
            "document": {
                "file_id": "document-1",
                "file_unique_id": "document-unique-1",
                "file_name": "report.pdf",
                "mime_type": "application/pdf",
                "file_size": 300
            },
            "video": {
                "file_id": "video-1",
                "file_unique_id": "video-unique-1",
                "file_name": "clip.mp4",
                "mime_type": "video/mp4",
                "file_size": 400,
                "duration": 15
            },
            "animation": {
                "file_id": "animation-1",
                "file_unique_id": "animation-unique-1",
                "file_name": "loop.gif",
                "mime_type": "image/gif",
                "file_size": 500,
                "duration": 2
            },
            "sticker": {
                "file_id": "sticker-1",
                "file_unique_id": "sticker-unique-1",
                "mime_type": "image/webp",
                "file_size": 600
            }
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 7);
        assert_eq!(
            media_refs
                .iter()
                .map(|media_ref| media_ref.kind)
                .collect::<Vec<_>>(),
            vec![Voice, Audio, Photo, Document, Video, Animation, Sticker]
        );
        assert_eq!(
            media_refs
                .iter()
                .map(|media_ref| media_ref.file_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "voice-1",
                "audio-1",
                "photo-large",
                "document-1",
                "video-1",
                "animation-1",
                "sticker-1"
            ]
        );
        assert_eq!(
            media_refs[0].file_unique_id.as_deref(),
            Some("voice-unique-1")
        );
        assert_eq!(media_refs[0].file_name.as_deref(), Some("note.ogg"));
        assert_eq!(media_refs[0].mime_type.as_deref(), Some("audio/ogg"));
        assert_eq!(media_refs[0].file_size, Some(100));
        assert_eq!(media_refs[0].duration_secs, Some(3));
        assert_eq!(media_refs[1].duration_secs, Some(120));
        assert_eq!(media_refs[4].duration_secs, Some(15));
        assert_eq!(media_refs[5].duration_secs, Some(2));
        assert_eq!(media_refs[6].duration_secs, None);
    }

    #[test]
    fn accepts_values_at_exact_limits() {
        let max_id = "i".repeat(MAX_TELEGRAM_MEDIA_ID_LEN);
        let max_name = "n".repeat(MAX_TELEGRAM_FILE_NAME_LEN);
        let max_mime = "m".repeat(MAX_TELEGRAM_MIME_TYPE_LEN);
        let message = json!({
            "document": {
                "file_id": max_id,
                "file_size": MAX_TELEGRAM_MEDIA_BYTES,
                "file_name": max_name,
                "mime_type": max_mime
            },
            "sticker": {"file_id": "sticker-without-size"}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 2);
        assert_eq!(media_refs[0].file_id.len(), MAX_TELEGRAM_MEDIA_ID_LEN);
        assert_eq!(media_refs[0].file_size, Some(MAX_TELEGRAM_MEDIA_BYTES));
        assert_eq!(
            media_refs[0].file_name.as_deref().map(str::len),
            Some(MAX_TELEGRAM_FILE_NAME_LEN)
        );
        assert_eq!(
            media_refs[0].mime_type.as_deref().map(str::len),
            Some(MAX_TELEGRAM_MIME_TYPE_LEN)
        );
        assert_eq!(media_refs[1].file_size, None);

        let max_path = "p".repeat(MAX_TELEGRAM_FILE_PATH_LEN);
        assert_eq!(
            validate_telegram_file_path(&max_path),
            Ok(max_path.as_str())
        );
    }

    #[test]
    fn prefers_larger_file_size_even_with_smaller_dimensions() {
        let message = json!({
            "photo": [
                {
                    "file_id": "large-dimensions",
                    "file_size": 10,
                    "width": 4_000,
                    "height": 3_000
                },
                {
                    "file_id": "larger-file-size",
                    "file_size": 20,
                    "width": 8,
                    "height": 8
                }
            ]
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Photo);
        assert_eq!(media_refs[0].file_id, "larger-file-size");
        assert_eq!(media_refs[0].file_size, Some(20));
    }

    #[test]
    fn rejects_malformed_file_sizes_fail_closed() {
        let message = json!({
            "voice": {"file_id": "voice-1", "file_size": "20971521"},
            "audio": {"file_id": "audio-1", "file_size": -1},
            "document": {"file_id": "document-1", "file_size": 1.5},
            "video": {"file_id": "video-1", "file_size": null},
            "animation": {"file_id": "animation-1", "file_size": {}},
            "sticker": {"file_id": "sticker-1", "file_size": true},
            "photo": [
                {"file_id": "photo-string", "file_size": "1024"},
                {"file_id": "photo-array", "file_size": []}
            ]
        });

        assert_eq!(
            extract_telegram_media_refs(&message),
            Vec::<TelegramInboundMediaRef>::new()
        );
    }

    #[test]
    fn ignores_non_object_messages_and_media_fields() {
        for message in [json!(null), json!([]), json!("message"), json!(42)] {
            assert_eq!(
                extract_telegram_media_refs(&message),
                Vec::<TelegramInboundMediaRef>::new()
            );
        }

        let message = json!({
            "voice": "not-an-object",
            "audio": 42,
            "photo": {},
            "document": null,
            "video": [],
            "animation": false,
            "sticker": "not-an-object"
        });

        assert_eq!(
            extract_telegram_media_refs(&message),
            Vec::<TelegramInboundMediaRef>::new()
        );
    }

    #[test]
    fn selects_largest_valid_photo_and_skips_oversized_entries() {
        let message = json!({
            "photo": [
                {
                    "file_id": "small-dimensions",
                    "file_size": 10,
                    "width": 100,
                    "height": 100
                },
                {
                    "file_id": "largest-dimensions",
                    "file_size": 10,
                    "width": 200,
                    "height": 200
                },
                {
                    "file_id": "oversized",
                    "file_size": MAX_TELEGRAM_MEDIA_BYTES + 1,
                    "width": 10_000,
                    "height": 10_000
                },
                {
                    "file_id": "no-file-size",
                    "width": 9_999,
                    "height": 9_999
                }
            ]
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Photo);
        assert_eq!(media_refs[0].file_id, "largest-dimensions");
        assert_eq!(media_refs[0].file_size, Some(10));
    }

    #[test]
    fn skips_invalid_file_ids_and_clears_invalid_unique_ids() {
        let oversized_id = "x".repeat(MAX_TELEGRAM_MEDIA_ID_LEN + 1);
        let message = json!({
            "voice": {"file_id": "bad id"},
            "audio": {"file_id": ""},
            "document": {"file_id": "line\nbreak"},
            "video": {"file_id": "non-ascii-\u{00e9}"},
            "animation": {
                "file_id": "valid-animation",
                "file_unique_id": "bad unique id"
            },
            "sticker": {"file_id": oversized_id}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 1);
        assert_eq!(media_refs[0].kind, Animation);
        assert_eq!(media_refs[0].file_id, "valid-animation");
        assert_eq!(media_refs[0].file_unique_id, None);
    }

    #[test]
    fn sanitizes_file_names_and_rejects_traversal_components() {
        let truncated_name = "a".repeat(MAX_TELEGRAM_FILE_NAME_LEN - 1);
        let long_name = format!("{truncated_name}\u{00e9}");
        let message = json!({
            "voice": {
                "file_id": "voice-1",
                "file_name": "bad\u{0000}\u{202E}\u{2066}\u{200B}\u{E0001}name\u{2028}.ogg"
            },
            "audio": {
                "file_id": "audio-1",
                "file_name": "../../etc/passwd"
            },
            "document": {
                "file_id": "document-1",
                "file_name": "..\\..\\secret.pdf"
            },
            "video": {
                "file_id": "video-1",
                "file_name": ".."
            },
            "animation": {
                "file_id": "animation-1",
                "file_name": long_name
            },
            "sticker": {
                "file_id": "sticker-1",
                "file_name": "."
            }
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 6);
        assert_eq!(media_refs[0].file_name.as_deref(), Some("badname .ogg"));
        assert_eq!(media_refs[1].file_name.as_deref(), Some("passwd"));
        assert_eq!(media_refs[2].file_name.as_deref(), Some("secret.pdf"));
        assert_eq!(media_refs[3].file_name, None);
        assert_eq!(
            media_refs[4].file_name.as_deref(),
            Some(truncated_name.as_str())
        );
        assert_eq!(media_refs[5].file_name, None);
    }

    #[test]
    fn sanitizes_mime_types() {
        let oversized_mime = format!("{}/plain", "a".repeat(MAX_TELEGRAM_MIME_TYPE_LEN + 1));
        let message = json!({
            "voice": {"file_id": "voice-1", "mime_type": "  audio/ogg  "},
            "audio": {"file_id": "audio-1", "mime_type": "audio/ ogg"},
            "document": {"file_id": "document-1", "mime_type": "application/pdf\u{0000}"},
            "video": {"file_id": "video-1", "mime_type": "video/mp4\u{00e9}"},
            "animation": {"file_id": "animation-1", "mime_type": oversized_mime},
            "sticker": {"file_id": "sticker-1", "mime_type": "image/webp"}
        });

        let media_refs = extract_telegram_media_refs(&message);

        assert_eq!(media_refs.len(), 6);
        assert_eq!(media_refs[0].mime_type.as_deref(), Some("audio/ogg"));
        assert_eq!(media_refs[1].mime_type, None);
        assert_eq!(media_refs[2].mime_type, None);
        assert_eq!(media_refs[3].mime_type, None);
        assert_eq!(media_refs[4].mime_type, None);
        assert_eq!(media_refs[5].mime_type.as_deref(), Some("image/webp"));
    }

    #[test]
    fn validates_telegram_file_paths() {
        for path in ["photos/file_1.jpg", "documents/2026/report.pdf", "a.b-c_d"] {
            assert_eq!(validate_telegram_file_path(path), Ok(path));
        }

        let oversized_path = "a".repeat(MAX_TELEGRAM_FILE_PATH_LEN + 1);
        for path in [
            "",
            "/etc/passwd",
            ".",
            "..",
            "../secret",
            "photos/../secret",
            "photos/./file",
            "photos//file",
            "photos/",
            "photos/file.jpg?size=1",
            "photos/file.jpg#fragment",
            "https://example.invalid/file",
            "C:/outside/file.txt",
            "C:outside.txt",
            "photos\\file.jpg",
            "photos/fi\u{0000}le.jpg",
            "photos/file\nname.jpg",
            "photos/final report.jpg",
            "voice/%2e%2e/secret",
            "voice/.%2e/secret",
            "voice/%2e./secret",
            "voice/%2e%2e%2fsecret",
            "voice/%5csecret",
            "voice/%00secret",
            "voice/%0asecret",
            "voice/%3fsecret",
            "voice/%23secret",
            "voice/%252e%252e/secret",
            oversized_path.as_str(),
        ] {
            assert!(
                validate_telegram_file_path(path).is_err(),
                "accepted unsafe path {path:?}"
            );
        }
    }

    fn sha256_hex_of(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    fn cache_entry_path(root: &Path, sha256_hex: &str) -> PathBuf {
        root.join(format!("{sha256_hex}.bin"))
    }

    fn set_modified_time(path: &Path, seconds_from_epoch: u64) {
        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        let times = FileTimes::new()
            .set_modified(SystemTime::UNIX_EPOCH + Duration::from_secs(seconds_from_epoch));
        file.set_times(times).unwrap();
    }

    fn bin_file_names(root: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(root)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| {
                std::path::Path::new(name)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("bin"))
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn stores_and_loads_media_under_content_addressed_keys() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let payload = b"telegram media payload";

        let cached = cache.store(payload).unwrap();
        let expected_hex = sha256_hex_of(payload);

        assert_eq!(cached.sha256_hex, expected_hex);
        assert_eq!(cached.byte_len, u64::try_from(payload.len()).unwrap_or(0));
        assert_eq!(
            cached.path,
            cache_entry_path(directory.path(), &expected_hex)
        );
        assert_eq!(
            cache.load(&expected_hex).unwrap(),
            Some(payload.to_vec()),
            "stored media must round-trip byte-for-byte"
        );
        assert_eq!(
            cache.load(&sha256_hex_of(b"never stored")).unwrap(),
            None,
            "missing keys must load as absent"
        );

        let again = cache.store(payload).unwrap();
        assert_eq!(again.sha256_hex, expected_hex);
        assert_eq!(
            bin_file_names(directory.path()),
            [format!("{expected_hex}.bin")],
            "storing the same content twice must keep exactly one entry"
        );
    }

    #[test]
    fn rejects_media_above_the_per_object_limit_without_touching_the_cache() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let oversized = vec![0_u8; usize::try_from(MAX_TELEGRAM_MEDIA_BYTES).unwrap_or(0) + 1];

        let error = cache.store(&oversized).unwrap_err();

        assert!(matches!(
            error,
            TelegramMediaCacheError::MediaTooLarge { .. }
        ));
        assert!(
            std::fs::read_dir(directory.path())
                .unwrap()
                .next()
                .is_none(),
            "oversized media must be refused before the cache root is touched"
        );
    }

    #[test]
    fn rejects_quota_overflow_without_evicting_existing_entries() {
        let directory = tempdir().unwrap();
        let cache = TelegramMediaCache::new(directory.path(), 64).unwrap();
        let cached = cache.store(&[1_u8; 32]).unwrap();

        let error = cache.store(&[2_u8; 65]).unwrap_err();

        assert!(matches!(
            error,
            TelegramMediaCacheError::ExceedsQuota { .. }
        ));
        assert_eq!(
            cache.load(&cached.sha256_hex).unwrap(),
            Some(vec![1_u8; 32]),
            "the existing entry must survive a rejected oversized store"
        );
        assert_eq!(
            bin_file_names(directory.path()),
            [format!("{}.bin", cached.sha256_hex)]
        );
    }

    #[test]
    fn evicts_the_oldest_modified_entries_first() {
        let directory = tempdir().unwrap();
        let cache = TelegramMediaCache::new(directory.path(), 128).unwrap();
        let first = cache.store(&[1_u8; 32]).unwrap();
        let second = cache.store(&[2_u8; 32]).unwrap();
        let third = cache.store(&[3_u8; 32]).unwrap();
        let fourth = cache.store(&[4_u8; 32]).unwrap();
        set_modified_time(&cache_entry_path(directory.path(), &first.sha256_hex), 100);
        set_modified_time(&cache_entry_path(directory.path(), &second.sha256_hex), 200);
        set_modified_time(&cache_entry_path(directory.path(), &third.sha256_hex), 300);
        set_modified_time(&cache_entry_path(directory.path(), &fourth.sha256_hex), 400);

        let fifth = cache.store(&[5_u8; 32]).unwrap();

        assert_eq!(
            cache.load(&first.sha256_hex).unwrap(),
            None,
            "the oldest-modified entry must be evicted to fit the new one"
        );
        for cached in [&second, &third, &fourth, &fifth] {
            assert!(
                cache.load(&cached.sha256_hex).unwrap().is_some(),
                "recent entries must survive eviction"
            );
        }
        assert_eq!(bin_file_names(directory.path()).len(), 4);
    }

    #[test]
    fn quota_scan_skips_lock_and_stranded_temporary_files() {
        let directory = tempdir().unwrap();
        let cache = TelegramMediaCache::new(directory.path(), 64).unwrap();
        std::fs::write(directory.path().join(".tmp-stranded"), [0_u8; 128]).unwrap();

        let cached = cache.store(&[7_u8; 32]).unwrap();

        assert!(cache.load(&cached.sha256_hex).unwrap().is_some());
        assert!(
            directory.path().join(".tmp-stranded").exists(),
            "stranded temporary files must never be counted or evicted"
        );
        assert!(directory.path().join(".cache.lock").exists());
    }

    #[test]
    fn fails_closed_when_cached_bytes_do_not_match_the_key() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let cached = cache.store(b"original payload").unwrap();
        std::fs::write(
            cache_entry_path(directory.path(), &cached.sha256_hex),
            b"tampered payload",
        )
        .unwrap();

        assert!(matches!(
            cache.load(&cached.sha256_hex).unwrap_err(),
            TelegramMediaCacheError::ChecksumMismatch
        ));
    }

    #[test]
    fn rejects_cache_keys_that_are_not_64_lowercase_hex_digits() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let short_key = "0".repeat(63);
        let long_key = "0".repeat(65);
        let upper_key = "A".repeat(64);
        let non_hex_key = "g".repeat(64);
        let suffixed_key = format!("{}.bin", "0".repeat(64));

        for key in [
            "",
            "abc",
            short_key.as_str(),
            long_key.as_str(),
            upper_key.as_str(),
            non_hex_key.as_str(),
            suffixed_key.as_str(),
            "../../etc/passwd",
        ] {
            assert!(
                matches!(
                    cache.load(key),
                    Err(TelegramMediaCacheError::InvalidCacheKey)
                ),
                "cache key {key:?} must be rejected"
            );
        }
    }

    #[test]
    fn rejects_a_zero_quota_and_non_directory_roots() {
        let directory = tempdir().unwrap();

        assert!(matches!(
            TelegramMediaCache::new(directory.path(), 0).unwrap_err(),
            TelegramMediaCacheError::ZeroQuota
        ));

        let file_root = directory.path().join("not-a-directory");
        std::fs::write(&file_root, b"payload").unwrap();
        assert!(matches!(
            TelegramMediaCache::new(&file_root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap_err(),
            TelegramMediaCacheError::InvalidRoot(_)
        ));
        assert_eq!(DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES, 256 * 1024 * 1024);
    }

    #[cfg(unix)]
    #[test]
    fn creates_a_missing_root_with_private_permissions() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("media-cache");

        TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();

        let mode = std::fs::metadata(&root).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinked_cache_roots() {
        let directory = tempdir().unwrap();
        let real_root = directory.path().join("real");
        std::fs::create_dir(&real_root).unwrap();
        let linked_root = directory.path().join("linked");
        std::os::unix::fs::symlink(&real_root, &linked_root).unwrap();

        let error =
            TelegramMediaCache::new(&linked_root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap_err();

        assert!(matches!(error, TelegramMediaCacheError::Security(_)));
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_trailing_slash_symlink_without_touching_its_target() {
        let directory = tempdir().unwrap();
        let real_root = directory.path().join("real");
        std::fs::create_dir(&real_root).unwrap();
        std::fs::set_permissions(&real_root, std::fs::Permissions::from_mode(0o755)).unwrap();
        let linked_root = directory.path().join("linked");
        std::os::unix::fs::symlink(&real_root, &linked_root).unwrap();
        let linked_root_with_slash = PathBuf::from(format!("{}/", linked_root.display()));

        let error =
            TelegramMediaCache::new(&linked_root_with_slash, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES)
                .unwrap_err();

        assert!(matches!(error, TelegramMediaCacheError::Security(_)));
        let mode = std::fs::metadata(&real_root).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o755);
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlinked_cache_entries() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let cached = cache.store(b"payload").unwrap();
        let entry_path = cache_entry_path(directory.path(), &cached.sha256_hex);
        let outside = directory.path().join("outside.bin");
        std::fs::write(&outside, b"outside payload").unwrap();
        std::fs::remove_file(&entry_path).unwrap();
        std::os::unix::fs::symlink(&outside, &entry_path).unwrap();

        let error = cache.load(&cached.sha256_hex).unwrap_err();

        assert!(matches!(error, TelegramMediaCacheError::Security(_)));
        assert!(
            error.to_string().contains("symlink"),
            "the refusal must name the symlink: {error}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn refuses_a_symlinked_cache_lock_file() {
        let directory = tempdir().unwrap();
        let cache =
            TelegramMediaCache::new(directory.path(), DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let lock_path = directory.path().join(".cache.lock");
        let outside = directory.path().join("outside.lock");
        std::fs::write(&outside, b"lock").unwrap();
        std::os::unix::fs::symlink(&outside, &lock_path).unwrap();

        let error = cache.store(b"payload").unwrap_err();

        assert!(matches!(error, TelegramMediaCacheError::Security(_)));
    }

    #[cfg(unix)]
    #[test]
    fn eviction_never_unlinks_symlinks() {
        let directory = tempdir().unwrap();
        let cache = TelegramMediaCache::new(directory.path(), 128).unwrap();
        let first = cache.store(&[1_u8; 32]).unwrap();
        let second = cache.store(&[2_u8; 32]).unwrap();
        let third = cache.store(&[3_u8; 32]).unwrap();
        let fourth = cache.store(&[4_u8; 32]).unwrap();
        set_modified_time(&cache_entry_path(directory.path(), &first.sha256_hex), 100);
        set_modified_time(&cache_entry_path(directory.path(), &second.sha256_hex), 200);
        set_modified_time(&cache_entry_path(directory.path(), &third.sha256_hex), 300);
        set_modified_time(&cache_entry_path(directory.path(), &fourth.sha256_hex), 400);
        let linked_name = format!("{}.bin", "f".repeat(64));
        let outside = directory.path().join("outside.bin");
        std::fs::write(&outside, b"outside payload").unwrap();
        std::os::unix::fs::symlink(&outside, directory.path().join(&linked_name)).unwrap();

        cache.store(&[5_u8; 32]).unwrap();

        assert!(
            std::fs::symlink_metadata(directory.path().join(&linked_name))
                .unwrap()
                .file_type()
                .is_symlink(),
            "symlinked entries must never be counted or unlinked"
        );
        assert_eq!(cache.load(&first.sha256_hex).unwrap(), None);
        assert!(cache.load(&second.sha256_hex).unwrap().is_some());
        assert!(cache.load(&third.sha256_hex).unwrap().is_some());
        assert!(cache.load(&fourth.sha256_hex).unwrap().is_some());
    }

    #[cfg(unix)]
    #[test]
    fn fails_closed_when_the_cache_root_is_swapped_for_a_symlink() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("media-cache");
        let cache = TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let cached = cache.store(b"payload").unwrap();

        std::fs::rename(&root, directory.path().join("moved-cache")).unwrap();
        std::os::unix::fs::symlink(directory.path().join("decoy"), &root).unwrap();

        assert!(
            matches!(
                cache.store(b"replacement payload").unwrap_err(),
                TelegramMediaCacheError::Symlink
            ),
            "store must fail closed through a root replaced by a symlink"
        );
        assert!(
            matches!(
                cache.load(&cached.sha256_hex).unwrap_err(),
                TelegramMediaCacheError::Symlink
            ),
            "load must fail closed through a root replaced by a symlink"
        );
    }

    #[cfg(unix)]
    #[test]
    fn fails_closed_when_the_cache_root_is_replaced_by_another_directory() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("media-cache");
        let cache = TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();
        let cached = cache.store(b"payload").unwrap();

        std::fs::rename(&root, directory.path().join("moved-cache")).unwrap();
        std::fs::create_dir(&root).unwrap();

        assert!(
            matches!(
                cache.store(b"replacement payload").unwrap_err(),
                TelegramMediaCacheError::RootReplaced
            ),
            "store must fail closed through a root replaced by another directory"
        );
        assert!(
            matches!(
                cache.load(&cached.sha256_hex).unwrap_err(),
                TelegramMediaCacheError::RootReplaced
            ),
            "load must fail closed through a root replaced by another directory"
        );
    }

    #[cfg(unix)]
    #[test]
    fn tightens_an_existing_cache_root_to_owner_only_permissions() {
        let directory = tempdir().unwrap();
        let root = directory.path().join("media-cache");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();

        TelegramMediaCache::new(&root, DEFAULT_TELEGRAM_MEDIA_CACHE_BYTES).unwrap();

        let mode = std::fs::metadata(&root).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
    }

    #[test]
    fn re_storing_a_cached_entry_in_a_full_cache_evicts_nothing() {
        let directory = tempdir().unwrap();
        let cache = TelegramMediaCache::new(directory.path(), 96).unwrap();
        let first = cache.store(&[1_u8; 32]).unwrap();
        let second = cache.store(&[2_u8; 32]).unwrap();
        let third = cache.store(&[3_u8; 32]).unwrap();
        set_modified_time(&cache_entry_path(directory.path(), &first.sha256_hex), 100);
        set_modified_time(&cache_entry_path(directory.path(), &second.sha256_hex), 200);
        set_modified_time(&cache_entry_path(directory.path(), &third.sha256_hex), 300);

        let re_stored = cache.store(&[3_u8; 32]).unwrap();

        assert_eq!(re_stored.sha256_hex, third.sha256_hex);
        for cached in [&first, &second, &third] {
            assert!(
                cache.load(&cached.sha256_hex).unwrap().is_some(),
                "re-storing cached content must not evict unrelated entries"
            );
        }
        assert_eq!(bin_file_names(directory.path()).len(), 3);
    }

    #[test]
    fn re_storing_after_quota_reduction_never_double_subtracts_the_target() {
        let directory = tempdir().unwrap();
        let (first, second, third) = {
            let cache = TelegramMediaCache::new(directory.path(), 96).unwrap();
            (
                cache.store(&[1_u8; 32]).unwrap(),
                cache.store(&[2_u8; 32]).unwrap(),
                cache.store(&[3_u8; 32]).unwrap(),
            )
        };
        let cache = TelegramMediaCache::new(directory.path(), 64).unwrap();
        set_modified_time(&cache_entry_path(directory.path(), &first.sha256_hex), 100);
        set_modified_time(&cache_entry_path(directory.path(), &second.sha256_hex), 200);
        set_modified_time(&cache_entry_path(directory.path(), &third.sha256_hex), 300);

        cache.store(&[1_u8; 32]).unwrap();

        let names = bin_file_names(directory.path());
        let cached_bytes = names
            .iter()
            .map(|name| {
                std::fs::metadata(directory.path().join(name))
                    .unwrap()
                    .len()
            })
            .sum::<u64>();
        assert_eq!(names.len(), 2);
        assert!(
            cached_bytes <= 64,
            "replacement accounting must leave at most 64 bytes, found {cached_bytes}"
        );
        assert_eq!(cache.load(&second.sha256_hex).unwrap(), None);
        assert!(cache.load(&first.sha256_hex).unwrap().is_some());
        assert!(cache.load(&third.sha256_hex).unwrap().is_some());
    }

    #[test]
    fn telegram_file_download_urls_never_expose_the_credential() {
        let url = TelegramFileDownloadUrl::new(
            "https://files.example.invalid/",
            "credential-value-123",
            "photos/file_1.jpg",
        )
        .unwrap();

        assert_eq!(
            url.expose_request_url().to_string(),
            "https://files.example.invalid/file/botcredential-value-123/photos/file_1.jpg"
        );
        let displayed = format!("{url}");
        assert!(
            !displayed.contains("credential-value-123"),
            "Display must never contain the credential"
        );
        assert!(displayed.contains("<redacted>"));
        assert!(displayed.contains("photos/file_1.jpg"));
        let debugged = format!("{url:?}");
        assert!(
            !debugged.contains("credential-value-123"),
            "Debug must never contain the credential"
        );
        assert!(debugged.contains("<redacted>"));

        let raw = url.expose_request_url();
        let scrubbed = url.scrub_token(&format!("request failed: {}", raw.as_str()));
        assert!(!scrubbed.contains("credential-value-123"));
        assert!(scrubbed.contains("<redacted>"));
        assert!(scrubbed.contains("request failed:"));
    }

    #[test]
    fn scrubs_percent_encoded_credentials_from_display_debug_and_errors() {
        let token = "123456:AbC_def-789";
        let url = TelegramFileDownloadUrl::new(
            "https://files.example.invalid/123456%3AAbC_def-789",
            token,
            "photos/123456:AbC_def-789.jpg",
        )
        .unwrap();
        let encoded = ["123456%3AAbC_def-789", "123456%3aAbC_def-789"];

        for rendered in [format!("{url}"), format!("{url:?}")] {
            assert!(!rendered.contains(token), "{rendered}");
            assert!(encoded.iter().all(|value| !rendered.contains(*value)));
        }
        for encoded in encoded {
            let scrubbed = url.scrub_token(&format!("request failed: {encoded}"));
            assert!(!scrubbed.contains("AbC_def-789"), "{scrubbed}");
            assert!(scrubbed.contains(REDACTED_PLACEHOLDER), "{scrubbed}");
        }
    }

    #[test]
    fn scrubs_the_credential_embedded_in_other_url_fields() {
        let url = TelegramFileDownloadUrl::new(
            "https://files.credential-value-123.example.invalid",
            "credential-value-123",
            "photos/credential-value-123.jpg",
        )
        .unwrap();

        let displayed = format!("{url}");
        assert!(
            !displayed.contains("credential-value-123"),
            "Display must scrub the credential from every field: {displayed}"
        );
        let debugged = format!("{url:?}");
        assert!(
            !debugged.contains("credential-value-123"),
            "Debug must scrub the credential from every field: {debugged}"
        );
        for formatted in [displayed, debugged] {
            assert!(formatted.contains(REDACTED_PLACEHOLDER));
        }
    }

    #[test]
    fn validates_telegram_file_download_url_parts() {
        for base_url in [
            "",
            "http://files.example.invalid",
            "https://",
            "ftp://files.example.invalid",
            "https://files.example.invalid/payload path",
        ] {
            assert!(
                TelegramFileDownloadUrl::new(base_url, "credential", "photos/file_1.jpg").is_err(),
                "base URL {base_url:?} must be rejected"
            );
        }
        for token in [
            "",
            "two words",
            "tab\tcredential",
            "line\nbreak",
            "nul\u{0}",
        ] {
            assert!(
                TelegramFileDownloadUrl::new(
                    "https://files.example.invalid",
                    token,
                    "photos/file_1.jpg"
                )
                .is_err(),
                "credential {token:?} must be rejected"
            );
        }
        for file_path in ["", "/absolute/path", "../escape", "photos/file name.jpg"] {
            assert!(
                TelegramFileDownloadUrl::new(
                    "https://files.example.invalid",
                    "credential",
                    file_path
                )
                .is_err(),
                "file path {file_path:?} must be rejected"
            );
        }
    }
}

#[cfg(all(test, feature = "media-stt"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod stt_tests {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use hermes_core::{HermesError, HermesResult};
    use hermes_media::{
        AudioFormat, MAX_AUDIO_BYTES, MAX_TRANSCRIPT_BYTES, SttProvider, SttRequest, SttResponse,
    };

    use super::{
        CachedTelegramMedia, HermesMediaVoiceTranscriber, TelegramInboundMediaKind,
        TelegramInboundMediaRef, TelegramVoiceTranscriber,
    };

    enum FakeReply {
        Text(String),
        Error(String),
    }

    struct FakeSttProvider {
        reply: FakeReply,
        log: Arc<Mutex<Option<SttRequest>>>,
    }

    impl FakeSttProvider {
        fn text(text: impl Into<String>, log: Arc<Mutex<Option<SttRequest>>>) -> Self {
            Self {
                reply: FakeReply::Text(text.into()),
                log,
            }
        }

        fn error(message: impl Into<String>, log: Arc<Mutex<Option<SttRequest>>>) -> Self {
            Self {
                reply: FakeReply::Error(message.into()),
                log,
            }
        }
    }

    #[async_trait]
    impl SttProvider for FakeSttProvider {
        fn name(&self) -> &'static str {
            "fake"
        }

        async fn transcribe(&self, request: &SttRequest) -> HermesResult<SttResponse> {
            if let Ok(mut recorded) = self.log.lock() {
                *recorded = Some(request.clone());
            }
            match &self.reply {
                FakeReply::Text(text) => Ok(SttResponse {
                    text: text.clone(),
                    language: None,
                    duration_secs: None,
                    provider: self.name().to_owned(),
                }),
                FakeReply::Error(message) => Err(HermesError::Provider(message.clone())),
            }
        }
    }

    fn request_log() -> Arc<Mutex<Option<SttRequest>>> {
        Arc::new(Mutex::new(None))
    }

    fn recorded(log: &Mutex<Option<SttRequest>>) -> Option<SttRequest> {
        log.lock().ok().and_then(|request| request.clone())
    }

    fn media_ref(
        kind: TelegramInboundMediaKind,
        mime_type: Option<&str>,
        file_name: Option<&str>,
    ) -> TelegramInboundMediaRef {
        TelegramInboundMediaRef {
            kind,
            file_id: "file-1".to_owned(),
            file_unique_id: None,
            file_name: file_name.map(str::to_owned),
            mime_type: mime_type.map(str::to_owned),
            file_size: Some(4),
            duration_secs: None,
        }
    }

    fn cached_media() -> CachedTelegramMedia {
        CachedTelegramMedia {
            sha256_hex: "00".repeat(32),
            byte_len: 4,
            path: "media.bin".into(),
        }
    }

    #[tokio::test]
    async fn transcribes_voice_note_using_mime_format() {
        let log = request_log();
        let provider = FakeSttProvider::text("hello from speech", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider).with_language("en");
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("voice.ogg"),
        );

        let recognized = transcriber
            .transcribe(&media, &cached_media(), b"unrecognized magic")
            .await
            .expect("voice transcription should succeed");
        let request = recorded(&log).expect("provider should receive a request");

        assert_eq!(recognized, "hello from speech");
        assert_eq!(request.format, AudioFormat::Ogg);
        assert_eq!(request.language.as_deref(), Some("en"));
        assert_eq!(request.filename.as_deref(), Some("voice.ogg"));
    }

    #[tokio::test]
    async fn falls_back_to_filename_extension_for_format() {
        let log = request_log();
        let provider = FakeSttProvider::text("filename fallback", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(TelegramInboundMediaKind::Voice, None, Some("clip.mp3"));

        transcriber
            .transcribe(&media, &cached_media(), b"unrecognized magic")
            .await
            .expect("filename fallback should succeed");
        let request = recorded(&log).expect("provider should receive a request");

        assert_eq!(request.format, AudioFormat::Mp3);
        assert_eq!(request.filename.as_deref(), Some("clip.mp3"));
    }

    #[tokio::test]
    async fn drops_untrusted_filename_before_validation() {
        let log = request_log();
        let provider = FakeSttProvider::text("sanitized", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("../unsafe name.mp3"),
        );

        transcriber
            .transcribe(&media, &cached_media(), b"unrecognized magic")
            .await
            .expect("sanitized filename should succeed");
        let request = recorded(&log).expect("provider should receive a request");

        assert!(request.filename.is_none());
        assert!(request.validate().is_ok());
    }

    #[tokio::test]
    async fn rejects_empty_audio_before_calling_provider() {
        let log = request_log();
        let provider = FakeSttProvider::text("unused", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("voice.ogg"),
        );

        let error = transcriber
            .transcribe(&media, &cached_media(), b"")
            .await
            .expect_err("empty audio must fail");

        assert!(matches!(error, HermesError::Validation(_)));
        assert!(recorded(&log).is_none());
    }

    #[tokio::test]
    async fn normalizes_prefixed_audio_mime_subtypes() {
        for (mime_type, expected) in [
            ("audio/x-wav", AudioFormat::Wav),
            ("audio/vnd.wave", AudioFormat::Wav),
        ] {
            let log = request_log();
            let provider = FakeSttProvider::text("prefixed mime", Arc::clone(&log));
            let transcriber = HermesMediaVoiceTranscriber::new(provider);
            let media = media_ref(TelegramInboundMediaKind::Audio, Some(mime_type), None);

            transcriber
                .transcribe(&media, &cached_media(), b"unrecognized magic")
                .await
                .expect("prefixed MIME should be accepted");
            let request = recorded(&log).expect("provider should receive a request");

            assert_eq!(request.format, expected, "MIME {mime_type}");
        }
    }

    #[tokio::test]
    async fn maps_l16_mime_to_pcm16() {
        let log = request_log();
        let provider = FakeSttProvider::text("l16", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(TelegramInboundMediaKind::Audio, Some("audio/L16"), None);

        transcriber
            .transcribe(&media, &cached_media(), b"unrecognized magic")
            .await
            .expect("L16 MIME should be accepted");
        let request = recorded(&log).expect("provider should receive a request");

        assert_eq!(request.format, AudioFormat::Pcm16);
    }

    #[tokio::test]
    async fn detects_format_from_magic_bytes_without_metadata() {
        for (payload, expected) in [
            (&b"OggS payload"[..], AudioFormat::Ogg),
            (&b"RIFF\x00\x00\x00\x00WAVEfmt "[..], AudioFormat::Wav),
        ] {
            let log = request_log();
            let provider = FakeSttProvider::text("magic", Arc::clone(&log));
            let transcriber = HermesMediaVoiceTranscriber::new(provider);
            let media = media_ref(TelegramInboundMediaKind::Audio, None, None);

            transcriber
                .transcribe(&media, &cached_media(), payload)
                .await
                .expect("magic-byte format should be accepted");
            let request = recorded(&log).expect("provider should receive a request");

            assert_eq!(request.format, expected);
        }
    }

    #[tokio::test]
    async fn voice_notes_fall_back_to_ogg_without_any_hint() {
        let log = request_log();
        let provider = FakeSttProvider::text("fallback", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(TelegramInboundMediaKind::Voice, None, None);

        transcriber
            .transcribe(&media, &cached_media(), b"unrecognized magic")
            .await
            .expect("voice-note fallback should succeed");
        let request = recorded(&log).expect("provider should receive a request");

        assert_eq!(request.format, AudioFormat::Ogg);
    }

    #[tokio::test]
    async fn rejects_invalid_language_before_calling_provider() {
        for language in ["en us", "en\tus"] {
            let log = request_log();
            let provider = FakeSttProvider::text("unused", Arc::clone(&log));
            let transcriber = HermesMediaVoiceTranscriber::new(provider).with_language(language);
            let media = media_ref(
                TelegramInboundMediaKind::Voice,
                Some("audio/ogg"),
                Some("voice.ogg"),
            );

            let error = transcriber
                .transcribe(&media, &cached_media(), b"OggS payload")
                .await
                .expect_err("invalid language must fail");

            assert!(matches!(error, HermesError::Validation(_)));
            assert!(recorded(&log).is_none());
        }
    }

    #[tokio::test]
    async fn rejects_oversized_audio_before_calling_provider() {
        let log = request_log();
        let provider = FakeSttProvider::text("unused", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("voice.ogg"),
        );
        let oversized = vec![0_u8; MAX_AUDIO_BYTES + 1];

        let error = transcriber
            .transcribe(&media, &cached_media(), &oversized)
            .await
            .expect_err("oversized audio must fail");

        assert!(matches!(error, HermesError::Validation(_)));
        assert!(recorded(&log).is_none());
    }

    #[tokio::test]
    async fn rejects_oversized_transcript() {
        let log = request_log();
        let oversized_text = "x".repeat(MAX_TRANSCRIPT_BYTES + 1);
        let provider = FakeSttProvider::text(oversized_text, Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("voice.ogg"),
        );

        let error = transcriber
            .transcribe(&media, &cached_media(), b"OggS payload")
            .await
            .expect_err("oversized transcript must fail");

        assert!(matches!(error, HermesError::Validation(_)));
        assert!(recorded(&log).is_some());
    }

    #[tokio::test]
    async fn propagates_provider_errors() {
        let log = request_log();
        let provider = FakeSttProvider::error("provider unavailable", Arc::clone(&log));
        let transcriber = HermesMediaVoiceTranscriber::new(provider);
        let media = media_ref(
            TelegramInboundMediaKind::Voice,
            Some("audio/ogg"),
            Some("voice.ogg"),
        );

        let error = transcriber
            .transcribe(&media, &cached_media(), b"OggS payload")
            .await
            .expect_err("provider error must propagate");

        assert!(matches!(
            error,
            HermesError::Provider(message) if message == "provider unavailable"
        ));
    }
}
