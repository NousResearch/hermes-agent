//! SHA-256-verified rollback ledger for versioned `SKILL.md` snapshots.
//!
//! Each skill's revisions are stored under `<root>/<skill_name>/` as
//! content-addressed `<sha256>.blob` files referenced by a bounded `index.json`.
//! All directory and file accesses refuse symlinks and non-regular files, and
//! every read verifies both exact byte length and SHA-256 digest before
//! returning or restoring bytes (upstream `6fbc2d59613`).

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use hermes_core::paths::split_trusted_os_prefix;
use hermes_core::{HermesError, HermesResult, ensure_private_dir, open_regular_nofollow};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;

use crate::frontmatter::is_dangerous_invisible;

/// Maximum length in bytes of a skill identifier accepted by [`SkillLedger`].
pub const MAX_LEDGER_SKILL_NAME_BYTES: usize = 128;

/// Maximum size in bytes of a single stored `SKILL.md` revision blob (512 KiB).
pub const MAX_LEDGER_BLOB_BYTES: usize = 512 * 1024;

/// Maximum number of recorded revisions retained per skill before pruning.
pub const MAX_LEDGER_ENTRIES_PER_SKILL: usize = 32;

/// Maximum size in bytes of a skill's serialized `index.json` file (256 KiB).
const MAX_LEDGER_INDEX_BYTES: usize = 256 * 1024;

/// Maximum number of Unicode scalar values permitted in [`LedgerEntry::note`].
const MAX_LEDGER_NOTE_CHARS: usize = 256;

/// Expected length of a lowercase hexadecimal SHA-256 digest.
const SHA256_HEX_LEN: usize = 64;

/// Filename of the per-skill ordered revision index.
const INDEX_FILE_NAME: &str = "index.json";

/// Filename of the per-skill advisory exclusive lock guarding `record`.
const LOCK_FILE_NAME: &str = ".ledger.lock";

/// Maximum retry attempts when the per-skill lock file is displaced before or during locking.
const MAX_LOCK_RETRIES: usize = 3;

/// Maximum initial buffer capacity reserved before reading a bounded file.
const INITIAL_READ_CAPACITY_CAP: usize = 64 * 1024;

/// Monotonic counter combined with PID and timestamp for unique sibling temps.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One immutable, SHA-256-verified revision recorded for a skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerEntry {
    /// Strictly increasing 1-based revision number within the skill ledger.
    pub revision: u64,
    /// Lowercase 64-character hexadecimal SHA-256 digest of the stored bytes.
    pub sha256: String,
    /// Exact length in bytes of the stored `SKILL.md` payload.
    pub byte_len: usize,
    /// UTC timestamp recorded when this revision was appended.
    #[serde(with = "time::serde::rfc3339")]
    pub recorded_at: OffsetDateTime,
    /// Optional single-line note (at most 256 characters, no control characters).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Content-addressed, SHA-256-verified rollback ledger anchored at a directory.
#[derive(Debug, Clone)]
pub struct SkillLedger {
    root: PathBuf,
}

impl SkillLedger {
    /// Open or initialize a skill rollback ledger rooted at `root`.
    ///
    /// Creates missing directories with owner-only `0700` permissions on Unix
    /// and rejects symlinks or `..` traversal segments.
    pub fn open(root: impl Into<PathBuf>) -> HermesResult<Self> {
        let root = root.into();
        ensure_private_dir(&root)?;
        ensure_existing_real_dir(&root, "ledger root")?;
        Ok(Self { root })
    }

    /// Return the ledger root directory path.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Append a verified snapshot of `content` for `skill_name`.
    ///
    /// If a blob already exists for the computed digest, its on-disk bytes are
    /// re-read and re-verified before reuse; any corrupt or tampered blob is
    /// refused with [`HermesError::Security`]. Oldest entries beyond
    /// [`MAX_LEDGER_ENTRIES_PER_SKILL`] are pruned, and newly unreferenced
    /// blobs are removed only after `index.json` is atomically replaced.
    pub fn record(
        &self,
        skill_name: &str,
        content: &[u8],
        note: Option<&str>,
    ) -> HermesResult<LedgerEntry> {
        validate_skill_name(skill_name)?;
        let note = validate_note(note)?;
        if content.is_empty() {
            return Err(HermesError::Validation(
                "ledger skill content must not be empty".to_owned(),
            ));
        }
        if content.len() > MAX_LEDGER_BLOB_BYTES {
            return Err(HermesError::Validation(format!(
                "ledger skill content exceeds {MAX_LEDGER_BLOB_BYTES}-byte limit"
            )));
        }

        ensure_existing_real_dir(&self.root, "ledger root")?;
        let skill_dir = self.root.join(skill_name);
        ensure_private_dir(&skill_dir)?;
        ensure_existing_real_dir(&skill_dir, "skill ledger directory")?;
        let _lock = acquire_skill_lock(&skill_dir)?;

        let mut entries = load_history_in_dir(&skill_dir)?;
        let sha256 = Redactor::sha256_hex(content);
        validate_sha256_hex(&sha256)?;

        let blob_path = skill_dir.join(blob_file_name(&sha256));
        if let Some(existing) = read_bounded_regular(
            &blob_path,
            MAX_LEDGER_BLOB_BYTES,
            "ledger blob",
            OversizeErrorKind::Security,
        )? {
            let actual = Redactor::sha256_hex(&existing);
            if existing.len() != content.len()
                || !Redactor::constant_time_eq(actual.as_bytes(), sha256.as_bytes())
            {
                return Err(HermesError::Security(format!(
                    "existing ledger blob failed SHA-256 verification for digest {sha256}"
                )));
            }
        } else {
            write_private_atomic(&skill_dir, &blob_path, content)?;
        }

        let revision = match entries.last() {
            None => 1,
            Some(last) => last.revision.checked_add(1).ok_or_else(|| {
                HermesError::Validation("ledger revision counter overflow".to_owned())
            })?,
        };
        let entry = LedgerEntry {
            revision,
            sha256,
            byte_len: content.len(),
            recorded_at: OffsetDateTime::now_utc(),
            note,
        };
        entries.push(entry.clone());

        let evicted = if entries.len() > MAX_LEDGER_ENTRIES_PER_SKILL {
            let drop_count = entries.len() - MAX_LEDGER_ENTRIES_PER_SKILL;
            entries.drain(..drop_count).collect::<Vec<_>>()
        } else {
            Vec::new()
        };

        let index_bytes = serde_json::to_vec_pretty(&entries)?;
        if index_bytes.len() > MAX_LEDGER_INDEX_BYTES {
            return Err(HermesError::Validation(format!(
                "ledger index exceeds {MAX_LEDGER_INDEX_BYTES}-byte limit"
            )));
        }
        write_private_atomic(&skill_dir, &skill_dir.join(INDEX_FILE_NAME), &index_bytes)?;

        if !evicted.is_empty() {
            let retained: HashSet<&str> = entries.iter().map(|item| item.sha256.as_str()).collect();
            for old in &evicted {
                if !retained.contains(old.sha256.as_str()) {
                    remove_regular_if_present(&skill_dir.join(blob_file_name(&old.sha256)));
                }
            }
        }

        Ok(entry)
    }

    /// Return the validated, strictly monotonic revision history for `skill_name`.
    ///
    /// Returns an empty `Vec` when no ledger directory or index exists yet.
    /// Rejects corrupt JSON, duplicate/non-monotonic revisions, invalid digests,
    /// oversized indices, or excess entries with [`HermesError::Validation`].
    pub fn history(&self, skill_name: &str) -> HermesResult<Vec<LedgerEntry>> {
        validate_skill_name(skill_name)?;
        ensure_existing_real_dir(&self.root, "ledger root")?;
        let skill_dir = self.root.join(skill_name);
        match fs::symlink_metadata(&skill_dir) {
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(err.into()),
            Ok(meta) => ensure_meta_is_real_dir(&meta, &skill_dir, "skill ledger directory")?,
        }
        load_history_in_dir(&skill_dir)
    }

    /// Load and verify the exact bytes stored for `(skill_name, revision)`.
    ///
    /// Refuses missing, symlinked, non-regular, oversized, truncated, or
    /// tampered blobs with [`HermesError::Security`].
    pub fn load_revision(&self, skill_name: &str, revision: u64) -> HermesResult<Vec<u8>> {
        self.load_revision_with_entry(skill_name, revision)
            .map(|(_, bytes)| bytes)
    }

    /// Verify `(skill_name, revision)` and atomically restore it to `dest`.
    ///
    /// Verification completes before `dest` or its parent directory is touched.
    /// Refuses `..` traversal, symlink ancestor/parent directories (outside
    /// trusted OS prefixes), and symlink or non-regular destinations with
    /// [`HermesError::Security`].
    pub fn rollback_to_file(
        &self,
        skill_name: &str,
        revision: u64,
        dest: &Path,
    ) -> HermesResult<LedgerEntry> {
        let (entry, bytes) = self.load_revision_with_entry(skill_name, revision)?;
        if dest
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(HermesError::Security(
                "refusing parent-directory traversal in rollback destination".to_owned(),
            ));
        }
        let Some(file_name) = dest.file_name() else {
            return Err(HermesError::Validation(
                "rollback destination must include a file name".to_owned(),
            ));
        };
        let Some(parent) = dest.parent().filter(|path| !path.as_os_str().is_empty()) else {
            return Err(HermesError::Validation(
                "rollback destination must have a parent directory".to_owned(),
            ));
        };
        let safe_parent = ensure_existing_real_dir_tree(parent, "rollback destination parent")?;
        let safe_dest = safe_parent.join(file_name);
        ensure_writable_regular_or_absent(&safe_dest, "rollback destination")?;
        write_private_atomic(&safe_parent, &safe_dest, &bytes)?;
        Ok(entry)
    }

    fn load_revision_with_entry(
        &self,
        skill_name: &str,
        revision: u64,
    ) -> HermesResult<(LedgerEntry, Vec<u8>)> {
        let entries = self.history(skill_name)?;
        let entry = entries
            .into_iter()
            .find(|item| item.revision == revision)
            .ok_or_else(|| {
                HermesError::NotFound(format!(
                    "ledger revision {revision} not found for skill '{skill_name}'"
                ))
            })?;
        validate_sha256_hex(&entry.sha256)?;
        let blob_path = self
            .root
            .join(skill_name)
            .join(blob_file_name(&entry.sha256));
        let Some(bytes) = read_bounded_regular(
            &blob_path,
            MAX_LEDGER_BLOB_BYTES,
            "ledger blob",
            OversizeErrorKind::Security,
        )?
        else {
            return Err(HermesError::Security(format!(
                "ledger blob missing for skill '{skill_name}' revision {revision}"
            )));
        };
        let actual = Redactor::sha256_hex(&bytes);
        if bytes.len() != entry.byte_len
            || !Redactor::constant_time_eq(actual.as_bytes(), entry.sha256.as_bytes())
        {
            return Err(HermesError::Security(format!(
                "ledger blob failed SHA-256 verification for skill '{skill_name}' revision {revision}"
            )));
        }
        Ok((entry, bytes))
    }
}

/// Error class used when a bounded file exceeds its byte limit.
#[derive(Clone, Copy)]
pub(crate) enum OversizeErrorKind {
    /// Treat oversized input as a schema/input validation failure.
    Validation,
    /// Treat oversized input as a security/integrity violation.
    Security,
}

/// Verify `path` exists as a real (non-symlink) directory.
pub(crate) fn ensure_existing_real_dir(path: &Path, label: &str) -> HermesResult<()> {
    let meta = fs::symlink_metadata(path)?;
    ensure_meta_is_real_dir(&meta, path, label)
}

/// Verify every untrusted component of `dir` exists as a real (non-symlink)
/// directory without creating directories or mutating permissions.
///
/// Preserves canonicalized OS-level prefixes returned by
/// [`split_trusted_os_prefix`] (such as macOS `/var` -> `/private/var` and
/// `/tmp` -> `/private/tmp`).
fn ensure_existing_real_dir_tree(dir: &Path, label: &str) -> HermesResult<PathBuf> {
    if dir.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} path must not be empty"
        )));
    }
    let (anchor, tail) = split_trusted_os_prefix(dir);
    let mut current = anchor;
    let mut saw_normal = false;
    for component in tail.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(Component::RootDir.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(HermesError::Security(format!(
                    "refusing parent-directory traversal in {label}: {}",
                    dir.display()
                )));
            }
            Component::Normal(part) => {
                saw_normal = true;
                current.push(part);
                ensure_existing_real_dir(&current, label)?;
            }
        }
    }
    if !saw_normal {
        ensure_existing_real_dir(&current, label)?;
    }
    Ok(current)
}

fn ensure_meta_is_real_dir(meta: &fs::Metadata, path: &Path, label: &str) -> HermesResult<()> {
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    if !meta.is_dir() {
        return Err(HermesError::Security(format!(
            "refusing non-directory {label}: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Read at most `max_bytes` from a regular non-symlink file via `O_NOFOLLOW | O_NONBLOCK`.
///
/// Returns `Ok(None)` when `path` does not exist.
pub(crate) fn read_bounded_regular(
    path: &Path,
    max_bytes: usize,
    label: &str,
    oversize: OversizeErrorKind,
) -> HermesResult<Option<Vec<u8>>> {
    let Some((file, meta)) = open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    let make_oversize = || {
        let message = format!("{label} exceeds {max_bytes}-byte limit");
        match oversize {
            OversizeErrorKind::Validation => HermesError::Validation(message),
            OversizeErrorKind::Security => HermesError::Security(message),
        }
    };
    if meta.len() > max_bytes as u64 {
        return Err(make_oversize());
    }
    let capacity = usize::try_from(meta.len())
        .unwrap_or(max_bytes)
        .min(max_bytes)
        .min(INITIAL_READ_CAPACITY_CAP);
    let mut bytes = Vec::with_capacity(capacity);
    file.take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(make_oversize());
    }
    Ok(Some(bytes))
}

fn validate_skill_name(skill_name: &str) -> HermesResult<()> {
    let bytes = skill_name.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_LEDGER_SKILL_NAME_BYTES {
        return Err(HermesError::Validation(format!(
            "skill name length must be 1..={MAX_LEDGER_SKILL_NAME_BYTES} bytes"
        )));
    }
    if matches!(skill_name, "." | "..") {
        return Err(HermesError::Validation(
            "skill name must not be '.' or '..'".to_owned(),
        ));
    }
    if skill_name.ends_with('.') {
        return Err(HermesError::Validation(
            "skill name must not end with '.'".to_owned(),
        ));
    }
    if !bytes[0].is_ascii_alphanumeric()
        || !bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(HermesError::Validation(
            "skill name must start with ASCII alphanumeric and contain only [a-zA-Z0-9._-]"
                .to_owned(),
        ));
    }
    Ok(())
}

fn validate_sha256_hex(digest: &str) -> HermesResult<()> {
    if digest.len() == SHA256_HEX_LEN
        && digest
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        Ok(())
    } else {
        Err(HermesError::Validation(
            "ledger digest must be 64 lowercase hexadecimal characters".to_owned(),
        ))
    }
}

fn validate_note(note: Option<&str>) -> HermesResult<Option<String>> {
    let Some(text) = note else {
        return Ok(None);
    };
    if text.chars().count() > MAX_LEDGER_NOTE_CHARS {
        return Err(HermesError::Validation(format!(
            "ledger note exceeds {MAX_LEDGER_NOTE_CHARS}-character limit"
        )));
    }
    if text
        .chars()
        .any(|ch| ch.is_control() || is_dangerous_invisible(ch))
    {
        return Err(HermesError::Validation(
            "ledger note must not contain control or invisible formatting characters".to_owned(),
        ));
    }
    Ok(Some(text.to_owned()))
}

fn blob_file_name(sha256: &str) -> String {
    format!("{sha256}.blob")
}

fn load_history_in_dir(skill_dir: &Path) -> HermesResult<Vec<LedgerEntry>> {
    let index_path = skill_dir.join(INDEX_FILE_NAME);
    let Some(bytes) = read_bounded_regular(
        &index_path,
        MAX_LEDGER_INDEX_BYTES,
        "ledger index",
        OversizeErrorKind::Validation,
    )?
    else {
        return Ok(Vec::new());
    };
    let entries: Vec<LedgerEntry> = serde_json::from_slice(&bytes)
        .map_err(|err| HermesError::Validation(format!("corrupt ledger index: {err}")))?;
    if entries.len() > MAX_LEDGER_ENTRIES_PER_SKILL {
        return Err(HermesError::Validation(format!(
            "ledger index exceeds maximum of {MAX_LEDGER_ENTRIES_PER_SKILL} entries"
        )));
    }
    let mut prev_revision = 0_u64;
    for entry in &entries {
        if entry.revision <= prev_revision {
            return Err(HermesError::Validation(
                "ledger index revisions must be strictly monotonic and non-zero".to_owned(),
            ));
        }
        validate_sha256_hex(&entry.sha256)?;
        if entry.byte_len == 0 || entry.byte_len > MAX_LEDGER_BLOB_BYTES {
            return Err(HermesError::Validation(
                "ledger index entry byte_len is out of range".to_owned(),
            ));
        }
        validate_note(entry.note.as_deref())?;
        prev_revision = entry.revision;
    }
    Ok(entries)
}

fn ensure_writable_regular_or_absent(path: &Path, label: &str) -> HermesResult<()> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(HermesError::Security(format!(
                    "refusing symlink {label}: {}",
                    path.display()
                )))
            } else if !meta.is_file() {
                Err(HermesError::Security(format!(
                    "refusing non-regular {label}: {}",
                    path.display()
                )))
            } else {
                Ok(())
            }
        }
    }
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    const fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

enum LockIdentity {
    Matches,
    Displaced,
}

fn acquire_skill_lock(skill_dir: &Path) -> HermesResult<fs::File> {
    let lock_path = skill_dir.join(LOCK_FILE_NAME);
    for attempt in 0..=MAX_LOCK_RETRIES {
        if attempt > 0 {
            ensure_private_dir(skill_dir)?;
            ensure_existing_real_dir(skill_dir, "skill ledger directory")?;
        }
        let Some(file) = open_lock_file_once(&lock_path)? else {
            continue;
        };
        let opened_meta = file.metadata()?;
        ensure_lock_meta_regular(&lock_path, &opened_meta)?;
        if matches!(
            verify_lock_identity(&lock_path, &opened_meta)?,
            LockIdentity::Displaced
        ) {
            continue;
        }
        file.lock()?;
        let locked_meta = file.metadata()?;
        ensure_lock_meta_regular(&lock_path, &locked_meta)?;
        if matches!(
            verify_lock_identity(&lock_path, &locked_meta)?,
            LockIdentity::Matches
        ) {
            return Ok(file);
        }
    }
    Err(HermesError::Security(format!(
        "skill ledger lock '{}' was displaced while waiting to acquire lock",
        lock_path.display()
    )))
}

fn open_lock_file_once(lock_path: &Path) -> HermesResult<Option<fs::File>> {
    match fs::symlink_metadata(lock_path) {
        Ok(meta) => ensure_lock_meta_regular(lock_path, &meta)?,
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        opts.mode(0o600)
            .custom_flags(unix_nofollow_nonblock_flags());
    }
    match opts.open(lock_path) {
        Ok(file) => Ok(Some(file)),
        Err(err) if is_symlink_open_error(lock_path, &err) => Err(HermesError::Security(format!(
            "refusing symlink skill ledger lock: {}",
            lock_path.display()
        ))),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

fn ensure_lock_meta_regular(lock_path: &Path, meta: &fs::Metadata) -> HermesResult<()> {
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink skill ledger lock: {}",
            lock_path.display()
        )));
    }
    if !meta.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular skill ledger lock: {}",
            lock_path.display()
        )));
    }
    Ok(())
}

fn verify_lock_identity(
    lock_path: &Path,
    opened_meta: &fs::Metadata,
) -> HermesResult<LockIdentity> {
    let link_meta = match fs::symlink_metadata(lock_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(LockIdentity::Displaced),
        Err(err) => return Err(err.into()),
    };
    ensure_lock_meta_regular(lock_path, &link_meta)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if link_meta.dev() != opened_meta.dev() || link_meta.ino() != opened_meta.ino() {
            return Ok(LockIdentity::Displaced);
        }
    }
    #[cfg(not(unix))]
    let _ = opened_meta;
    Ok(LockIdentity::Matches)
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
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
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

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
    const FLAGS: i32 = 0x8000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "riscv32",
            target_arch = "riscv64",
            target_arch = "s390x",
            target_arch = "loongarch64",
        )
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const FLAGS: i32 = 0x0002_0000 | 0x0080; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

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
    compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

    FLAGS
}

#[cfg(unix)]
fn is_nofollow_errno(code: Option<i32>) -> bool {
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "dragonfly",
        target_os = "openbsd",
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(target_os = "freebsd")]
    const CODES: &[i32] = &[62, 31]; // ELOOP, EMLINK

    #[cfg(target_os = "netbsd")]
    const CODES: &[i32] = &[62, 79]; // ELOOP, EFTYPE

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const CODES: &[i32] = &[90]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const CODES: &[i32] = &[62]; // ELOOP

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    const CODES: &[i32] = &[40]; // ELOOP

    code.is_some_and(|raw| CODES.contains(&raw))
}

#[cfg(unix)]
fn is_symlink_open_error(lock_path: &Path, err: &std::io::Error) -> bool {
    is_nofollow_errno(err.raw_os_error())
        || fs::symlink_metadata(lock_path).is_ok_and(|meta| meta.file_type().is_symlink())
}

#[cfg(not(unix))]
fn is_symlink_open_error(lock_path: &Path, _err: &std::io::Error) -> bool {
    fs::symlink_metadata(lock_path).is_ok_and(|meta| meta.file_type().is_symlink())
}

fn write_private_atomic(dir: &Path, dest: &Path, bytes: &[u8]) -> HermesResult<()> {
    let _ = ensure_existing_real_dir_tree(dir, "target directory")?;
    ensure_writable_regular_or_absent(dest, "write target")?;

    let (tmp_path, mut file) = create_unique_private_temp(dir)?;
    let mut guard = TempFileGuard::new(tmp_path.clone());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        file.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    file.write_all(bytes)?;
    file.sync_all()?;
    drop(file);
    let _ = ensure_existing_real_dir_tree(dir, "target directory")?;
    ensure_writable_regular_or_absent(dest, "write target")?;
    fs::rename(&tmp_path, dest)?;
    guard.disarm();
    Ok(())
}

fn create_unique_private_temp(dir: &Path) -> HermesResult<(PathBuf, fs::File)> {
    let pid = std::process::id();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0_u128, |duration| duration.as_nanos());
    for _ in 0..16 {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".ledger-tmp-{pid}-{nanos}-{seq}"));
        let mut opts = OpenOptions::new();
        // `create_new` (`O_CREAT | O_EXCL`) refuses to follow a trailing symlink.
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;

            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    Err(HermesError::Io(std::io::Error::new(
        ErrorKind::AlreadyExists,
        "failed to allocate unique temporary file in ledger directory",
    )))
}

fn remove_regular_if_present(path: &Path) {
    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_file()
    {
        let _ = fs::remove_file(path);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn record_history_and_load_round_trip() {
        let dir = tempdir().unwrap();
        let ledger = SkillLedger::open(dir.path().join("ledger")).unwrap();
        assert_eq!(ledger.history("deploy").unwrap().len(), 0);

        let e1 = ledger.record("deploy", b"v1", Some("initial")).unwrap();
        let e2 = ledger.record("deploy", b"v2-body", None).unwrap();
        assert_eq!(e1.revision, 1);
        assert_eq!(e1.byte_len, 2);
        assert_eq!(e1.note.as_deref(), Some("initial"));
        assert_eq!(e2.revision, 2);
        assert_eq!(ledger.history("deploy").unwrap(), vec![e1, e2]);
        assert_eq!(ledger.load_revision("deploy", 1).unwrap(), b"v1");
        assert_eq!(ledger.load_revision("deploy", 2).unwrap(), b"v2-body");
        assert!(matches!(
            ledger.load_revision("deploy", 99),
            Err(HermesError::NotFound(_))
        ));
    }

    #[test]
    fn pruning_removes_unreferenced_blobs_and_keeps_deduplicated_blobs() {
        let dir = tempdir().unwrap();
        let ledger = SkillLedger::open(dir.path().join("ledger")).unwrap();
        let shared = b"shared-payload";
        let shared_digest = Redactor::sha256_hex(shared);
        let unique_first = b"unique-first-payload";
        let unique_first_digest = Redactor::sha256_hex(unique_first);

        ledger.record("demo", unique_first, None).unwrap();
        ledger.record("demo", shared, None).unwrap();
        for index in 0..MAX_LEDGER_ENTRIES_PER_SKILL {
            let payload = format!("rev-{index}");
            ledger.record("demo", payload.as_bytes(), None).unwrap();
        }
        // Re-record shared before its last surviving copy is pushed out.
        let kept_shared = ledger.record("demo", shared, None).unwrap();
        let history = ledger.history("demo").unwrap();
        assert_eq!(history.len(), MAX_LEDGER_ENTRIES_PER_SKILL);
        assert_eq!(history[0].revision, 4);
        assert_eq!(history.last().unwrap().revision, kept_shared.revision);

        let skill_dir = ledger.root().join("demo");
        assert!(
            !skill_dir
                .join(format!("{unique_first_digest}.blob"))
                .exists()
        );
        assert!(skill_dir.join(format!("{shared_digest}.blob")).is_file());
        assert_eq!(
            ledger.load_revision("demo", kept_shared.revision).unwrap(),
            shared
        );

        // Record again with a deduplicated blob that survives eviction directly.
        let ledger2 = SkillLedger::open(dir.path().join("ledger2")).unwrap();
        let repeated = b"still-referenced";
        let repeated_digest = Redactor::sha256_hex(repeated);
        ledger2.record("dup", repeated, None).unwrap();
        ledger2.record("dup", repeated, None).unwrap();
        for index in 0..(MAX_LEDGER_ENTRIES_PER_SKILL - 1) {
            let payload = format!("step-{index}");
            ledger2.record("dup", payload.as_bytes(), None).unwrap();
        }
        assert_eq!(ledger2.history("dup").unwrap()[0].revision, 2);
        assert!(
            ledger2
                .root()
                .join("dup")
                .join(format!("{repeated_digest}.blob"))
                .is_file()
        );
        assert_eq!(ledger2.load_revision("dup", 2).unwrap(), repeated);
    }

    #[test]
    fn tampered_truncated_and_missing_blobs_fail_closed_without_touching_dest() {
        let dir = tempdir().unwrap();
        let ledger = SkillLedger::open(dir.path().join("ledger")).unwrap();
        let entry = ledger.record("ops", b"trusted-content", None).unwrap();
        let blob_path = ledger
            .root()
            .join("ops")
            .join(format!("{}.blob", entry.sha256));
        let dest = dir.path().join("SKILL.md");
        fs::write(&dest, b"live-content").unwrap();

        // Same-length tamper.
        fs::write(&blob_path, b"corrupt-content").unwrap();
        assert!(matches!(
            ledger.load_revision("ops", 1),
            Err(HermesError::Security(_))
        ));
        assert!(matches!(
            ledger.rollback_to_file("ops", 1, &dest),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&dest).unwrap(), b"live-content");
        // Recording the original content against a corrupt existing blob must also fail.
        assert!(matches!(
            ledger.record("ops", b"trusted-content", None),
            Err(HermesError::Security(_))
        ));

        // Truncated blob.
        fs::write(&blob_path, b"trust").unwrap();
        assert!(matches!(
            ledger.load_revision("ops", 1),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&dest).unwrap(), b"live-content");

        // Missing blob.
        fs::remove_file(&blob_path).unwrap();
        assert!(matches!(
            ledger.load_revision("ops", 1),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&dest).unwrap(), b"live-content");
    }

    #[test]
    fn rollback_restores_verified_bytes_and_rejects_invalid_inputs() {
        let dir = tempdir().unwrap();
        let ledger = SkillLedger::open(dir.path().join("ledger")).unwrap();
        let e1 = ledger.record("ops", b"version-one", None).unwrap();
        ledger.record("ops", b"version-two", None).unwrap();
        let dest = dir.path().join("SKILL.md");
        fs::write(&dest, b"version-two").unwrap();

        let restored = ledger.rollback_to_file("ops", 1, &dest).unwrap();
        assert_eq!(restored, e1);
        assert_eq!(fs::read(&dest).unwrap(), b"version-one");

        for bad_name in [
            "", ".", "..", "../etc", "a/b", "a\\b", "-lead", ".lead", "trail.", "a.", "a\0b",
        ] {
            assert!(matches!(
                ledger.record(bad_name, b"x", None),
                Err(HermesError::Validation(_))
            ));
        }
        assert!(ledger.record("skill.v1", b"ok", None).is_ok());
        assert!(matches!(
            ledger.record("ops", b"", None),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            ledger.record("ops", &vec![b'a'; MAX_LEDGER_BLOB_BYTES + 1], None),
            Err(HermesError::Validation(_))
        ));
        for bad_note in ["line\nbreak", "bidi\u{202e}note", "zw\u{200b}note"] {
            assert!(matches!(
                ledger.record("ops", b"x", Some(bad_note)),
                Err(HermesError::Validation(_))
            ));
        }
        assert!(matches!(
            ledger.record("ops", b"x", Some(&"a".repeat(257))),
            Err(HermesError::Validation(_))
        ));

        // Corrupt index.json fails closed.
        let index_path = ledger.root().join("ops").join("index.json");
        fs::write(&index_path, b"{not-json").unwrap();
        assert!(matches!(
            ledger.history("ops"),
            Err(HermesError::Validation(_))
        ));
        // Duplicate/non-monotonic revisions fail closed.
        let dup_index = serde_json::json!([
            {"revision": 2, "sha256": e1.sha256, "byte_len": e1.byte_len, "recorded_at": e1.recorded_at},
            {"revision": 2, "sha256": e1.sha256, "byte_len": e1.byte_len, "recorded_at": e1.recorded_at}
        ]);
        fs::write(&index_path, serde_json::to_vec(&dup_index).unwrap()).unwrap();
        assert!(matches!(
            ledger.history("ops"),
            Err(HermesError::Validation(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_in_root_blob_and_dest_are_refused() {
        use std::os::unix::fs::symlink;

        let dir = tempdir().unwrap();
        let outside = dir.path().join("outside");
        fs::create_dir(&outside).unwrap();
        let root_link = dir.path().join("ledger-link");
        symlink(&outside, &root_link).unwrap();
        assert!(matches!(
            SkillLedger::open(&root_link),
            Err(HermesError::Security(_))
        ));

        let ledger = SkillLedger::open(dir.path().join("ledger")).unwrap();
        let entry = ledger.record("ops", b"good", None).unwrap();
        let blob_path = ledger
            .root()
            .join("ops")
            .join(format!("{}.blob", entry.sha256));
        let moved = dir.path().join("real.blob");
        fs::rename(&blob_path, &moved).unwrap();
        symlink(&moved, &blob_path).unwrap();
        assert!(matches!(
            ledger.load_revision("ops", 1),
            Err(HermesError::Security(_))
        ));
        fs::remove_file(&blob_path).unwrap();
        fs::rename(&moved, &blob_path).unwrap();

        let target = dir.path().join("victim.txt");
        fs::write(&target, b"untouched").unwrap();
        let dest_link = dir.path().join("SKILL.md");
        symlink(&target, &dest_link).unwrap();
        assert!(matches!(
            ledger.rollback_to_file("ops", 1, &dest_link),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&target).unwrap(), b"untouched");

        let parent_link = dir.path().join("parent-link");
        symlink(&outside, &parent_link).unwrap();
        assert!(matches!(
            ledger.rollback_to_file("ops", 1, &parent_link.join("SKILL.md")),
            Err(HermesError::Security(_))
        ));

        // Ancestor symlink above the direct parent must also be refused.
        let outside_sub = outside.join("sub");
        fs::create_dir(&outside_sub).unwrap();
        let ancestor_dest = parent_link.join("sub").join("SKILL.md");
        assert!(matches!(
            ledger.rollback_to_file("ops", 1, &ancestor_dest),
            Err(HermesError::Security(_))
        ));
        assert!(!outside_sub.join("SKILL.md").exists());

        // Existing parent permissions are preserved when rolling back cleanly.
        let real_parent = dir.path().join("real-parent");
        fs::create_dir(&real_parent).unwrap();
        {
            use std::os::unix::fs::PermissionsExt;

            fs::set_permissions(&real_parent, fs::Permissions::from_mode(0o755)).unwrap();
            let clean_dest = real_parent.join("SKILL.md");
            ledger.rollback_to_file("ops", 1, &clean_dest).unwrap();
            let mode = fs::symlink_metadata(&real_parent)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o755);
        }

        // Symlink .ledger.lock (existing target and dangling) must be refused.
        let lock_path = ledger.root().join("ops").join(LOCK_FILE_NAME);
        if lock_path.exists() {
            fs::remove_file(&lock_path).unwrap();
        }
        symlink(&target, &lock_path).unwrap();
        assert!(matches!(
            ledger.record("ops", b"blocked", None),
            Err(HermesError::Security(_))
        ));
        assert_eq!(fs::read(&target).unwrap(), b"untouched");

        fs::remove_file(&lock_path).unwrap();
        let dangling_target = dir.path().join("must-not-exist");
        symlink(&dangling_target, &lock_path).unwrap();
        assert!(matches!(
            ledger.record("ops", b"blocked-dangling", None),
            Err(HermesError::Security(_))
        ));
        assert!(!dangling_target.exists());
    }

    #[test]
    fn concurrent_records_preserve_all_revisions_and_survive_pruning() {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Barrier};

        let dir = tempdir().unwrap();
        let ledger = Arc::new(SkillLedger::open(dir.path().join("ledger")).unwrap());

        let run_batch = |skill: &'static str, threads: usize, per_thread: usize| {
            let barrier = Arc::new(Barrier::new(threads));
            let mut handles = Vec::with_capacity(threads);
            for tid in 0..threads {
                let ledger = Arc::clone(&ledger);
                let barrier = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    let mut recorded = Vec::with_capacity(per_thread);
                    barrier.wait();
                    for idx in 0..per_thread {
                        let payload = format!("{skill}-t{tid}-i{idx}").into_bytes();
                        let entry = ledger.record(skill, &payload, None).unwrap();
                        recorded.push((entry.revision, payload));
                    }
                    recorded
                }));
            }
            let mut by_rev = BTreeMap::new();
            for handle in handles {
                for (rev, payload) in handle.join().unwrap() {
                    assert!(by_rev.insert(rev, payload).is_none());
                }
            }
            by_rev
        };

        let expected = run_batch("concurrent", 4, 5);
        assert_eq!(expected.len(), 20);
        let history = ledger.history("concurrent").unwrap();
        assert_eq!(history.len(), 20);
        for (idx, entry) in history.iter().enumerate() {
            let rev = (idx as u64) + 1;
            assert_eq!(entry.revision, rev);
            assert_eq!(
                ledger.load_revision("concurrent", rev).unwrap(),
                expected[&rev]
            );
        }

        let pruned_expected = run_batch("concurrent-prune", 4, 10);
        assert_eq!(pruned_expected.len(), 40);
        let pruned_history = ledger.history("concurrent-prune").unwrap();
        assert_eq!(pruned_history.len(), MAX_LEDGER_ENTRIES_PER_SKILL);
        let first_rev = (40 - MAX_LEDGER_ENTRIES_PER_SKILL) as u64 + 1;
        for (idx, entry) in pruned_history.iter().enumerate() {
            let rev = first_rev + (idx as u64);
            assert_eq!(entry.revision, rev);
            assert_eq!(
                ledger.load_revision("concurrent-prune", rev).unwrap(),
                pruned_expected[&rev]
            );
        }
    }

    #[test]
    fn temp_file_guard_removes_file_on_drop_and_unwind_unless_disarmed() {
        let dir = tempdir().unwrap();
        let dropped = dir.path().join("dropped.tmp");
        fs::write(&dropped, b"tmp").unwrap();
        {
            let _guard = TempFileGuard::new(dropped.clone());
        }
        assert!(!dropped.exists());

        let unwound = dir.path().join("unwound.tmp");
        fs::write(&unwound, b"tmp").unwrap();
        let unwound_clone = unwound.clone();
        let _ = std::panic::catch_unwind(move || {
            let _guard = TempFileGuard::new(unwound_clone);
            panic!("intentional unwind");
        });
        assert!(!unwound.exists());

        let kept = dir.path().join("kept.tmp");
        fs::write(&kept, b"tmp").unwrap();
        {
            let mut guard = TempFileGuard::new(kept.clone());
            guard.disarm();
        }
        assert!(kept.is_file());
    }
}
