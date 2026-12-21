//! Internal security, HTTP, digest, and atomic-I/O helpers shared by `hermes-ecosystem` modules.

use std::fs::File;
use std::net::SocketAddr;
use std::path::{Component, Path};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::ssrf::{sanitize_url_for_error, sanitize_url_origin};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::redirect::Policy;
use reqwest::{Client, Response};
use sha2::{Digest, Sha256};
use url::{Host, Url};
use uuid::Uuid;

/// Default outbound HTTP timeout in seconds.
pub(crate) const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 30;

/// Maximum identifier length for skill/plugin slugs.
pub(crate) const MAX_SLUG_LEN: usize = 64;

/// Maximum retry attempts when an exclusive lock file is displaced while waiting.
const MAX_LOCK_RETRIES: usize = 5;

/// Brief pause between retries when a displaced lock path is temporarily a symlink.
const LOCK_SYMLINK_RETRY_DELAY: Duration = Duration::from_millis(25);

/// Atomically write `bytes` to `path` with owner-only `0600` permissions on Unix.
///
/// Refuses symlink targets, ensures parent directories exist with `0700` permissions,
/// creates a uniquely named temporary file directly with `0600` mode (no `0644 -> 0600`
/// umask race), syncs it, and renames it into place.
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    reject_symlink(path)?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        ensure_private_dir(parent)?;
    }

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("state");
    let digest = Sha256::digest(file_name.as_bytes());
    let prefix = hex::encode(&digest[..8]);
    let tmp_name = format!(".{prefix}.tmp.{}", Uuid::new_v4());
    let tmp_path = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(tmp_name),
        _ => Path::new(&tmp_name).to_path_buf(),
    };

    if let Err(err) = write_private_new(&tmp_path, bytes) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(HermesError::Io(err));
    }

    Ok(())
}

/// Refuse `path` if it already exists as a symlink.
pub(crate) fn reject_symlink(path: &Path) -> HermesResult<()> {
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(HermesError::Security(format!(
            "refusing symlink target '{}'",
            path.display()
        )));
    }
    Ok(())
}

enum RegularFileOpen {
    Missing,
    Opened(File, std::fs::Metadata),
}

/// Open `path` read-only with `O_NOFOLLOW | O_NONBLOCK` (on Unix) and verify the
/// opened descriptor itself is a regular file via `File::metadata()`.
///
/// No pre-open `exists()` or `symlink_metadata()` check is performed: a symlink
/// fails atomically at open (`ELOOP` -> [`HermesError::Security`]), a FIFO opens
/// without blocking and fails the descriptor `is_file()` check, and a missing
/// path is reported as [`RegularFileOpen::Missing`].
fn open_regular_file_checked(path: &Path, kind: &str) -> HermesResult<RegularFileOpen> {
    #[cfg(unix)]
    let file = match open_regular_file_readonly(path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(RegularFileOpen::Missing);
        }
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink {kind} '{}'",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    #[cfg(not(unix))]
    let file = {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink {kind} '{}'",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(RegularFileOpen::Missing);
            }
            Err(err) => return Err(err.into()),
        }
        match open_regular_file_readonly(path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(RegularFileOpen::Missing);
            }
            Err(err) => return Err(err.into()),
        }
    };
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {kind} '{}'",
            path.display()
        )));
    }
    if !metadata.file_type().is_file() {
        return Err(HermesError::Validation(format!(
            "{kind} '{}' is not a regular file",
            path.display()
        )));
    }
    Ok(RegularFileOpen::Opened(file, metadata))
}

fn read_opened_file_bounded(
    file: File,
    metadata: &std::fs::Metadata,
    max_bytes: usize,
    kind: &str,
    path: &Path,
) -> HermesResult<Vec<u8>> {
    use std::io::Read;

    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if metadata.len() > max_u64 {
        return Err(HermesError::Security(format!(
            "{kind} '{}' size ({} bytes) exceeds limit ({max_bytes} bytes)",
            path.display(),
            metadata.len()
        )));
    }
    let mut bytes = Vec::new();
    let mut reader = file.take(max_u64.saturating_add(1));
    reader.read_to_end(&mut bytes)?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "{kind} '{}' exceeded limit ({max_bytes} bytes) while reading",
            path.display()
        )));
    }
    Ok(bytes)
}

/// Read a regular file on disk while enforcing a strict upper byte limit (`max_bytes`).
///
/// Opens directly with `O_NOFOLLOW | O_NONBLOCK` on Unix, verifies the opened descriptor
/// is a regular file via `File::metadata()`, checks metadata size prior to reading, and
/// enforces the limit again with [`std::io::Read::take`] to defeat concurrent file growth.
pub(crate) fn read_file_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<Vec<u8>> {
    match open_regular_file_checked(path, kind)? {
        RegularFileOpen::Opened(file, metadata) => {
            read_opened_file_bounded(file, &metadata, max_bytes, kind, path)
        }
        RegularFileOpen::Missing => Err(HermesError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("{kind} '{}' does not exist", path.display()),
        ))),
    }
}

/// Read an optional regular file on disk while enforcing a strict upper byte limit.
///
/// Returns `Ok(None)` only when the direct `O_NOFOLLOW | O_NONBLOCK` open reports
/// `NotFound`; symlinks and non-regular files fail closed.
pub(crate) fn read_optional_file_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<Option<Vec<u8>>> {
    match open_regular_file_checked(path, kind)? {
        RegularFileOpen::Opened(file, metadata) => {
            read_opened_file_bounded(file, &metadata, max_bytes, kind, path).map(Some)
        }
        RegularFileOpen::Missing => Ok(None),
    }
}

/// Read an already-opened descriptor while verifying on the open descriptor itself that
/// it is a regular file and enforcing a strict upper byte limit (`max_bytes`).
pub(crate) fn read_opened_regular_file_bounded(
    file: File,
    max_bytes: usize,
    kind: &str,
    path: &Path,
) -> HermesResult<Vec<u8>> {
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {kind} '{}'",
            path.display()
        )));
    }
    if !metadata.file_type().is_file() {
        return Err(HermesError::Validation(format!(
            "{kind} '{}' is not a regular file",
            path.display()
        )));
    }
    read_opened_file_bounded(file, &metadata, max_bytes, kind, path)
}

/// Open `path` as a directory without following a final-component symlink.
///
/// On Unix the directory is opened directly with `O_NOFOLLOW | O_NONBLOCK` and
/// `File::metadata()?.is_dir()` is verified on the opened descriptor.
pub(crate) fn open_directory_nofollow(path: &Path, kind: &str) -> HermesResult<File> {
    #[cfg(unix)]
    let file = match open_directory_readonly(path) {
        Ok(file) => file,
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink {kind} '{}'",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    #[cfg(not(unix))]
    let file = {
        match std::fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(format!(
                    "refusing symlink {kind} '{}'",
                    path.display()
                )));
            }
            Ok(meta) if !meta.is_dir() => {
                return Err(HermesError::Security(format!(
                    "{kind} '{}' is not a directory",
                    path.display()
                )));
            }
            Ok(_) => {}
            Err(err) => return Err(err.into()),
        }
        match open_directory_readonly(path) {
            Ok(file) => file,
            Err(err) => return Err(err.into()),
        }
    };
    let metadata = file.metadata()?;
    if metadata.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {kind} '{}'",
            path.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(HermesError::Security(format!(
            "{kind} '{}' is not a directory",
            path.display()
        )));
    }
    Ok(file)
}

#[cfg(unix)]
fn open_directory_readonly(path: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_directory_readonly(path: &Path) -> std::io::Result<File> {
    std::fs::File::open(path)
}

#[cfg(unix)]
pub(crate) const fn unix_nofollow_nonblock_flags() -> i32 {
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
        any(target_arch = "x86", target_arch = "x86_64")
    ))]
    const FLAGS: i32 = 0x0002_0000 | 0x0800; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(target_os = "android", target_arch = "riscv64"))]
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

enum LockCheck {
    Matches,
    Displaced,
    Symlink,
}

enum OpenLockOutcome {
    Opened(File),
    RetryDisplaced,
    RetrySymlink,
}

fn symlink_lock_error(lock_path: &Path, kind: &str) -> HermesError {
    HermesError::Security(format!("refusing symlink {kind} '{}'", lock_path.display()))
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
        || std::fs::symlink_metadata(lock_path).is_ok_and(|meta| meta.file_type().is_symlink())
}

#[cfg(not(unix))]
fn is_symlink_open_error(lock_path: &Path, _err: &std::io::Error) -> bool {
    std::fs::symlink_metadata(lock_path).is_ok_and(|meta| meta.file_type().is_symlink())
}

fn open_exclusive_lock_once(
    lock_path: &Path,
    kind: &str,
    allow_symlink_retry: bool,
    allow_not_found_retry: bool,
) -> HermesResult<OpenLockOutcome> {
    match std::fs::symlink_metadata(lock_path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            if allow_symlink_retry {
                return Ok(OpenLockOutcome::RetrySymlink);
            }
            return Err(symlink_lock_error(lock_path, kind));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(HermesError::Security(format!(
                "{kind} '{}' is not a regular file",
                lock_path.display()
            )));
        }
        Ok(_) => {}
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }

    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options
            .mode(0o600)
            .custom_flags(unix_nofollow_nonblock_flags());
    }
    match options.open(lock_path) {
        Ok(file) => Ok(OpenLockOutcome::Opened(file)),
        Err(err) if is_symlink_open_error(lock_path, &err) => {
            if allow_symlink_retry {
                Ok(OpenLockOutcome::RetrySymlink)
            } else {
                Err(symlink_lock_error(lock_path, kind))
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound && allow_not_found_retry => {
            Ok(OpenLockOutcome::RetryDisplaced)
        }
        Err(err) => Err(err.into()),
    }
}

fn check_lock_path(
    lock_path: &Path,
    opened_meta: &std::fs::Metadata,
    kind: &str,
) -> HermesResult<LockCheck> {
    let link_meta = match std::fs::symlink_metadata(lock_path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Ok(LockCheck::Displaced);
        }
        Err(err) => return Err(err.into()),
    };
    if link_meta.file_type().is_symlink() {
        return Ok(LockCheck::Symlink);
    }
    if !link_meta.is_file() {
        return Err(HermesError::Security(format!(
            "{kind} '{}' is not a regular file",
            lock_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if link_meta.dev() != opened_meta.dev() || link_meta.ino() != opened_meta.ino() {
            return Ok(LockCheck::Displaced);
        }
    }
    #[cfg(not(unix))]
    let _ = opened_meta;
    Ok(LockCheck::Matches)
}

/// Acquire an exclusive advisory file lock on `lock_path` without following symlinks.
///
/// Creates parent directories with `0700` permissions, opens `lock_path` with `0600` mode and
/// `O_NOFOLLOW | O_NONBLOCK` on Unix, acquires [`File::lock`], and verifies both before and after
/// acquiring the lock that `lock_path` still refers to a regular file matching the opened
/// descriptor's `dev`/`ino` (on Unix). If the lock file is unlinked, rotated, or swapped to a
/// symlink while waiting, the stale descriptor is dropped and acquisition is retried up to
/// `MAX_LOCK_RETRIES` times before failing closed with [`HermesError::Security`]. A symlink
/// already present on the initial open fails closed immediately without waiting or opening its
/// target.
pub(crate) fn acquire_exclusive_lock(lock_path: &Path, kind: &str) -> HermesResult<File> {
    let mut displaced_after_open = false;
    let mut saw_symlink = false;

    for attempt in 0..=MAX_LOCK_RETRIES {
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            ensure_private_dir(parent)?;
        }
        let has_retries_left = attempt < MAX_LOCK_RETRIES;
        let file = match open_exclusive_lock_once(
            lock_path,
            kind,
            displaced_after_open && has_retries_left,
            has_retries_left,
        )? {
            OpenLockOutcome::Opened(file) => file,
            OpenLockOutcome::RetryDisplaced => {
                displaced_after_open = true;
                saw_symlink = false;
                continue;
            }
            OpenLockOutcome::RetrySymlink => {
                saw_symlink = true;
                std::thread::sleep(LOCK_SYMLINK_RETRY_DELAY);
                continue;
            }
        };

        let opened_meta = file.metadata()?;
        if !opened_meta.is_file() {
            return Err(HermesError::Security(format!(
                "{kind} '{}' is not a regular file",
                lock_path.display()
            )));
        }
        match check_lock_path(lock_path, &opened_meta, kind)? {
            LockCheck::Matches => {}
            LockCheck::Displaced => {
                drop(file);
                displaced_after_open = true;
                saw_symlink = false;
                continue;
            }
            LockCheck::Symlink => {
                drop(file);
                displaced_after_open = true;
                saw_symlink = true;
                if has_retries_left {
                    std::thread::sleep(LOCK_SYMLINK_RETRY_DELAY);
                }
                continue;
            }
        }

        file.lock()?;

        let locked_meta = file.metadata()?;
        if !locked_meta.is_file() {
            return Err(HermesError::Security(format!(
                "{kind} '{}' is not a regular file",
                lock_path.display()
            )));
        }
        match check_lock_path(lock_path, &locked_meta, kind)? {
            LockCheck::Matches => return Ok(file),
            LockCheck::Displaced => {
                drop(file);
                displaced_after_open = true;
                saw_symlink = false;
            }
            LockCheck::Symlink => {
                drop(file);
                displaced_after_open = true;
                saw_symlink = true;
                if has_retries_left {
                    std::thread::sleep(LOCK_SYMLINK_RETRY_DELAY);
                }
            }
        }
    }

    if saw_symlink {
        return Err(symlink_lock_error(lock_path, kind));
    }
    Err(HermesError::Security(format!(
        "{kind} '{}' was displaced while waiting to acquire lock",
        lock_path.display()
    )))
}

#[cfg(unix)]
fn open_regular_file_readonly(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;

    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(unix_nofollow_nonblock_flags())
        .open(path)
}

#[cfg(not(unix))]
fn open_regular_file_readonly(path: &Path) -> std::io::Result<std::fs::File> {
    std::fs::File::open(path)
}

/// Read a UTF-8 regular file on disk while enforcing a strict upper byte limit (`max_bytes`).
pub(crate) fn read_to_string_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &str,
) -> HermesResult<String> {
    let bytes = read_file_bounded(path, max_bytes, kind)?;
    String::from_utf8(bytes).map_err(|err| {
        HermesError::Validation(format!(
            "{kind} '{}' is not valid UTF-8: {err}",
            path.display()
        ))
    })
}

#[cfg(unix)]
fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

/// Maximum concurrent blocking DNS lookups across ecosystem HTTP helpers.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Timeout applied separately to acquiring a DNS lookup slot and awaiting DNS resolution.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Validate `raw_url` against [`SsrfPolicy`] (including DNS resolution) and construct a
/// [`reqwest::Client`] pinned to the validated socket addresses with `redirect::Policy::none()`
/// and `.no_proxy()` so ambient proxy variables cannot bypass DNS pinning.
pub(crate) async fn resolve_and_build_client(
    raw_url: &str,
    allow_private: bool,
    timeout_secs: u64,
) -> HermesResult<(Url, Client)> {
    let (validated_url, pinned_addrs) =
        resolve_and_validate_url_bounded(raw_url.to_owned(), allow_private).await?;

    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy();
    if let Some(Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, &pinned_addrs);
    }
    let client = builder
        .timeout(Duration::from_secs(timeout_secs))
        .user_agent(concat!("hermes-ecosystem/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|err| {
            HermesError::Protocol(format!(
                "HTTP client initialization failed: {}",
                err.without_url()
            ))
        })?;

    Ok((validated_url, client))
}

async fn resolve_and_validate_url_bounded(
    raw_url: String,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let permit = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| HermesError::Timeout("timed out waiting for a DNS lookup slot".to_owned()))?
        .map_err(|err| HermesError::Protocol(format!("DNS lookup semaphore failed: {err}")))?;
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private)
            .map_err(|err| sanitize_url_error(err, &raw_url))
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, handle)
        .await
        .map_err(|_| HermesError::Timeout("DNS lookup timed out".to_owned()))?
        .map_err(|err| HermesError::Protocol(format!("URL resolution task failed: {err}")))?
}

fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    let trimmed = raw_url.trim();
    if !trimmed.is_empty() {
        let parsed = Url::parse(trimmed).ok();
        let replacement = sanitize_url_for_error(trimmed);
        sanitized = sanitized.replace(raw_url, &replacement);
        if trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, "[REDACTED]");
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, "[REDACTED]");
            }
            if !url.username().is_empty() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
                if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                    sanitized = sanitized.replace(password, "[REDACTED]");
                }
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        other => other,
    }
}

/// Reject any 3xx redirect response returned when `redirect::Policy::none()` is active.
pub(crate) fn reject_redirect(response: &Response) -> HermesResult<()> {
    if response.status().is_redirection() {
        return Err(HermesError::Security(format!(
            "HTTP redirect ({}) refused by redirect policy",
            response.status()
        )));
    }
    Ok(())
}

/// Read an HTTP response body while enforcing an upper byte limit (`max_bytes`).
///
/// Fails closed if `Content-Length` or the streamed payload exceeds `max_bytes`.
pub(crate) async fn read_bounded_bytes(
    mut response: Response,
    max_bytes: usize,
) -> HermesResult<Vec<u8>> {
    if let Some(length) = response.content_length()
        && length > max_bytes as u64
    {
        return Err(HermesError::Security(format!(
            "response body size ({length} bytes) exceeds limit ({max_bytes} bytes)"
        )));
    }

    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|err| {
        let detail = Redactor::redact_text(&err.without_url().to_string(), None);
        HermesError::Protocol(format!("failed reading HTTP body: {detail}"))
    })? {
        let next_len = bytes.len().saturating_add(chunk.len());
        if next_len > max_bytes {
            return Err(HermesError::Security(format!(
                "streamed response body exceeded limit ({max_bytes} bytes)"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

/// Outcome of a bounded HTTP GET that may carry an `If-None-Match` validator.
pub(crate) enum ConditionalHttpGet {
    /// A successful response with its bounded body and optional `ETag`.
    Fetched {
        bytes: Vec<u8>,
        etag: Option<String>,
    },
    /// The server confirmed the supplied validator with `304 Not Modified`.
    NotModified,
}

/// Perform a bounded download with explicit HTTPS transport policy and an optional
/// `If-None-Match` validator.
///
/// The request uses the same SSRF validation, DNS pinning, no-redirect policy, and
/// body bound as [`http_get_bounded_with_policy`]. Compression is requested as
/// `identity` so no streaming decoder (notably Brotli) is negotiated. A `304` is
/// returned as [`ConditionalHttpGet::NotModified`] only when a validator was sent;
/// an unconditional `304` remains a protocol failure.
pub(crate) async fn http_get_bounded_conditional_with_policy(
    raw_url: &str,
    allow_private: bool,
    timeout_secs: u64,
    max_bytes: usize,
    require_https: bool,
    if_none_match: Option<&str>,
) -> HermesResult<ConditionalHttpGet> {
    enforce_https_download(raw_url, require_https)?;
    let (url, client) = resolve_and_build_client(raw_url, allow_private, timeout_secs).await?;
    let conditional = if_none_match.filter(|etag| !etag.is_empty());
    let sent_conditional = conditional.is_some();
    let mut request = client
        .get(url)
        .header(reqwest::header::ACCEPT_ENCODING, "identity");
    if let Some(etag) = conditional {
        request = request.header(reqwest::header::IF_NONE_MATCH, etag);
    }
    let response = request.send().await.map_err(|err| {
        let detail = Redactor::redact_text(&err.without_url().to_string(), None);
        HermesError::Protocol(format!("HTTP GET failed: {detail}"))
    })?;
    if response.status() == reqwest::StatusCode::NOT_MODIFIED {
        if sent_conditional {
            return Ok(ConditionalHttpGet::NotModified);
        }
        return Err(HermesError::Protocol(format!(
            "HTTP GET failed with status {}",
            response.status()
        )));
    }
    reject_redirect(&response)?;
    if !response.status().is_success() {
        return Err(HermesError::Protocol(format!(
            "HTTP GET failed with status {}",
            response.status()
        )));
    }
    let etag = response
        .headers()
        .get(reqwest::header::ETAG)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let bytes = read_bounded_bytes(response, max_bytes).await?;
    Ok(ConditionalHttpGet::Fetched { bytes, etag })
}

/// Perform a bounded download with explicit HTTPS transport policy.
pub(crate) async fn http_get_bounded_with_policy(
    raw_url: &str,
    allow_private: bool,
    timeout_secs: u64,
    max_bytes: usize,
    require_https: bool,
) -> HermesResult<Vec<u8>> {
    match http_get_bounded_conditional_with_policy(
        raw_url,
        allow_private,
        timeout_secs,
        max_bytes,
        require_https,
        None,
    )
    .await?
    {
        ConditionalHttpGet::Fetched { bytes, .. } => Ok(bytes),
        ConditionalHttpGet::NotModified => Err(HermesError::Protocol(
            "unconditional HTTP GET unexpectedly returned 304 Not Modified".to_owned(),
        )),
    }
}

/// Enforce `security.require_https_downloads` without forbidding explicit
/// loopback HTTP used by local mirrors and test servers.
pub(crate) fn enforce_https_download(raw_url: &str, required: bool) -> HermesResult<()> {
    if !required {
        return Ok(());
    }
    let parsed = Url::parse(raw_url)
        .map_err(|error| HermesError::Validation(format!("invalid download URL: {error}")))?;
    if parsed.scheme() == "https" {
        return Ok(());
    }
    let loopback = match parsed.host() {
        Some(Host::Domain(domain)) => {
            domain.eq_ignore_ascii_case("localhost")
                || domain
                    .rsplit_once('.')
                    .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case("localhost"))
        }
        Some(Host::Ipv4(address)) => address.is_loopback(),
        Some(Host::Ipv6(address)) => address.is_loopback(),
        None => false,
    };
    if parsed.scheme() == "http" && loopback {
        return Ok(());
    }
    let safe_url = sanitize_url_for_log(&parsed);
    Err(HermesError::Security(format!(
        "refusing non-https url: {safe_url} (security.require_https_downloads is on)"
    )))
}

fn sanitize_url_for_log(url: &Url) -> String {
    Redactor::redact_text(&sanitize_url_origin(url), None)
}

/// Validate a 64-character hex SHA-256 string and return its normalized lowercase representation.
pub(crate) fn normalize_sha256_hex(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 64 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(HermesError::Validation(format!(
            "invalid SHA-256 hex digest (expected 64 hex chars, got {} chars)",
            trimmed.len()
        )));
    }
    Ok(trimmed.to_ascii_lowercase())
}

/// Verify that `bytes` match `expected_hex` using constant-time digest comparison.
///
/// Returns the computed lowercase SHA-256 hex digest on success.
pub(crate) fn verify_sha256_hex(bytes: &[u8], expected_hex: &str) -> HermesResult<String> {
    let expected = normalize_sha256_hex(expected_hex)?;
    let actual = Redactor::sha256_hex(bytes);
    if !Redactor::constant_time_eq(actual.as_bytes(), expected.as_bytes()) {
        return Err(HermesError::Security(format!(
            "SHA-256 digest mismatch: expected {expected}, computed {actual}"
        )));
    }
    Ok(actual)
}

/// Validate a strict slug identifier (`[a-z0-9][a-z0-9_-]{0,63}`).
pub(crate) fn validate_slug(value: &str, kind: &str) -> HermesResult<()> {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_SLUG_LEN {
        return Err(HermesError::Validation(format!(
            "{kind} name '{value}' must be 1..={MAX_SLUG_LEN} ASCII characters"
        )));
    }
    let head_ok = bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit();
    let tail_ok = bytes[1..]
        .iter()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-' || *b == b'_');
    if !head_ok || !tail_ok {
        return Err(HermesError::Validation(format!(
            "invalid {kind} name '{value}': must match [a-z0-9][a-z0-9_-]*"
        )));
    }
    Ok(())
}

/// Validate a relative path string with no traversal, root/prefix, backslashes, or NUL bytes.
pub(crate) fn validate_safe_relative_path(raw: &str, kind: &str) -> HermesResult<()> {
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') {
        return Err(HermesError::Security(format!(
            "invalid {kind} relative path '{raw}'"
        )));
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return Err(HermesError::Security(format!(
            "{kind} path '{raw}' must be relative"
        )));
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(HermesError::Security(format!(
                    "{kind} path '{raw}' contains forbidden path traversal or root component"
                )));
            }
        }
    }
    if !has_normal {
        return Err(HermesError::Security(format!(
            "{kind} path '{raw}' has no file component"
        )));
    }
    Ok(())
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::process::Command;

    use hermes_core::HermesError;
    use tempfile::tempdir;
    use url::Url;

    use super::{open_regular_file_readonly, read_file_bounded, sanitize_url_for_log};

    #[test]
    fn atomic_write_private_accepts_long_file_names_without_temp_leftovers() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("a".repeat(240));

        super::atomic_write_private(&path, b"payload").unwrap();

        assert_eq!(std::fs::read_to_string(&path).unwrap(), "payload");
        let leftovers = std::fs::read_dir(temp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().contains(".tmp."))
            .collect::<Vec<_>>();
        assert!(leftovers.is_empty(), "stray temporary files: {leftovers:?}");
    }

    #[test]
    fn read_file_bounded_refuses_symlinks_and_fifos_without_blocking() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target.txt");
        std::fs::write(&target, b"hello").unwrap();

        let symlink = temp.path().join("link.txt");
        std::os::unix::fs::symlink(&target, &symlink).unwrap();
        assert!(
            open_regular_file_readonly(&symlink).is_err(),
            "O_NOFOLLOW must reject opening a symlink directly"
        );
        assert!(matches!(
            read_file_bounded(&symlink, 1024, "test file"),
            Err(HermesError::Security(_))
        ));

        let fifo = temp.path().join("pipe.fifo");
        let status = Command::new("mkfifo").arg(&fifo).status().unwrap();
        assert!(status.success(), "mkfifo failed");

        // O_NONBLOCK ensures even direct open never blocks waiting for a writer,
        // and metadata proves it is not a regular file.
        if let Ok(file) = open_regular_file_readonly(&fifo) {
            assert!(!file.metadata().unwrap().is_file());
        }
        assert!(matches!(
            read_file_bounded(&fifo, 1024, "test fifo"),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn enforce_https_download_sanitizes_credentials_path_query_and_fragment() {
        let err = super::enforce_https_download(
            "http://user:supersecret@example.com:8080/dl/release.json?token=xyz123#frag",
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("refusing non-https url: http://example.com:8080 ("),
            "{err}"
        );
        for secret in ["supersecret", "user:", "release.json", "xyz123", "frag"] {
            assert!(!err.contains(secret), "{err}");
        }

        let webhook =
            Url::parse("https://hooks.example.com:8443/services/SECRET_PATH?sig=SECRET_SIG#frag")
                .unwrap();
        assert_eq!(
            sanitize_url_for_log(&webhook),
            "https://hooks.example.com:8443"
        );

        let ipv6 = Url::parse("https://[::1]:8080/secret?x=1").unwrap();
        assert_eq!(sanitize_url_for_log(&ipv6), "https://[::1]:8080");

        let file = Url::parse("file:///etc/shadow").unwrap();
        assert_eq!(sanitize_url_for_log(&file), "file:<redacted>");
    }

    #[test]
    fn acquire_exclusive_lock_refuses_symlinks() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("real");
        std::fs::write(&target, b"").unwrap();
        let link = temp.path().join("lock.symlink");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            super::acquire_exclusive_lock(&link, "test lock"),
            Err(HermesError::Security(_))
        ));
        let target_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&target)
            .unwrap();
        assert!(target_file.try_lock().is_ok());

        let missing = temp.path().join("never-created");
        let dangling = temp.path().join("dangling.symlink");
        std::os::unix::fs::symlink(&missing, &dangling).unwrap();
        assert!(matches!(
            super::acquire_exclusive_lock(&dangling, "test lock"),
            Err(HermesError::Security(_))
        ));
        assert!(!missing.exists());
    }

    #[test]
    fn acquire_exclusive_lock_reacquires_after_displacement() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let temp = tempdir().unwrap();
        let lock_path = temp.path().join("displaced.lock");
        let first = super::acquire_exclusive_lock(&lock_path, "test lock").unwrap();
        let first_meta = first.metadata().unwrap();
        let first_id = (first_meta.dev(), first_meta.ino());

        let (ready_tx, ready_rx) = mpsc::channel();
        let wait_path = lock_path.clone();
        let waiter = std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            super::acquire_exclusive_lock(&wait_path, "test lock")
        });

        ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        // Displace the lock file while holding `first` so its inode cannot be reused yet.
        std::fs::remove_file(&lock_path).unwrap();
        std::fs::write(&lock_path, b"fresh").unwrap();
        let replacement_meta = std::fs::symlink_metadata(&lock_path).unwrap();
        let replacement_id = (replacement_meta.dev(), replacement_meta.ino());
        assert_ne!(first_id, replacement_id);

        drop(first);

        let acquired = waiter.join().unwrap().unwrap();
        let acquired_meta = acquired.metadata().unwrap();
        assert_eq!((acquired_meta.dev(), acquired_meta.ino()), replacement_id);
        let probe = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert!(probe.try_lock().is_err());
    }

    #[test]
    fn acquire_exclusive_lock_handles_symlink_swap_while_waiting() {
        use std::os::unix::fs::MetadataExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let temp = tempdir().unwrap();
        let outside = temp.path().join("outside-missing");

        // Swapped to a persistent symlink while waiting: fails closed without creating target.
        let lock_fail = temp.path().join("swap-fail.lock");
        let first = super::acquire_exclusive_lock(&lock_fail, "test lock").unwrap();
        let (ready_tx, ready_rx) = mpsc::channel();
        let wait_path = lock_fail.clone();
        let waiter = std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            super::acquire_exclusive_lock(&wait_path, "test lock")
        });
        ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        std::fs::remove_file(&lock_fail).unwrap();
        std::os::unix::fs::symlink(&outside, &lock_fail).unwrap();
        drop(first);
        let err = waiter.join().unwrap().unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");
        assert!(!outside.exists());

        // Swapped to a symlink while waiting, then replaced by a fresh regular file: succeeds.
        let lock_recover = temp.path().join("swap-recover.lock");
        let first = super::acquire_exclusive_lock(&lock_recover, "test lock").unwrap();
        let (ready_tx, ready_rx) = mpsc::channel();
        let wait_path = lock_recover.clone();
        let waiter = std::thread::spawn(move || {
            ready_tx.send(()).unwrap();
            super::acquire_exclusive_lock(&wait_path, "test lock")
        });
        ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        std::fs::remove_file(&lock_recover).unwrap();
        std::os::unix::fs::symlink(&outside, &lock_recover).unwrap();
        drop(first);
        std::thread::sleep(Duration::from_millis(15));
        std::fs::remove_file(&lock_recover).unwrap();
        std::fs::write(&lock_recover, b"recovered").unwrap();

        let acquired = waiter.join().unwrap().unwrap();
        let acquired_meta = acquired.metadata().unwrap();
        let current_meta = std::fs::symlink_metadata(&lock_recover).unwrap();
        assert!(current_meta.is_file());
        assert_eq!(
            (acquired_meta.dev(), acquired_meta.ino()),
            (current_meta.dev(), current_meta.ino())
        );
        assert!(!outside.exists());
    }

    #[test]
    fn unix_nofollow_nonblock_flags_are_nonzero_and_match_platform() {
        let flags = super::unix_nofollow_nonblock_flags();
        assert_ne!(flags, 0);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert_eq!(flags, 0x0002_0000 | 0x0800);
    }

    #[tokio::test]
    async fn resolve_and_build_client_sanitizes_credentials_and_query() {
        let raw = "https://user:pw_eco_secret@10.0.0.9/pkg.json?token=tok_eco_55#frag";
        let err = super::resolve_and_build_client(raw, false, 5)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_eco_secret"), "{err}");
        assert!(!err.contains("tok_eco_55"), "{err}");
        assert!(!err.contains("user:"), "{err}");
        assert!(!err.contains("frag"), "{err}");
        let synthesized =
            super::sanitize_url_error(HermesError::Security(format!("rejected {raw}")), raw)
                .to_string();
        assert!(synthesized.contains("https://10.0.0.9"), "{synthesized}");
        assert!(!synthesized.contains("pw_eco_secret"), "{synthesized}");
        assert!(!synthesized.contains("tok_eco_55"), "{synthesized}");
    }
}
