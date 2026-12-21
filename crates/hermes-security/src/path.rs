#![forbid(unsafe_code)]

//! Workspace path confinement.
//!
//! [`PathPolicy`] pins a canonical workspace root (and, on Unix, an open
//! `O_RDONLY | O_DIRECTORY | O_CLOEXEC` directory descriptor for it) and
//! resolves every read or write target inside it.
//!
//! Prefer the descriptor-relative helpers ([`PathPolicy::open_read`],
//! [`PathPolicy::open_read_resolved`], [`PathPolicy::write_atomic`],
//! [`PathPolicy::write_atomic_with_status`], [`PathPolicy::update_file_atomic`],
//! and [`PathPolicy::walk_files_read`]) whenever opening or mutating files: on
//! Unix they traverse every component via `openat(..., O_NOFOLLOW)` anchored to
//! the pinned root descriptor, eliminating check-to-open symlink TOCTOU races
//! and refusing non-regular files (such as FIFOs) without blocking.

use std::ffi::OsStr;
#[cfg(unix)]
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Write};
use std::ops::ControlFlow;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(unix)]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::sync::Arc;

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
use rustix::fs::linkat;
#[cfg(unix)]
use rustix::fs::{
    AtFlags, CWD, Dir, FileType as RustixFileType, Mode, OFlags, fchmod, fstat, fsync, mkdirat,
    openat, renameat, statat, unlinkat,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use rustix::fs::{RenameFlags, renameat_with};
#[cfg(unix)]
use rustix::io::Errno;

use hermes_core::{HermesError, HermesResult};

use crate::SecurityViolation;

/// Maximum directory nesting depth visited by [`PathPolicy::walk_files_read`].
const MAX_WALK_DEPTH: usize = 256;

/// Maximum number of entries accepted from one directory during a walk.
const MAX_WALK_DIR_ENTRIES: usize = 65_536;

/// Maximum cumulative number of entries accepted during one walk.
const MAX_WALK_TOTAL_ENTRIES: usize = 262_144;

/// Maximum number of path components accepted for one confined path.
#[cfg(unix)]
const MAX_PATH_COMPONENTS: usize = 256;

/// Maximum attempts when creating a unique sibling temporary file.
const TEMP_FILE_MAX_ATTEMPTS: usize = 16;

/// Default input-size limit for [`PathPolicy::update_file_atomic`].
const UPDATE_FILE_DEFAULT_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum retries for a concurrent `openat`/`mkdirat` race on one component.
#[cfg(unix)]
const MKDIR_RACE_MAX_ATTEMPTS: usize = 4;

/// Process-local monotonic counter disambiguating atomic-write temp files.
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result metadata produced by [`PathPolicy::write_atomic_with_status`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOutcome {
    /// Resolved path of the written file anchored under [`PathPolicy::root`].
    pub path: PathBuf,
    /// `true` when the target file did not exist prior to the atomic rename.
    pub created: bool,
}

/// Metadata for one directory entry inspected without following symbolic links.
#[cfg(unix)]
#[derive(Debug)]
pub struct PinnedDirEntry {
    name: OsString,
    is_regular_file: bool,
    is_dir: bool,
    byte_len: u64,
    modified: SystemTime,
}

#[cfg(unix)]
impl PinnedDirEntry {
    /// Return the entry's file name within its pinned parent directory.
    #[must_use]
    pub fn name(&self) -> &OsStr {
        &self.name
    }

    /// Report whether no-follow metadata identifies a regular file.
    ///
    /// Symbolic links always report `false`, even when their target is a
    /// regular file.
    #[must_use]
    pub fn is_regular_file(&self) -> bool {
        self.is_regular_file
    }

    /// Report whether no-follow metadata identifies a directory.
    ///
    /// Symbolic links always report `false`, even when their target is a
    /// directory.
    #[must_use]
    pub fn is_dir(&self) -> bool {
        self.is_dir
    }

    /// Return the entry size captured by the no-follow metadata lookup.
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }

    /// Return the entry modification time, clamped to the Unix epoch if necessary.
    #[must_use]
    pub fn modified(&self) -> SystemTime {
        self.modified
    }
}

/// Filesystem sandbox confining reads and writes to one canonical root directory.
#[derive(Debug, Clone)]
pub struct PathPolicy {
    root: PathBuf,
    #[cfg(unix)]
    root_dir: Arc<OwnedFd>,
}

/// Open directory stack anchored beneath [`PathPolicy::root_dir`].
#[cfg(unix)]
type DirStack = Vec<(OsString, OwnedFd)>;

/// Relative path step produced after validating confinement boundaries.
#[cfg(unix)]
#[derive(Debug, Clone)]
enum WalkStep {
    Normal(OsString),
    Parent,
}

/// Optional target-file identity checked immediately prior to `renameat`.
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
    size: i64,
    mtime: i64,
    mtime_nsec: i64,
    ctime: i64,
    ctime_nsec: i64,
}

impl PathPolicy {
    /// Create a policy rooted at `root`, which must already exist as a directory.
    ///
    /// The root is canonicalized once and, on Unix, opened as a pinned directory
    /// descriptor so later descriptor-relative operations cannot be escaped even
    /// if ancestor directories or the root path are renamed.
    pub fn new(root: impl Into<PathBuf>) -> HermesResult<Self> {
        let raw = root.into();
        let canonical = std::fs::canonicalize(&raw).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "workspace root '{}' cannot be canonicalized: {err}",
                raw.display()
            ))
        })?;
        #[cfg(unix)]
        {
            let root_dir = openat(
                CWD,
                &canonical,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(|err| {
                SecurityViolation::PathEscape(format!(
                    "workspace root '{}' cannot be opened as a directory: {err}",
                    canonical.display()
                ))
            })?;
            Ok(Self {
                root: canonical,
                root_dir: Arc::new(root_dir),
            })
        }
        #[cfg(not(unix))]
        {
            if !canonical.is_dir() {
                return Err(SecurityViolation::PathEscape(format!(
                    "workspace root '{}' is not a directory",
                    canonical.display()
                ))
                .into());
            }
            Ok(Self { root: canonical })
        }
    }

    /// The canonical workspace root every checked path must stay under.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Resolve `path` for reading and return its canonical, confined form.
    ///
    /// Relative paths resolve against the root. The target must exist and its
    /// canonical form must stay under the root, which refuses symlinks (or symlink
    /// chains) that escape the workspace.
    pub fn check_read(&self, path: &Path) -> HermesResult<PathBuf> {
        let resolved = self.root.join(path);
        let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "read target '{}' cannot be resolved: {err}",
                resolved.display()
            ))
        })?;
        self.ensure_inside_root(&canonical)
    }

    /// Resolve `path` for writing and return its canonical, confined form.
    ///
    /// The path may name a not-yet-existing file: the nearest existing ancestor is
    /// canonicalized and the remaining tail is reattached. `..` components are
    /// rejected outright, a symlink sitting at the target is refused, and any parent
    /// (existing or dangling) whose canonical location escapes the root is refused.
    pub fn check_write(&self, path: &Path) -> HermesResult<PathBuf> {
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(SecurityViolation::PathEscape(format!(
                "write target '{}' must not contain '..' components",
                path.display()
            ))
            .into());
        }

        let resolved = self.root.join(path);
        // The target already exists.
        if let Ok(meta) = std::fs::symlink_metadata(&resolved) {
            if meta.file_type().is_symlink() {
                tracing::warn!(target = %resolved.display(), "write to symlink target refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            let canonical = std::fs::canonicalize(&resolved).map_err(|err| {
                SecurityViolation::PathEscape(format!(
                    "write target '{}' cannot be resolved: {err}",
                    resolved.display()
                ))
            })?;
            return self.ensure_inside_root(&canonical);
        }

        // The target does not exist yet (or a component is missing): anchor on the
        // nearest existing ancestor, then reattach the missing tail.
        let mut anchor = resolved.as_path();
        while !anchor.exists() {
            let Some(parent) = anchor.parent() else {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' has no existing ancestor",
                    resolved.display()
                ))
                .into());
            };
            anchor = parent;
        }
        let canonical_anchor = std::fs::canonicalize(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "ancestor '{}' of write target cannot be resolved: {err}",
                anchor.display()
            ))
        })?;
        let mut probe = self.ensure_inside_root(&canonical_anchor)?;
        let tail = resolved.strip_prefix(anchor).map_err(|err| {
            SecurityViolation::PathEscape(format!(
                "write tail extraction failed for '{}': {err}",
                resolved.display()
            ))
        })?;
        // Refuse symlinks hiding inside the not-yet-existing tail (e.g. dangling
        // links that would be followed on a later write).
        for component in tail.components() {
            probe.push(component);
            if let Ok(meta) = std::fs::symlink_metadata(&probe)
                && meta.file_type().is_symlink()
            {
                tracing::warn!(target = %probe.display(), "symlink in write path refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write path '{}' traverses a symlink",
                    probe.display()
                ))
                .into());
            }
        }
        Ok(probe)
    }

    /// Open a regular file for reading relative to the pinned workspace root.
    ///
    /// On Unix, every directory component and the final component are opened
    /// with `O_NOFOLLOW` (plus `O_NONBLOCK` on the final file so FIFOs never
    /// stall the caller) and `metadata().is_file()` is verified on the opened
    /// descriptor.
    pub fn open_read(&self, path: &Path) -> HermesResult<File> {
        self.open_read_resolved(path).map(|(file, _)| file)
    }

    /// Open a regular file for reading relative to the pinned workspace root,
    /// returning both the open [`File`] and its resolved path under [`Self::root`].
    pub fn open_read_resolved(&self, path: &Path) -> HermesResult<(File, PathBuf)> {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, true, true, "read target")?;
            let (stack, final_name) = self.walk_read_parent(&steps, path, "read target")?;
            let Some(file_name) = final_name else {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is not a regular file",
                    path.display()
                ))
                .into());
            };
            let resolved = self.path_from_stack(&stack, Some(&file_name));
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let file = open_regular_file_at(parent_fd, &file_name, &resolved, "read target")?;
            Ok((file, resolved))
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "read target")?;
            let resolved = self.check_read(path)?;
            let meta = std::fs::symlink_metadata(&resolved)?;
            if meta.file_type().is_symlink() {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            let file = File::open(&resolved)?;
            if !file.metadata()?.is_file() {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            Ok((file, resolved))
        }
    }

    /// Open an existing directory under the pinned workspace root using
    /// descriptor-relative `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)`
    /// traversal, returning both the pinned [`OwnedFd`] and its resolved path.
    ///
    /// Every directory component (including the final target) is opened with
    /// `O_NOFOLLOW`, preventing check-to-use symlink escapes. `fstat` verifies
    /// that the opened descriptor is a directory before returning.
    #[cfg(unix)]
    pub fn open_dir(&self, path: &Path) -> HermesResult<(OwnedFd, PathBuf)> {
        let steps = self.parse_steps(path, true, false, "directory target")?;
        let (mut stack, final_name) = self.walk_read_parent(&steps, path, "directory target")?;
        let resolved = self.path_from_stack(&stack, final_name.as_deref());
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let dir_fd = if let Some(name) = final_name {
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            openat(parent_fd, &name, flags, Mode::empty()).map_err(|err| {
                classify_open_error(parent_fd, &name, &resolved, "directory target", err)
            })?
        } else {
            match stack.pop() {
                Some((_, fd)) => fd,
                None => openat(self.root_dir.as_fd(), ".", flags, Mode::empty())
                    .map_err(std::io::Error::from)?,
            }
        };
        drop(stack);
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(SecurityViolation::PathEscape(format!(
                "directory target '{}' is not a directory",
                resolved.display()
            ))
            .into());
        }
        Ok((dir_fd, resolved))
    }

    /// Tighten an open directory to owner-only permissions through its descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error when the pinned directory cannot be changed to mode `0o700`.
    #[cfg(unix)]
    pub fn make_dir_private(dir_fd: &OwnedFd) -> std::io::Result<()> {
        fchmod(dir_fd, Mode::from_raw_mode(0o700)).map_err(std::io::Error::from)
    }

    /// Open or create `path` as a mode-0700 directory without following any
    /// symbolic link in its parent chain or at its leaf.
    ///
    /// Trailing separators are stripped before splitting the parent and leaf so a
    /// symlink cannot hide behind a trailing slash. The filesystem root `/` is
    /// rejected outright. Parent components are walked one step at a time from `/`
    /// (absolute paths) or the current directory (relative paths) with
    /// `openat(..., O_DIRECTORY | O_NOFOLLOW)`, creating missing components with
    /// `mkdirat(..., 0o700)` and re-opening on an `EEXIST` race. The final leaf is
    /// opened or created with mode `0o700`, tightened with `fchmod(0o700)`, and
    /// verified to carry no group or other permission bits.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` is empty, names `/`, has a non-normal leaf or a
    /// `..` parent component, traverses a symbolic link, is not a directory, or
    /// any filesystem operation fails.
    #[cfg(unix)]
    pub fn open_or_create_private_dir(path: &Path) -> std::io::Result<OwnedFd> {
        let bytes = path.as_os_str().as_bytes();
        let mut trimmed_len = bytes.len();
        while trimmed_len > 1 && bytes[trimmed_len - 1] == b'/' {
            trimmed_len -= 1;
        }
        let cleaned = Path::new(OsStr::from_bytes(&bytes[..trimmed_len]));
        let invalid_path = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "private directory path '{}' has no normal leaf",
                    path.display()
                ),
            )
        };
        if cleaned.as_os_str().is_empty() || cleaned == Path::new("/") {
            return Err(invalid_path());
        }

        let raw = cleaned.as_os_str().as_bytes();
        let leaf_start = raw
            .iter()
            .rposition(|byte| *byte == b'/')
            .map_or(0, |index| index + 1);
        let raw_leaf = &raw[leaf_start..];
        if raw_leaf.is_empty()
            || raw_leaf == b"."
            || raw_leaf == b".."
            || !matches!(cleaned.components().next_back(), Some(Component::Normal(_)))
        {
            return Err(invalid_path());
        }
        let Some(leaf) = OsStr::from_bytes(raw_leaf).to_str() else {
            return Err(invalid_path());
        };
        validate_at_file_name(leaf, "private directory leaf")?;
        let parent = match cleaned.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };

        let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let anchor = if cleaned.is_absolute() {
            Path::new("/")
        } else {
            Path::new(".")
        };
        let mut ancestor_fd =
            openat(CWD, anchor, dir_flags, Mode::empty()).map_err(std::io::Error::from)?;
        let mut parent_components = 0_usize;
        for component in parent.components() {
            match component {
                Component::RootDir | Component::CurDir => {}
                Component::Normal(name) => {
                    parent_components += 1;
                    if parent_components > MAX_PATH_COMPONENTS {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            format!(
                                "private directory path '{}' exceeds the maximum parent depth of {MAX_PATH_COMPONENTS}",
                                path.display()
                            ),
                        ));
                    }
                    ancestor_fd =
                        open_or_create_private_parent_at(ancestor_fd.as_fd(), name, path)?;
                }
                Component::ParentDir | Component::Prefix(_) => return Err(invalid_path()),
            }
        }

        let parent_fd = ancestor_fd.as_fd();
        let leaf_name = OsStr::new(leaf);
        let open_leaf = || {
            openat(parent_fd, leaf_name, dir_flags, Mode::empty())
                .map_err(|error| private_dir_component_error(parent_fd, leaf_name, path, error))
        };
        let dir_fd = match open_leaf() {
            Ok(fd) => fd,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                match mkdirat(parent_fd, leaf_name, Mode::from_raw_mode(0o700)) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(error) => {
                        return Err(private_dir_component_error(
                            parent_fd, leaf_name, path, error,
                        ));
                    }
                }
                open_leaf()?
            }
            Err(error) => return Err(error),
        };
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                format!(
                    "private directory leaf '{}' is not a directory",
                    path.display()
                ),
            ));
        }
        fchmod(dir_fd.as_fd(), Mode::from_raw_mode(0o700)).map_err(std::io::Error::from)?;
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if stat.st_mode & 0o077 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "private directory retains group or other permissions",
            ));
        }
        Ok(dir_fd)
    }

    /// Open an existing directory at `path` without following a symbolic link
    /// at its leaf, returning the pinned [`OwnedFd`].
    ///
    /// Trailing `/` separators are stripped first (preserving `"/"` itself) so
    /// a trailing slash cannot make the kernel follow a leaf symlink. The
    /// directory is then opened directly with
    /// `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and
    /// verified through `fstat`, so there is no metadata-inspection-then-pin
    /// window in which a concurrent symlink swap of `path` could redirect the
    /// descriptor outside the intended directory.
    ///
    /// # Errors
    ///
    /// Returns [`HermesError::Security`] when `path` names a symbolic link
    /// (including a symlink to a non-directory surfaced as `ENOTDIR`),
    /// [`HermesError::Validation`] when `path` names an existing
    /// non-directory, and [`HermesError::Io`] for every other failure
    /// (including a missing path).
    #[cfg(unix)]
    pub fn open_existing_dir_nofollow(path: &Path) -> HermesResult<OwnedFd> {
        let bytes = path.as_os_str().as_bytes();
        let mut trimmed_len = bytes.len();
        while trimmed_len > 1 && bytes[trimmed_len - 1] == b'/' {
            trimmed_len -= 1;
        }
        let cleaned = Path::new(OsStr::from_bytes(&bytes[..trimmed_len]));
        let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let dir_fd = match openat(CWD, cleaned, flags, Mode::empty()) {
            Ok(dir_fd) => dir_fd,
            Err(Errno::LOOP) => {
                return Err(SecurityViolation::PathEscape(format!(
                    "path '{}' names a symlink",
                    path.display()
                ))
                .into());
            }
            Err(Errno::NOTDIR) => {
                // A leaf symlink to a non-directory may surface as ENOTDIR
                // rather than ELOOP; classify by no-follow metadata so it
                // still reports a security refusal. The pin already failed,
                // so this inspection cannot introduce a use-after-check race.
                let is_symlink = std::fs::symlink_metadata(cleaned)
                    .is_ok_and(|meta| meta.file_type().is_symlink());
                if is_symlink {
                    return Err(SecurityViolation::PathEscape(format!(
                        "path '{}' names a symlink",
                        path.display()
                    ))
                    .into());
                }
                return Err(HermesError::Validation(format!(
                    "path '{}' is not a directory",
                    path.display()
                )));
            }
            Err(err) => return Err(HermesError::Io(std::io::Error::from(err))),
        };
        let stat = fstat(dir_fd.as_fd()).map_err(std::io::Error::from)?;
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(HermesError::Validation(format!(
                "path '{}' is not a directory",
                path.display()
            )));
        }
        Ok(dir_fd)
    }

    /// Open or create a regular lock file directly beneath a pinned directory.
    ///
    /// The returned file is opened read-write, non-blocking, and with close-on-exec
    /// enabled. Symbolic links and non-regular entries are refused.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, the entry cannot be opened
    /// without following a symbolic link, or it is not a regular file.
    #[cfg(unix)]
    pub fn open_lock_file_in_dir(dir_fd: &OwnedFd, file_name: &str) -> std::io::Result<File> {
        validate_at_file_name(file_name, "lock file name")?;
        let fd = match openat(
            dir_fd,
            file_name,
            OFlags::CREATE | OFlags::RDWR | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::from_raw_mode(0o600),
        ) {
            Ok(fd) => fd,
            Err(Errno::LOOP) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned lock file entry is a symlink",
                ));
            }
            Err(error) => return Err(std::io::Error::from(error)),
        };
        let file = File::from(fd);
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned lock file entry is not a regular file",
            ));
        }
        Ok(file)
    }

    /// Read a pinned directory and inspect each entry with `SYMLINK_NOFOLLOW`.
    ///
    /// No entry is opened by an absolute or root-derived pathname. The returned
    /// metadata describes symbolic links themselves rather than their targets.
    ///
    /// # Errors
    ///
    /// Returns an error when the directory cannot be scanned or an entry cannot
    /// be inspected through the pinned descriptor.
    #[cfg(unix)]
    pub fn read_dir_entries_in_dir(dir_fd: &OwnedFd) -> std::io::Result<Vec<PinnedDirEntry>> {
        Self::read_dir_entries_in_dir_bounded(dir_fd, usize::MAX)
            .map(|(entries, _truncated)| entries)
    }

    /// Read at most `max_entries` pinned directory entries and report truncation.
    ///
    /// Scanning stops as soon as one entry beyond `max_entries` is observed, so a
    /// directory with an unbounded number of children can never force unbounded
    /// work. The second tuple element is `true` exactly when the directory holds
    /// more than `max_entries` entries.
    ///
    /// Every entry is inspected with `fstatat(..., AT_SYMLINK_NOFOLLOW)` through
    /// the pinned descriptor, so symbolic links report `is_regular_file = false`
    /// and `is_dir = false` and are never traversed.
    ///
    /// # Errors
    ///
    /// Returns an error when the directory cannot be scanned or an entry cannot
    /// be inspected through the pinned descriptor.
    #[cfg(unix)]
    pub fn read_dir_entries_in_dir_bounded(
        dir_fd: &OwnedFd,
        max_entries: usize,
    ) -> std::io::Result<(Vec<PinnedDirEntry>, bool)> {
        let scan_fd = openat(
            dir_fd,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(std::io::Error::from)?;
        let mut reader = Dir::read_from(scan_fd.as_fd()).map_err(std::io::Error::from)?;
        let mut entries = Vec::new();
        let mut truncated = false;
        while let Some(entry) = reader.read() {
            let entry = entry.map_err(std::io::Error::from)?;
            let name_bytes = entry.file_name().to_bytes();
            if name_bytes == b"." || name_bytes == b".." {
                continue;
            }
            if entries.len() >= max_entries {
                truncated = true;
                break;
            }
            let name = OsStr::from_bytes(name_bytes);
            let stat =
                statat(dir_fd, name, AtFlags::SYMLINK_NOFOLLOW).map_err(std::io::Error::from)?;
            let byte_len = u64::try_from(stat.st_size).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned directory entry has a negative size",
                )
            })?;
            let seconds = u64::try_from(stat.st_mtime).unwrap_or(0);
            let nanoseconds = u32::try_from(stat.st_mtime_nsec)
                .unwrap_or(0)
                .min(999_999_999);
            let modified = UNIX_EPOCH
                .checked_add(Duration::new(seconds, nanoseconds))
                .unwrap_or(UNIX_EPOCH);
            let file_type = RustixFileType::from_raw_mode(stat.st_mode);
            entries.push(PinnedDirEntry {
                name: name.to_os_string(),
                is_regular_file: file_type == RustixFileType::RegularFile,
                is_dir: file_type == RustixFileType::Directory,
                byte_len,
                modified,
            });
        }
        Ok((entries, truncated))
    }

    /// Unlink a regular file directly beneath a pinned directory.
    ///
    /// Returns `false` when the entry is already absent. Symbolic links and all
    /// other non-regular entries are refused rather than unlinked.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, metadata cannot be read, the
    /// entry is not a regular file, or the descriptor-relative unlink fails.
    #[cfg(unix)]
    pub fn unlink_regular_in_dir(dir_fd: &OwnedFd, file_name: &str) -> std::io::Result<bool> {
        validate_at_file_name(file_name, "unlink file name")?;
        let stat = match statat(dir_fd, file_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(std::io::Error::from(error)),
        };
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::RegularFile {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned unlink entry is not a regular file",
            ));
        }
        match unlinkat(dir_fd, file_name, AtFlags::empty()) {
            Ok(()) => Ok(true),
            Err(Errno::NOENT) => Ok(false),
            Err(error) => Err(std::io::Error::from(error)),
        }
    }

    /// Remove one empty directory directly beneath a pinned directory.
    ///
    /// The entry is inspected with `SYMLINK_NOFOLLOW` and then removed with
    /// `unlinkat(..., AT_REMOVEDIR)` relative to `dir_fd`, so a symbolic link is
    /// never traversed and a concurrently-created symlink is refused by the
    /// kernel. Returns `false` when the entry is already absent.
    ///
    /// # Errors
    ///
    /// Returns an error if `dir_name` is invalid, the entry is not a directory,
    /// the directory is not empty, or the descriptor-relative removal fails.
    #[cfg(unix)]
    pub fn remove_empty_dir_in_dir(dir_fd: &OwnedFd, dir_name: &str) -> std::io::Result<bool> {
        validate_at_file_name(dir_name, "directory name")?;
        let stat = match statat(dir_fd, dir_name, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(stat) => stat,
            Err(Errno::NOENT) => return Ok(false),
            Err(error) => return Err(std::io::Error::from(error)),
        };
        if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned directory entry is not a directory",
            ));
        }
        match unlinkat(dir_fd, dir_name, AtFlags::REMOVEDIR) {
            Ok(()) => Ok(true),
            Err(Errno::NOTEMPTY) => Err(std::io::Error::new(
                std::io::ErrorKind::DirectoryNotEmpty,
                "pinned directory is not empty",
            )),
            Err(error) => Err(std::io::Error::from(error)),
        }
    }

    /// Atomically replace one file beneath a pinned directory with mode `0o600`.
    ///
    /// The temporary file creation, permission change, data sync, rename, and
    /// directory sync are all relative to the pinned directory descriptor.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid or any filesystem operation fails.
    #[cfg(unix)]
    pub fn write_atomic_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        validate_at_file_name(file_name, "atomic write file name")?;
        let (temp_name, mut file) =
            create_unique_temp_at(dir_fd.as_fd(), Mode::from_raw_mode(0o600))?;
        let result = (|| -> std::io::Result<()> {
            fchmod(file.as_fd(), Mode::from_raw_mode(0o600)).map_err(std::io::Error::from)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            let _ = inspect_write_target_at(
                dir_fd.as_fd(),
                OsStr::new(file_name),
                Path::new(file_name),
            )
            .map_err(io_error_from_hermes)?;
            renameat(dir_fd, &temp_name, dir_fd, file_name).map_err(std::io::Error::from)?;
            fsync(dir_fd).map_err(std::io::Error::from)
        })();
        if result.is_err() {
            let _ = unlinkat(dir_fd, &temp_name, AtFlags::empty());
        }
        result
    }

    /// Open a regular file for reading directly beneath a pinned directory.
    ///
    /// Returns `Ok(None)` when the entry is absent. Symbolic links and non-regular
    /// entries return an error, and the non-blocking, close-on-exec open cannot
    /// stall on a FIFO.
    ///
    /// # Errors
    ///
    /// Returns an error if `file_name` is invalid, the entry cannot be opened
    /// without following a symbolic link, or it is not a regular file.
    #[cfg(unix)]
    pub fn open_regular_read_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
    ) -> std::io::Result<Option<File>> {
        validate_at_file_name(file_name, "read file name")?;
        let fd = match openat(
            dir_fd,
            file_name,
            OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
            Mode::empty(),
        ) {
            Ok(fd) => fd,
            Err(Errno::NOENT) => return Ok(None),
            Err(Errno::LOOP) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pinned read entry is a symlink",
                ));
            }
            Err(error) => return Err(std::io::Error::from(error)),
        };
        let file = File::from(fd);
        if !file.metadata()?.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "pinned read entry is not a regular file",
            ));
        }
        Ok(Some(file))
    }

    /// Walk `path`'s parent directories under the pinned workspace root using
    /// `openat(..., O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` and return the opened
    /// parent directory descriptor alongside the validated final file name.
    ///
    /// When `create_parents` is `true`, missing intermediate directories are
    /// created with `mkdirat(..., 0o755)` and any `EEXIST` race is re-opened
    /// with `O_DIRECTORY | O_NOFOLLOW` so a concurrent symlink is still refused.
    #[cfg(unix)]
    pub fn ensure_dir_and_open_parent(
        &self,
        path: &Path,
        create_parents: bool,
    ) -> HermesResult<(OwnedFd, OsString)> {
        let (stack, file_name, _) = self.open_write_parent(path, create_parents, "write target")?;
        let parent_fd = match stack.into_iter().next_back() {
            Some((_, fd)) => fd,
            None => openat(
                self.root_dir.as_fd(),
                ".",
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(std::io::Error::from)?,
        };
        Ok((parent_fd, file_name))
    }

    /// Create a mode-0700 directory with one validated name beneath `parent_fd`.
    ///
    /// # Errors
    ///
    /// Returns an error if `name` is not a single normal path component or if
    /// the descriptor-relative directory creation fails.
    #[cfg(unix)]
    pub fn mkdir_private_at(parent_fd: &OwnedFd, name: &str) -> std::io::Result<()> {
        validate_at_file_name(name, "directory name")?;
        mkdirat(parent_fd, name, Mode::from_bits_truncate(0o700)).map_err(std::io::Error::from)
    }

    /// Rename one directory entry beneath `parent_fd` without replacing `new_name`.
    ///
    /// Linux and macOS use `RENAME_NOREPLACE` as one atomic operation. Other Unix
    /// targets publish regular files with an atomic `linkat` (failing with
    /// `AlreadyExists` when the target exists) followed by `unlinkat` of the old
    /// name.
    ///
    /// # Errors
    ///
    /// Returns an error if either name is not a single normal path component, if
    /// the target already exists, or if the descriptor-relative rename fails.
    #[cfg(unix)]
    pub fn rename_noreplace_at(
        parent_fd: &OwnedFd,
        old_name: &str,
        new_name: &str,
    ) -> std::io::Result<()> {
        validate_at_file_name(old_name, "old rename name")?;
        validate_at_file_name(new_name, "new rename name")?;
        rename_noreplace_os_at(
            parent_fd.as_fd(),
            OsStr::new(old_name),
            OsStr::new(new_name),
        )
    }

    /// Create a previously absent file at `path` without overwriting an existing entry.
    ///
    /// On Unix, bytes are synced to a unique sibling temporary file and published
    /// with a no-replace rename. Other platforms use an exclusive `create_new` open.
    ///
    /// # Errors
    ///
    /// Returns [`std::io::ErrorKind::AlreadyExists`] wrapped in [`HermesError::Io`]
    /// if the target is an existing regular file or appears before publication.
    /// Symlinked parents, symlink targets, and other non-regular targets are refused.
    pub fn write_new_atomic(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<PathBuf> {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, create_parents, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            if inspect_write_target_at(parent_fd, &file_name, &resolved)?.is_some() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("write target '{}' already exists", resolved.display()),
                )
                .into());
            }
            let (temp_name, mut file) =
                create_unique_temp_at(parent_fd, Mode::from_raw_mode(0o644))?;
            let result = (|| -> HermesResult<()> {
                file.write_all(bytes)?;
                file.sync_all()?;
                drop(file);
                rename_noreplace_os_at(parent_fd, &temp_name, &file_name)?;
                Ok(())
            })();
            if result.is_err() {
                let _ = unlinkat(parent_fd, &temp_name, AtFlags::empty());
            }
            result.map(|()| resolved)
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            match std::fs::symlink_metadata(&resolved) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write target '{}' is a symlink",
                        resolved.display()
                    ))
                    .into());
                }
                Ok(meta) if meta.is_file() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        format!("write target '{}' already exists", resolved.display()),
                    )
                    .into());
                }
                Ok(_) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "write target '{}' is not a regular file",
                        resolved.display()
                    ))
                    .into());
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
            if create_parents {
                let parent = resolved.parent().ok_or_else(|| {
                    SecurityViolation::PathEscape(format!(
                        "write target '{}' has no parent",
                        resolved.display()
                    ))
                })?;
                std::fs::create_dir_all(parent)?;
            }
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&resolved)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Ok(resolved)
        }
    }

    /// Atomically write `bytes` to `path` inside the pinned workspace root.
    ///
    /// Rejects `..`, symlinked parent directories, symlinked targets (including
    /// dangling links), and non-regular existing targets. When `create_parents`
    /// is `true`, missing parent directories are created step-by-step via
    /// `mkdirat`.
    pub fn write_atomic(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<()> {
        self.write_atomic_with_status(path, bytes, create_parents)
            .map(|_| ())
    }

    /// Atomically write `bytes` to `path` inside the pinned workspace root and
    /// report whether the file was newly created.
    pub fn write_atomic_with_status(
        &self,
        path: &Path,
        bytes: &[u8],
        create_parents: bool,
    ) -> HermesResult<WriteOutcome> {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, create_parents, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let initial_stat = inspect_write_target_at(parent_fd, &file_name, &resolved)?;
            let preserve_mode = initial_stat.map(|(_, mode)| mode);
            let created = write_temp_and_rename_at(
                parent_fd,
                &file_name,
                &resolved,
                bytes,
                preserve_mode,
                None,
            )?;
            Ok(WriteOutcome {
                path: resolved,
                created,
            })
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            let existed = match std::fs::symlink_metadata(&resolved) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is a symlink",
                            resolved.display()
                        ))
                        .into());
                    }
                    if !meta.is_file() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "write target '{}' is not a regular file",
                            resolved.display()
                        ))
                        .into());
                    }
                    true
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
                Err(err) => return Err(err.into()),
            };
            atomic_write_fallback(&resolved, bytes, create_parents)?;
            Ok(WriteOutcome {
                path: resolved,
                created: !existed,
            })
        }
    }

    /// Remove a directory tree beneath the pinned workspace root without
    /// following symbolic links. The workspace root itself is never removed.
    pub fn remove_dir_recursive(&self, path: &Path) -> HermesResult<()> {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, false, false, "removal target")?;
            let (mut stack, final_name) = self.walk_read_parent(&steps, path, "removal target")?;
            let Some(file_name) = final_name else {
                return Err(SecurityViolation::PathEscape(
                    "refusing to remove the workspace root itself".to_owned(),
                )
                .into());
            };
            let stack_len = stack.len();
            let resolved = self.path_from_stack(&stack, Some(&file_name));
            let owned_parent = stack.pop().map(|(_, fd)| fd);
            drop(stack);
            let parent_fd = owned_parent
                .as_ref()
                .map_or_else(|| self.root_dir.as_fd(), AsFd::as_fd);
            remove_open_dir_at(parent_fd, &file_name, &resolved, stack_len, 0)
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, false, "removal target")?;
            let resolved = self.check_write(path)?;
            if resolved == self.root {
                return Err(SecurityViolation::PathEscape(
                    "refusing to remove the workspace root itself".to_owned(),
                )
                .into());
            }
            let meta = std::fs::symlink_metadata(&resolved)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(SecurityViolation::PathEscape(format!(
                    "removal target '{}' is not a real directory",
                    resolved.display()
                ))
                .into());
            }
            std::fs::remove_dir_all(&resolved)?;
            Ok(())
        }
    }

    /// Read an existing confined regular file of at most 16 MiB, transform its
    /// contents with `transform`, and atomically replace it inside the same pinned
    /// parent directory.
    ///
    /// On Unix, both the read and the atomic replacement share the same verified
    /// parent descriptor and the target's seven-field `FileIdentity` (`dev`, `ino`,
    /// `size`, `mtime`, `mtime_nsec`, `ctime`, `ctime_nsec`) is checked before
    /// `renameat`, returning a conflict error if the file was replaced, modified,
    /// or removed concurrently. Returns `(resolved_path, bytes_written)`.
    pub fn update_file_atomic<F>(&self, path: &Path, transform: F) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        self.update_file_atomic_bounded(path, UPDATE_FILE_DEFAULT_MAX_BYTES, transform)
    }

    /// Bounded variant of [`PathPolicy::update_file_atomic`], rejecting an input
    /// or transformed output larger than `max_bytes`.
    pub fn update_file_atomic_bounded<F>(
        &self,
        path: &Path,
        max_bytes: u64,
        transform: F,
    ) -> HermesResult<(PathBuf, usize)>
    where
        F: FnOnce(&Path, &[u8]) -> HermesResult<Vec<u8>>,
    {
        #[cfg(unix)]
        {
            let (stack, file_name, resolved) =
                self.open_write_parent(path, false, "write target")?;
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let file = open_regular_file_at(parent_fd, &file_name, &resolved, "write target")?;
            let stat = fstat(file.as_fd()).map_err(std::io::Error::from)?;
            let expected = file_identity(&stat);
            let mode = Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
            let original = read_update_contents(&file, &resolved, max_bytes)?;

            // Keep `file` open across `transform` and `renameat` so the kernel
            // cannot recycle its inode number if the entry is unlinked concurrently.
            let updated = transform(&resolved, &original)?;
            let bytes_written = updated.len();
            if u64::try_from(bytes_written).unwrap_or(u64::MAX) > max_bytes {
                return Err(HermesError::Validation(format!(
                    "write target '{}' exceeds the {max_bytes}-byte update limit",
                    resolved.display()
                )));
            }
            write_temp_and_rename_at(
                parent_fd,
                &file_name,
                &resolved,
                &updated,
                Some(mode),
                Some(expected),
            )?;
            drop(file);
            Ok((resolved, bytes_written))
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, true, "write target")?;
            let resolved = self.check_write(path)?;
            let meta = std::fs::symlink_metadata(&resolved)?;
            if meta.file_type().is_symlink() {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            if !meta.is_file() {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            let file = File::open(&resolved)?;
            let original = read_update_contents(&file, &resolved, max_bytes)?;
            let updated = transform(&resolved, &original)?;
            let bytes_written = updated.len();
            if u64::try_from(bytes_written).unwrap_or(u64::MAX) > max_bytes {
                return Err(HermesError::Validation(format!(
                    "write target '{}' exceeds the {max_bytes}-byte update limit",
                    resolved.display()
                )));
            }
            atomic_write_fallback(&resolved, &updated, false)?;
            Ok((resolved, bytes_written))
        }
    }

    /// Visit regular files under `path` (a single regular file or directory)
    /// without following symlinks.
    ///
    /// `skip_dir` is called on each child subdirectory's file name (not on
    /// `path` itself) and returns `true` to prune that directory without opening
    /// it. `visit` receives each file's workspace-relative path and opened
    /// read-only regular [`File`], returning [`ControlFlow::Break`] to stop
    /// early. Returns the resolved starting path under [`Self::root`].
    pub fn walk_files_read<S, V>(
        &self,
        path: &Path,
        mut skip_dir: S,
        mut visit: V,
    ) -> HermesResult<PathBuf>
    where
        S: FnMut(&OsStr) -> bool,
        V: FnMut(&Path, File) -> HermesResult<ControlFlow<()>>,
    {
        #[cfg(unix)]
        {
            let steps = self.parse_steps(path, true, false, "read target")?;
            let (mut stack, final_name) = self.walk_read_parent(&steps, path, "read target")?;
            let (start_dir, start_rel) = if let Some(name) = final_name {
                let resolved = self.path_from_stack(&stack, Some(&name));
                let rel = relative_from_stack(&stack, Some(&name));
                let parent_fd = stack
                    .last()
                    .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
                let fd = openat(
                    parent_fd,
                    &name,
                    OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                    Mode::empty(),
                )
                .map_err(|err| {
                    classify_open_error(parent_fd, &name, &resolved, "read target", err)
                })?;
                let file = File::from(fd);
                let meta = file.metadata()?;
                if meta.is_file() {
                    let _ = visit(&rel, file)?;
                    return Ok(resolved);
                }
                if !meta.is_dir() {
                    return Err(SecurityViolation::PathEscape(format!(
                        "read target '{}' is not a regular file or directory",
                        resolved.display()
                    ))
                    .into());
                }
                let dir_fd = OwnedFd::from(file);
                (dir_fd, rel)
            } else {
                let rel = relative_from_stack(&stack, None);
                let dir_fd = match stack.pop() {
                    Some((_, fd)) => fd,
                    None => openat(
                        self.root_dir.as_fd(),
                        ".",
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
                        Mode::empty(),
                    )
                    .map_err(std::io::Error::from)?,
                };
                (dir_fd, rel)
            };

            let start_resolved = self.root.join(&start_rel);
            self.walk_directory_frames(start_dir, start_rel, &mut skip_dir, &mut visit)?;
            Ok(start_resolved)
        }
        #[cfg(not(unix))]
        {
            validate_raw_path(path, false, "read target")?;
            let start = self.check_read(path)?;
            let start_meta = std::fs::symlink_metadata(&start)?;
            if start_meta.file_type().is_symlink() {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is a symlink",
                    start.display()
                ))
                .into());
            }
            if start_meta.is_file() {
                let rel = start.strip_prefix(&self.root).unwrap_or(start.as_path());
                let file = File::open(&start)?;
                if file.metadata()?.is_file() {
                    let _ = visit(rel, file)?;
                }
                return Ok(start);
            }
            if !start_meta.is_dir() {
                return Err(SecurityViolation::PathEscape(format!(
                    "read target '{}' is not a regular file or directory",
                    start.display()
                ))
                .into());
            }
            let mut total_entries = 0_usize;
            let mut stack: Vec<(PathBuf, usize)> = vec![(start.clone(), 0)];
            while let Some((dir, depth)) = stack.pop() {
                let read_dir = match std::fs::read_dir(&dir) {
                    Ok(rd) => rd,
                    Err(error) => {
                        tracing::warn!(path = %dir.display(), %error, "skipping unreadable search entry");
                        continue;
                    }
                };
                let entries = collect_walk_directory_entries(
                    read_dir,
                    &dir,
                    &mut total_entries,
                    MAX_WALK_DIR_ENTRIES,
                    MAX_WALK_TOTAL_ENTRIES,
                )?;
                for entry in entries.into_iter().rev() {
                    let name = entry.file_name();
                    let child = entry.path();
                    let Ok(meta) = std::fs::symlink_metadata(&child) else {
                        continue;
                    };
                    if meta.file_type().is_symlink() {
                        continue;
                    }
                    if meta.is_dir() {
                        if !skip_dir(&name) && depth + 1 < MAX_WALK_DEPTH {
                            stack.push((child, depth + 1));
                        }
                    } else if meta.is_file() {
                        let Ok(file) = File::open(&child) else {
                            continue;
                        };
                        if !file.metadata().is_ok_and(|m| m.is_file()) {
                            continue;
                        }
                        let rel = child.strip_prefix(&self.root).unwrap_or(child.as_path());
                        if visit(rel, file)?.is_break() {
                            return Ok(start);
                        }
                    }
                }
            }
            Ok(start)
        }
    }

    #[cfg(unix)]
    fn walk_directory_frames<S, V>(
        &self,
        start_dir: OwnedFd,
        start_rel: PathBuf,
        skip_dir: &mut S,
        visit: &mut V,
    ) -> HermesResult<()>
    where
        S: FnMut(&OsStr) -> bool,
        V: FnMut(&Path, File) -> HermesResult<ControlFlow<()>>,
    {
        let start_resolved = self.root.join(&start_rel);
        let mut total_entries = 0_usize;
        let mut frames = vec![WalkFrame::new(
            start_dir,
            start_rel,
            &start_resolved,
            &mut total_entries,
        )?];
        while let Some(frame) = frames.last_mut() {
            let Some((name, raw_entry_type)) = frame.entries.pop() else {
                frames.pop();
                continue;
            };
            let child_rel = frame.rel.join(&name);
            let entry_type = if raw_entry_type == RustixFileType::Unknown {
                match statat(frame.dir.as_fd(), &name, AtFlags::SYMLINK_NOFOLLOW) {
                    Ok(stat) => RustixFileType::from_raw_mode(stat.st_mode),
                    Err(error) => {
                        tracing::warn!(
                            path = %child_rel.display(),
                            %error,
                            "skipping search entry with unreadable metadata"
                        );
                        continue;
                    }
                }
            } else {
                raw_entry_type
            };
            if matches!(
                entry_type,
                RustixFileType::Symlink
                    | RustixFileType::Fifo
                    | RustixFileType::Socket
                    | RustixFileType::CharacterDevice
                    | RustixFileType::BlockDevice
            ) {
                continue;
            }
            let skip_dir_checked = entry_type == RustixFileType::Directory;
            if skip_dir_checked && skip_dir(&name) {
                continue;
            }
            let fd = match openat(
                frame.dir.as_fd(),
                &name,
                OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
                Mode::empty(),
            ) {
                Ok(fd) => fd,
                Err(error) => {
                    tracing::warn!(
                        path = %child_rel.display(),
                        %error,
                        "skipping unreadable search entry"
                    );
                    continue;
                }
            };
            let file = File::from(fd);
            let meta = match file.metadata() {
                Ok(meta) => meta,
                Err(error) => {
                    tracing::warn!(
                        path = %child_rel.display(),
                        %error,
                        "skipping search entry with unreadable metadata"
                    );
                    continue;
                }
            };
            if meta.is_file() {
                if visit(&child_rel, file)?.is_break() {
                    break;
                }
            } else if meta.is_dir() {
                if !skip_dir_checked && skip_dir(&name) {
                    continue;
                }
                if frames.len() >= MAX_WALK_DEPTH {
                    tracing::warn!(
                        path = %child_rel.display(),
                        max_depth = MAX_WALK_DEPTH,
                        "skipping search directory past maximum depth"
                    );
                    continue;
                }
                let child_resolved = self.root.join(&child_rel);
                let next_frame = WalkFrame::new(
                    OwnedFd::from(file),
                    child_rel,
                    &child_resolved,
                    &mut total_entries,
                )?;
                frames.push(next_frame);
            }
        }
        Ok(())
    }

    /// Reject `candidate` unless it lies inside the canonical root.
    fn ensure_inside_root(&self, candidate: &Path) -> HermesResult<PathBuf> {
        if candidate.starts_with(&self.root) {
            return Ok(candidate.to_path_buf());
        }
        tracing::warn!(
            root = %self.root.display(),
            target = %candidate.display(),
            "path escapes workspace root"
        );
        Err(SecurityViolation::PathEscape(format!(
            "path '{}' escapes workspace root '{}'",
            candidate.display(),
            self.root.display()
        ))
        .into())
    }

    /// Parse `path` into validated root-relative traversal steps without
    /// touching the filesystem.
    #[cfg(unix)]
    fn parse_steps(
        &self,
        path: &Path,
        allow_parent_dir: bool,
        require_file: bool,
        label: &str,
    ) -> HermesResult<Vec<WalkStep>> {
        validate_raw_path(path, require_file, label)?;
        let relative = if path.is_absolute() {
            path.strip_prefix(&self.root).map_err(|_| {
                SecurityViolation::PathEscape(format!(
                    "{label} '{}' escapes workspace root '{}'",
                    path.display(),
                    self.root.display()
                ))
            })?
        } else {
            path
        };

        let mut steps = Vec::new();
        let mut depth = 0_usize;
        for component in relative.components() {
            match component {
                Component::CurDir => {}
                Component::Normal(part) => {
                    if steps.len() >= MAX_PATH_COMPONENTS || depth >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, path));
                    }
                    steps.push(WalkStep::Normal(part.to_os_string()));
                    depth += 1;
                }
                Component::ParentDir => {
                    if !allow_parent_dir {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' must not contain '..' components",
                            path.display()
                        ))
                        .into());
                    }
                    let Some(next_depth) = depth.checked_sub(1) else {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' escapes workspace root '{}'",
                            path.display(),
                            self.root.display()
                        ))
                        .into());
                    };
                    if steps.len() >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, path));
                    }
                    depth = next_depth;
                    steps.push(WalkStep::Parent);
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(SecurityViolation::PathEscape(format!(
                        "{label} '{}' escapes workspace root '{}'",
                        path.display(),
                        self.root.display()
                    ))
                    .into());
                }
            }
        }
        Ok(steps)
    }

    /// Walk all directory steps prior to the final `Normal` component, opening
    /// each directory via `O_DIRECTORY | O_NOFOLLOW` and resolving `..` strictly
    /// by popping the open-descriptor stack (never passing `".."` to the kernel).
    #[cfg(unix)]
    fn walk_read_parent(
        &self,
        steps: &[WalkStep],
        original: &Path,
        label: &str,
    ) -> HermesResult<(DirStack, Option<OsString>)> {
        let mut stack = DirStack::new();
        let mut iter = steps.iter().peekable();
        while let Some(step) = iter.next() {
            let is_last = iter.peek().is_none();
            match step {
                WalkStep::Normal(name) if is_last => {
                    return Ok((stack, Some(name.clone())));
                }
                WalkStep::Normal(name) => {
                    if stack.len() >= MAX_PATH_COMPONENTS {
                        return Err(path_depth_error(label, original));
                    }
                    let parent_fd = stack
                        .last()
                        .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
                    let step_path = self.path_from_stack(&stack, Some(name));
                    let dir_fd = openat(
                        parent_fd,
                        name,
                        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                        Mode::empty(),
                    )
                    .map_err(|err| classify_open_error(parent_fd, name, &step_path, label, err))?;
                    stack.push((name.clone(), dir_fd));
                }
                WalkStep::Parent => {
                    if stack.pop().is_none() {
                        return Err(SecurityViolation::PathEscape(format!(
                            "{label} '{}' escapes workspace root '{}'",
                            original.display(),
                            self.root.display()
                        ))
                        .into());
                    }
                }
            }
        }
        Ok((stack, None))
    }

    /// Walk (and optionally create) every parent directory for a write target,
    /// returning the open-descriptor stack, final file name, and resolved path.
    #[cfg(unix)]
    fn open_write_parent(
        &self,
        path: &Path,
        create_parents: bool,
        label: &str,
    ) -> HermesResult<(DirStack, OsString, PathBuf)> {
        let steps = self.parse_steps(path, false, true, label)?;
        let Some((WalkStep::Normal(file_name), parents)) = steps.split_last() else {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        };

        let mut stack = DirStack::with_capacity(parents.len());
        for step in parents {
            let WalkStep::Normal(name) = step else {
                return Err(SecurityViolation::PathEscape(format!(
                    "{label} '{}' must not contain '..' components",
                    path.display()
                ))
                .into());
            };
            if stack.len() >= MAX_PATH_COMPONENTS {
                return Err(path_depth_error(label, path));
            }
            let parent_fd = stack
                .last()
                .map_or_else(|| self.root_dir.as_fd(), |(_, fd)| fd.as_fd());
            let step_path = self.path_from_stack(&stack, Some(name));
            let dir_fd = open_or_create_dir_at(parent_fd, name, &step_path, create_parents, label)?;
            stack.push((name.clone(), dir_fd));
        }

        let resolved = self.path_from_stack(&stack, Some(file_name));
        Ok((stack, file_name.clone(), resolved))
    }

    #[cfg(unix)]
    fn path_from_stack(&self, stack: &[(OsString, OwnedFd)], tail: Option<&OsStr>) -> PathBuf {
        let mut out = self.root.clone();
        for (name, _) in stack {
            out.push(name);
        }
        if let Some(tail) = tail {
            out.push(tail);
        }
        out
    }
}

#[cfg(unix)]
fn validate_at_file_name(name: &str, label: &str) -> std::io::Result<()> {
    let mut components = Path::new(name).components();
    let valid = !name.as_bytes().contains(&b'/')
        && !name.as_bytes().contains(&0)
        && matches!(
            (components.next(), components.next()),
            (Some(Component::Normal(_)), None)
        );
    if valid {
        Ok(())
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{label} '{name}' must be one normal file name"),
        ))
    }
}

#[cfg(unix)]
fn path_depth_error(label: &str, path: &Path) -> HermesError {
    SecurityViolation::PathEscape(format!(
        "{label} '{}' exceeds the maximum path depth of {MAX_PATH_COMPONENTS} components",
        path.display()
    ))
    .into()
}

/// Rename `old_name` to `new_name` beneath `parent_fd` without replacing an
/// existing target.
///
/// Linux and macOS use `renameat2(..., RENAME_NOREPLACE)` (`renameat_with`) as
/// one atomic operation. Other Unix targets use a `linkat` followed by
/// `unlinkat`: `linkat` fails with `AlreadyExists` when `new_name` exists, so
/// the fallback provides exclusive creation for regular files without
/// overwriting an existing entry. If the process crashes between the two
/// calls, both names may remain as hard links to the same inode; crash recovery
/// must remove the leftover old name instead of assuming atomic rename
/// semantics.
#[cfg(unix)]
fn rename_noreplace_os_at(
    parent_fd: BorrowedFd<'_>,
    old_name: &OsStr,
    new_name: &OsStr,
) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        renameat_with(
            parent_fd,
            old_name,
            parent_fd,
            new_name,
            RenameFlags::NOREPLACE,
        )
        .map_err(rename_noreplace_error)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        // Exclusive hard-link publication for regular files: `linkat` reports
        // EEXIST instead of replacing `new_name`. A crash before `unlinkat`
        // leaves both names pointing at the same inode (see the doc comment).
        linkat(parent_fd, old_name, parent_fd, new_name, AtFlags::empty())
            .map_err(rename_noreplace_error)?;
        if let Err(error) = unlinkat(parent_fd, old_name, AtFlags::empty()) {
            let _ = unlinkat(parent_fd, new_name, AtFlags::empty());
            return Err(std::io::Error::from(error));
        }
        Ok(())
    }
}

#[cfg(unix)]
fn rename_noreplace_error(err: Errno) -> std::io::Error {
    match err {
        Errno::EXIST => std::io::Error::new(std::io::ErrorKind::AlreadyExists, err),
        Errno::NOTEMPTY => std::io::Error::new(std::io::ErrorKind::DirectoryNotEmpty, err),
        _ => std::io::Error::from(err),
    }
}

#[cfg(unix)]
const REMOVE_DIR_BATCH_SIZE: usize = 256;

#[cfg(unix)]
fn remove_open_dir_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    stack_len: usize,
    depth: usize,
) -> HermesResult<()> {
    if stack_len.saturating_add(depth) >= MAX_WALK_DEPTH {
        return Err(SecurityViolation::PathEscape(format!(
            "removal target '{}' exceeds the maximum directory depth",
            resolved.display()
        ))
        .into());
    }
    let directory = openat(
        parent_fd,
        name,
        OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| classify_open_error(parent_fd, name, resolved, "removal target", err))?;
    remove_dir_contents_at(directory.as_fd(), resolved, stack_len, depth)?;
    drop(directory);
    unlinkat(parent_fd, name, AtFlags::REMOVEDIR).map_err(std::io::Error::from)?;
    Ok(())
}

#[cfg(unix)]
fn remove_dir_contents_at(
    directory_fd: BorrowedFd<'_>,
    resolved: &Path,
    stack_len: usize,
    depth: usize,
) -> HermesResult<()> {
    loop {
        let scan_fd = openat(
            directory_fd,
            ".",
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .map_err(std::io::Error::from)?;
        let mut batch = Vec::new();
        {
            let mut entries = Dir::read_from(scan_fd.as_fd()).map_err(std::io::Error::from)?;
            while let Some(entry) = entries.read() {
                let entry = entry.map_err(std::io::Error::from)?;
                let name_bytes = entry.file_name().to_bytes();
                if name_bytes == b"." || name_bytes == b".." {
                    continue;
                }
                batch.push((
                    OsStr::from_bytes(name_bytes).to_os_string(),
                    entry.file_type(),
                ));
                if batch.len() >= REMOVE_DIR_BATCH_SIZE {
                    break;
                }
            }
        }
        drop(scan_fd);
        if batch.is_empty() {
            return Ok(());
        }
        for (name, raw_type) in batch {
            let child = resolved.join(&name);
            let entry_type = if raw_type == RustixFileType::Unknown {
                statat(directory_fd, &name, AtFlags::SYMLINK_NOFOLLOW)
                    .map(|stat| RustixFileType::from_raw_mode(stat.st_mode))
                    .map_err(std::io::Error::from)?
            } else {
                raw_type
            };
            if entry_type == RustixFileType::Directory {
                remove_open_dir_at(
                    directory_fd,
                    &name,
                    &child,
                    stack_len,
                    depth.saturating_add(1),
                )?;
            } else {
                // `unlinkat` without REMOVEDIR removes the link itself, never its
                // target. A concurrent non-directory/directory swap fails closed.
                unlinkat(directory_fd, &name, AtFlags::empty()).map_err(std::io::Error::from)?;
            }
        }
    }
}

fn read_update_contents(file: &File, resolved: &Path, max_bytes: u64) -> HermesResult<Vec<u8>> {
    let mut original = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut original)?;
    if (original.len() as u64) > max_bytes {
        return Err(HermesError::Validation(format!(
            "write target '{}' exceeds the {max_bytes}-byte update limit",
            resolved.display()
        )));
    }
    Ok(original)
}

/// Validate basic raw-path invariants before touching the filesystem.
fn validate_raw_path(path: &Path, require_file: bool, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(SecurityViolation::PathEscape(format!("{label} must not be empty")).into());
    }
    #[cfg(unix)]
    {
        let bytes = path.as_os_str().as_bytes();
        if bytes.contains(&0) {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} must not contain NUL bytes"
            ))
            .into());
        }
        if require_file && (bytes.ends_with(b"/") || bytes.ends_with(b"/.") || bytes == b".") {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        }
    }
    #[cfg(not(unix))]
    {
        let lossy = path.to_string_lossy();
        if lossy.contains('\0') {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} must not contain NUL bytes"
            ))
            .into());
        }
        if require_file
            && (lossy.ends_with('/')
                || lossy.ends_with('\\')
                || lossy.ends_with("/.")
                || lossy.ends_with("\\.")
                || lossy == ".")
        {
            return Err(SecurityViolation::PathEscape(format!(
                "{label} '{}' must name a file, not a directory",
                path.display()
            ))
            .into());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn relative_from_stack(stack: &[(OsString, OwnedFd)], tail: Option<&OsStr>) -> PathBuf {
    let mut out = PathBuf::new();
    for (name, _) in stack {
        out.push(name);
    }
    if let Some(tail) = tail {
        out.push(tail);
    }
    out
}

/// Reserve one walk entry against per-directory and cumulative budgets.
///
/// Returns a security error before the caller pushes or sorts the entry when
/// either budget would be exceeded.
fn reserve_walk_entry(
    directory: &Path,
    directory_entries: usize,
    total_entries: &mut usize,
    max_dir_entries: usize,
    max_total_entries: usize,
) -> HermesResult<()> {
    if directory_entries >= max_dir_entries {
        return Err(SecurityViolation::PathEscape(format!(
            "directory '{}' exceeds the maximum of {max_dir_entries} entries during walk",
            directory.display()
        ))
        .into());
    }
    if *total_entries >= max_total_entries {
        return Err(SecurityViolation::PathEscape(format!(
            "directory walk exceeds the maximum of {max_total_entries} total entries"
        ))
        .into());
    }
    *total_entries = total_entries.saturating_add(1);
    Ok(())
}

#[cfg(not(unix))]
fn collect_walk_directory_entries(
    read_dir: std::fs::ReadDir,
    directory: &Path,
    total_entries: &mut usize,
    max_dir_entries: usize,
    max_total_entries: usize,
) -> HermesResult<Vec<std::fs::DirEntry>> {
    let mut entries = Vec::new();
    for entry in read_dir {
        let Ok(entry) = entry else {
            continue;
        };
        reserve_walk_entry(
            directory,
            entries.len(),
            total_entries,
            max_dir_entries,
            max_total_entries,
        )?;
        entries.push(entry);
    }
    entries.sort_by_key(std::fs::DirEntry::file_name);
    Ok(entries)
}

#[cfg(unix)]
struct WalkFrame {
    dir: OwnedFd,
    rel: PathBuf,
    entries: Vec<(OsString, RustixFileType)>,
}

#[cfg(unix)]
impl WalkFrame {
    fn new(
        dir: OwnedFd,
        rel: PathBuf,
        resolved: &Path,
        total_entries: &mut usize,
    ) -> HermesResult<Self> {
        Self::new_with_limits(
            dir,
            rel,
            resolved,
            total_entries,
            MAX_WALK_DIR_ENTRIES,
            MAX_WALK_TOTAL_ENTRIES,
        )
    }

    fn new_with_limits(
        dir: OwnedFd,
        rel: PathBuf,
        resolved: &Path,
        total_entries: &mut usize,
        max_dir_entries: usize,
        max_total_entries: usize,
    ) -> HermesResult<Self> {
        let mut entries = Vec::new();
        match Dir::read_from(dir.as_fd()) {
            Ok(mut reader) => {
                while let Some(entry_result) = reader.read() {
                    match entry_result {
                        Ok(entry) => {
                            let bytes = entry.file_name().to_bytes();
                            if bytes == b"." || bytes == b".." {
                                continue;
                            }
                            reserve_walk_entry(
                                resolved,
                                entries.len(),
                                total_entries,
                                max_dir_entries,
                                max_total_entries,
                            )?;
                            entries
                                .push((OsStr::from_bytes(bytes).to_os_string(), entry.file_type()));
                        }
                        Err(error) => {
                            tracing::warn!(
                                path = %resolved.display(),
                                %error,
                                "skipping unreadable directory entry"
                            );
                        }
                    }
                }
            }
            Err(error) => {
                tracing::warn!(
                    path = %resolved.display(),
                    %error,
                    "skipping unreadable search directory"
                );
            }
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.reverse();
        Ok(Self { dir, rel, entries })
    }
}

#[cfg(unix)]
fn open_or_create_dir_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    step_path: &Path,
    create_parents: bool,
    label: &str,
) -> HermesResult<OwnedFd> {
    let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    for _ in 0..MKDIR_RACE_MAX_ATTEMPTS {
        match openat(parent_fd, name, dir_flags, Mode::empty()) {
            Ok(fd) => return Ok(fd),
            Err(Errno::NOENT) if create_parents => {
                match mkdirat(parent_fd, name, Mode::from_raw_mode(0o755)) {
                    Ok(()) | Err(Errno::EXIST) => {}
                    Err(err) => {
                        return Err(classify_open_error(parent_fd, name, step_path, label, err));
                    }
                }
            }
            Err(err) => return Err(classify_open_error(parent_fd, name, step_path, label, err)),
        }
    }
    openat(parent_fd, name, dir_flags, Mode::empty())
        .map_err(|err| classify_open_error(parent_fd, name, step_path, label, err))
}

#[cfg(unix)]
fn open_or_create_private_parent_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    display_path: &Path,
) -> std::io::Result<OwnedFd> {
    let dir_flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut created = false;
    let fd = match openat(parent_fd, name, dir_flags, Mode::empty()) {
        Ok(fd) => fd,
        Err(Errno::NOENT) => {
            match mkdirat(parent_fd, name, Mode::from_raw_mode(0o700)) {
                Ok(()) => created = true,
                Err(Errno::EXIST) => {}
                Err(error) => {
                    return Err(private_dir_component_error(
                        parent_fd,
                        name,
                        display_path,
                        error,
                    ));
                }
            }
            match openat(parent_fd, name, dir_flags, Mode::empty()) {
                Ok(fd) => fd,
                Err(error) => {
                    return Err(private_dir_component_error(
                        parent_fd,
                        name,
                        display_path,
                        error,
                    ));
                }
            }
        }
        Err(error) => {
            return Err(private_dir_component_error(
                parent_fd,
                name,
                display_path,
                error,
            ));
        }
    };
    let stat = fstat(fd.as_fd()).map_err(std::io::Error::from)?;
    if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!(
                "private directory parent '{}' is not a directory",
                display_path.display()
            ),
        ));
    }
    if created && stat.st_mode & 0o077 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "private directory parent '{}' retains group or other permissions",
                display_path.display()
            ),
        ));
    }
    Ok(fd)
}

#[cfg(unix)]
fn private_dir_component_error(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    display_path: &Path,
    error: Errno,
) -> std::io::Error {
    let is_symlink = match error {
        Errno::LOOP => true,
        Errno::NOTDIR => is_symlink_at(parent_fd, name),
        _ => false,
    };
    if is_symlink {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "private directory path '{}' traverses or names a symlink",
                display_path.display()
            ),
        )
    } else if error == Errno::NOTDIR {
        std::io::Error::new(
            std::io::ErrorKind::NotADirectory,
            format!(
                "private directory path '{}' traverses a non-directory component",
                display_path.display()
            ),
        )
    } else {
        std::io::Error::from(error)
    }
}

#[cfg(unix)]
fn open_regular_file_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    label: &str,
) -> HermesResult<File> {
    let fd = openat(
        parent_fd,
        name,
        OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC,
        Mode::empty(),
    )
    .map_err(|err| classify_open_error(parent_fd, name, resolved, label, err))?;
    let file = File::from(fd);
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(SecurityViolation::PathEscape(format!(
            "{label} '{}' is not a regular file",
            resolved.display()
        ))
        .into());
    }
    Ok(file)
}

#[cfg(unix)]
fn inspect_write_target_at(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
) -> HermesResult<Option<(FileIdentity, Mode)>> {
    match statat(parent_fd, name, AtFlags::SYMLINK_NOFOLLOW) {
        Ok(stat) => {
            let file_type = RustixFileType::from_raw_mode(stat.st_mode);
            if file_type == RustixFileType::Symlink {
                tracing::warn!(target = %resolved.display(), "write to symlink target refused");
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is a symlink",
                    resolved.display()
                ))
                .into());
            }
            if file_type != RustixFileType::RegularFile {
                return Err(SecurityViolation::PathEscape(format!(
                    "write target '{}' is not a regular file",
                    resolved.display()
                ))
                .into());
            }
            let mode = Mode::from_raw_mode(stat.st_mode) & (Mode::RWXU | Mode::RWXG | Mode::RWXO);
            Ok(Some((file_identity(&stat), mode)))
        }
        Err(Errno::NOENT) => Ok(None),
        Err(err) => Err(std::io::Error::from(err).into()),
    }
}

#[cfg(unix)]
fn io_error_from_hermes(error: HermesError) -> std::io::Error {
    match error {
        HermesError::Io(error) => error,
        HermesError::Security(message) => {
            std::io::Error::new(std::io::ErrorKind::InvalidData, message)
        }
        other => std::io::Error::other(other.to_string()),
    }
}

#[cfg(unix)]
fn write_temp_and_rename_at(
    parent_fd: BorrowedFd<'_>,
    file_name: &OsStr,
    resolved: &Path,
    bytes: &[u8],
    preserve_mode: Option<Mode>,
    expected: Option<FileIdentity>,
) -> HermesResult<bool> {
    let create_mode = if preserve_mode.is_some() {
        Mode::from_raw_mode(0o600)
    } else {
        Mode::from_raw_mode(0o644)
    };
    let (temp_name, mut file) = create_unique_temp_at(parent_fd, create_mode)?;

    let result = (|| -> HermesResult<bool> {
        file.write_all(bytes)?;
        if let Some(mode) = preserve_mode {
            fchmod(file.as_fd(), mode).map_err(std::io::Error::from)?;
        }
        file.sync_all()?;
        drop(file);

        let current = inspect_write_target_at(parent_fd, file_name, resolved)?;
        if let Some(expected) = expected {
            match current {
                Some((identity, _)) if identity == expected => {}
                Some(_) => {
                    return Err(HermesError::Conflict(format!(
                        "write target '{}' changed concurrently during update",
                        resolved.display()
                    )));
                }
                None => {
                    return Err(HermesError::Conflict(format!(
                        "write target '{}' was removed concurrently during update",
                        resolved.display()
                    )));
                }
            }
        }
        renameat(parent_fd, &temp_name, parent_fd, file_name).map_err(std::io::Error::from)?;
        Ok(current.is_none())
    })();

    if result.is_err() {
        let _ = unlinkat(parent_fd, &temp_name, AtFlags::empty());
    }
    result
}

#[cfg(unix)]
fn create_unique_temp_at(
    parent_fd: BorrowedFd<'_>,
    mode: Mode,
) -> std::io::Result<(OsString, File)> {
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    for _ in 0..TEMP_FILE_MAX_ATTEMPTS {
        let name = OsString::from(next_temp_file_name());
        match openat(parent_fd, &name, flags, mode) {
            Ok(fd) => return Ok((name, File::from(fd))),
            Err(Errno::EXIST) => {}
            Err(err) => return Err(std::io::Error::from(err)),
        }
    }
    Err(std::io::Error::from(Errno::EXIST))
}

#[cfg(unix)]
fn classify_open_error(
    parent_fd: BorrowedFd<'_>,
    name: &OsStr,
    resolved: &Path,
    label: &str,
    err: Errno,
) -> HermesError {
    if err == Errno::LOOP || is_symlink_at(parent_fd, name) {
        tracing::warn!(target = %resolved.display(), "symlink traversal refused");
        return SecurityViolation::PathEscape(format!(
            "{label} '{}' traverses or names a symlink",
            resolved.display()
        ))
        .into();
    }
    HermesError::from(std::io::Error::from(err))
}

#[cfg(unix)]
fn is_symlink_at(parent_fd: BorrowedFd<'_>, name: &OsStr) -> bool {
    statat(parent_fd, name, AtFlags::SYMLINK_NOFOLLOW)
        .is_ok_and(|stat| RustixFileType::from_raw_mode(stat.st_mode) == RustixFileType::Symlink)
}

#[cfg(unix)]
#[allow(
    clippy::cast_lossless,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::unnecessary_cast
)]
fn file_identity(stat: &rustix::fs::Stat) -> FileIdentity {
    FileIdentity {
        dev: stat.st_dev as u64,
        ino: stat.st_ino as u64,
        size: stat.st_size as i64,
        mtime: stat.st_mtime as i64,
        mtime_nsec: stat.st_mtime_nsec as i64,
        ctime: stat.st_ctime as i64,
        ctime_nsec: stat.st_ctime_nsec as i64,
    }
}

fn next_temp_file_name() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(".hermes-write-{}-{nanos}-{seq}.tmp", std::process::id())
}

#[cfg(not(unix))]
fn atomic_write_fallback(path: &Path, contents: &[u8], create_parents: bool) -> HermesResult<()> {
    use std::fs::OpenOptions;

    let parent = path.parent().ok_or_else(|| {
        SecurityViolation::PathEscape(format!("write target '{}' has no parent", path.display()))
    })?;
    if create_parents {
        std::fs::create_dir_all(parent)?;
    }
    let mut temp_path = None;
    let mut temp_file = None;
    for _ in 0..TEMP_FILE_MAX_ATTEMPTS {
        let candidate = parent.join(next_temp_file_name());
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                temp_path = Some(candidate);
                temp_file = Some(file);
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(err.into()),
        }
    }
    let (Some(temporary), Some(mut file)) = (temp_path, temp_file) else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary file",
        )
        .into());
    };
    let result = (|| -> std::io::Result<()> {
        file.write_all(contents)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(Into::into)
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    use super::*;

    #[cfg(unix)]
    #[test]
    fn mkdir_private_and_rename_noreplace_at() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let parent_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        for name in ["", ".", "..", "a/b", "a\0b"] {
            assert!(
                PathPolicy::mkdir_private_at(&parent_fd, name).is_err(),
                "accepted invalid directory name {name:?}"
            );
        }

        PathPolicy::mkdir_private_at(&parent_fd, "source")
            .unwrap_or_else(|error| panic!("create private directory: {error}"));
        let source = directory.path().join("source");
        let mode = std::fs::metadata(&source)
            .unwrap_or_else(|error| panic!("stat private directory: {error}"))
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o700);

        let target = directory.path().join("target");
        std::fs::create_dir(&target)
            .unwrap_or_else(|error| panic!("create rename target: {error}"));
        let error = PathPolicy::rename_noreplace_at(&parent_fd, "source", "target")
            .err()
            .unwrap_or_else(|| panic!("rename replaced an existing directory"));
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert!(source.is_dir());

        PathPolicy::rename_noreplace_at(&parent_fd, "source", "renamed")
            .unwrap_or_else(|error| panic!("rename to absent target: {error}"));
        assert!(!source.exists());
        assert!(directory.path().join("renamed").is_dir());
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_rejects_root_and_invalid_paths() {
        use std::os::unix::fs::PermissionsExt;

        let root_mode_before = std::fs::metadata("/")
            .unwrap_or_else(|error| panic!("stat filesystem root: {error}"))
            .permissions()
            .mode()
            & 0o777;
        for invalid in [
            Path::new("/"),
            Path::new("//"),
            Path::new(""),
            Path::new("."),
            Path::new(".."),
        ] {
            let error = PathPolicy::open_or_create_private_dir(invalid)
                .err()
                .unwrap_or_else(|| {
                    panic!(
                        "accepted invalid private directory path {}",
                        invalid.display()
                    )
                });
            assert_eq!(
                error.kind(),
                std::io::ErrorKind::InvalidInput,
                "unexpected error kind for {}: {error}",
                invalid.display()
            );
        }
        let root_mode_after = std::fs::metadata("/")
            .unwrap_or_else(|error| panic!("stat filesystem root: {error}"))
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(
            root_mode_before, root_mode_after,
            "open_or_create_private_dir modified the filesystem root permissions"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_creates_nested_private_directories() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let target = directory.path().join("nested/deep/private");
        let dir_fd = PathPolicy::open_or_create_private_dir(&target)
            .unwrap_or_else(|error| panic!("create nested private directory: {error}"));
        let stat = fstat(dir_fd.as_fd())
            .unwrap_or_else(|error| panic!("stat private directory descriptor: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );
        assert_eq!(stat.st_mode & 0o777, 0o700);

        for created in [
            directory.path().join("nested"),
            directory.path().join("nested/deep"),
            target.clone(),
        ] {
            let mode = std::fs::metadata(&created)
                .unwrap_or_else(|error| panic!("stat {}: {error}", created.display()))
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "{}", created.display());
        }

        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|error| panic!("loosen private directory: {error}"));
        let tightened = PathPolicy::open_or_create_private_dir(&target)
            .unwrap_or_else(|error| panic!("re-open private directory: {error}"));
        let stat = fstat(tightened.as_fd())
            .unwrap_or_else(|error| panic!("stat re-opened private directory: {error}"));
        assert_eq!(stat.st_mode & 0o777, 0o700);

        let outside = directory.path().join("outside");
        std::fs::create_dir(&outside)
            .unwrap_or_else(|error| panic!("create outside directory: {error}"));
        std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o755))
            .unwrap_or_else(|error| panic!("set outside directory mode: {error}"));
        let linked_leaf = directory.path().join("linked-leaf");
        symlink(&outside, &linked_leaf)
            .unwrap_or_else(|error| panic!("create symlink leaf: {error}"));
        let error = PathPolicy::open_or_create_private_dir(&linked_leaf)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlinked private directory leaf"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        let outside_mode = std::fs::metadata(&outside)
            .unwrap_or_else(|error| panic!("stat outside directory: {error}"))
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(outside_mode, 0o755, "symlink leaf target was modified");
    }

    #[cfg(unix)]
    #[test]
    fn open_or_create_private_dir_refuses_symlinked_parent_ancestors() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let real_parent = directory.path().join("real");
        std::fs::create_dir(&real_parent)
            .unwrap_or_else(|error| panic!("create real parent: {error}"));
        let linked_parent = directory.path().join("linked");
        symlink(&real_parent, &linked_parent)
            .unwrap_or_else(|error| panic!("create symlinked parent: {error}"));

        let target = linked_parent.join("private");
        let error = PathPolicy::open_or_create_private_dir(&target)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlinked parent ancestor"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert!(
            !real_parent.join("private").exists(),
            "private directory was created through the symlinked ancestor"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_existing_dir_nofollow_pins_real_directories_and_refuses_symlinks() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let nested = directory.path().join("nested");
        std::fs::create_dir(&nested)
            .unwrap_or_else(|error| panic!("create nested directory: {error}"));

        let dir_fd = PathPolicy::open_existing_dir_nofollow(&nested)
            .unwrap_or_else(|error| panic!("open existing directory: {error}"));
        let stat =
            fstat(dir_fd.as_fd()).unwrap_or_else(|error| panic!("stat pinned directory: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );

        let outside =
            tempfile::tempdir().unwrap_or_else(|error| panic!("create outside directory: {error}"));
        let linked = directory.path().join("linked");
        symlink(&outside, &linked)
            .unwrap_or_else(|error| panic!("create directory symlink: {error}"));
        let mut trailing = linked.clone().into_os_string();
        trailing.push("/");
        let trailing = PathBuf::from(trailing);
        for candidate in [linked.as_path(), trailing.as_path()] {
            let error = PathPolicy::open_existing_dir_nofollow(candidate)
                .err()
                .unwrap_or_else(|| panic!("accepted symlinked directory {}", candidate.display()));
            assert!(
                matches!(error, HermesError::Security(_)),
                "unexpected error for {}: {error:?}",
                candidate.display()
            );
        }

        // The filesystem root survives trailing-separator stripping and pins.
        let root_fd = PathPolicy::open_existing_dir_nofollow(Path::new("/"))
            .unwrap_or_else(|error| panic!("open filesystem root: {error}"));
        let stat =
            fstat(root_fd.as_fd()).unwrap_or_else(|error| panic!("stat filesystem root: {error}"));
        assert_eq!(
            RustixFileType::from_raw_mode(stat.st_mode),
            RustixFileType::Directory
        );

        // A symlink whose leaf target is a regular file is a security refusal
        // rather than a validation error, whichever errno the kernel picks.
        let plain_file = directory.path().join("plain.txt");
        std::fs::write(&plain_file, b"plain")
            .unwrap_or_else(|error| panic!("write plain file: {error}"));
        let linked_file = directory.path().join("linked-file");
        symlink(&plain_file, &linked_file)
            .unwrap_or_else(|error| panic!("create file symlink: {error}"));
        let error = PathPolicy::open_existing_dir_nofollow(&linked_file)
            .err()
            .unwrap_or_else(|| panic!("accepted a symlink to a regular file"));
        assert!(
            matches!(error, HermesError::Security(_)),
            "unexpected error: {error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_existing_dir_nofollow_classifies_missing_and_non_directory_targets() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let missing = PathPolicy::open_existing_dir_nofollow(&directory.path().join("missing"))
            .err()
            .unwrap_or_else(|| panic!("accepted a missing directory"));
        assert!(
            matches!(missing, HermesError::Io(_)),
            "unexpected error: {missing:?}"
        );

        let file = directory.path().join("plain.txt");
        std::fs::write(&file, b"plain").unwrap_or_else(|error| panic!("write plain file: {error}"));
        let not_dir = PathPolicy::open_existing_dir_nofollow(&file)
            .err()
            .unwrap_or_else(|| panic!("accepted a regular file as a directory"));
        assert!(
            matches!(not_dir, HermesError::Validation(_)),
            "unexpected error: {not_dir:?}"
        );

        // A trailing separator on a regular file stays a validation refusal.
        let mut with_slash = file.clone().into_os_string();
        with_slash.push("/");
        let not_dir_slash = PathPolicy::open_existing_dir_nofollow(Path::new(&with_slash))
            .err()
            .unwrap_or_else(|| panic!("accepted a regular file with a trailing slash"));
        assert!(
            matches!(not_dir_slash, HermesError::Validation(_)),
            "unexpected error: {not_dir_slash:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_read_refuses_paths_deeper_than_max_components() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let policy = PathPolicy::new(directory.path())
            .unwrap_or_else(|error| panic!("create path policy: {error}"));

        let mut too_deep = PathBuf::new();
        for index in 0..=MAX_PATH_COMPONENTS {
            too_deep.push(format!("d{index}"));
        }
        let error = policy.open_read(&too_deep).err().unwrap_or_else(|| {
            panic!("accepted path deeper than {MAX_PATH_COMPONENTS} components")
        });
        match error {
            HermesError::Security(message) => {
                assert!(
                    message.contains("maximum path depth"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }

        let mut repeated = PathBuf::new();
        for index in 0..=(MAX_PATH_COMPONENTS / 2) {
            repeated.push(format!("d{index}"));
            repeated.push(Path::new(".."));
        }
        let error = policy
            .open_read(&repeated)
            .err()
            .unwrap_or_else(|| panic!("accepted an overlong traversal path"));
        match error {
            HermesError::Security(message) => {
                assert!(
                    message.contains("maximum path depth"),
                    "unexpected message: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn write_atomic_in_dir_refuses_non_regular_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));

        let outside = directory.path().join("outside.txt");
        std::fs::write(&outside, b"preserve outside contents")
            .unwrap_or_else(|error| panic!("write outside file: {error}"));
        let link = directory.path().join("victim.txt");
        symlink(&outside, &link).unwrap_or_else(|error| panic!("create symlink target: {error}"));

        let error = PathPolicy::write_atomic_in_dir(&dir_fd, "victim.txt", b"replacement bytes")
            .err()
            .unwrap_or_else(|| panic!("atomic write accepted a symlink target"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(
            std::fs::read(&outside)
                .unwrap_or_else(|error| panic!("read outside file: {error}"))
                .as_slice(),
            b"preserve outside contents".as_slice()
        );
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap_or_else(|error| panic!("stat symlink target: {error}"))
                .file_type()
                .is_symlink()
        );

        std::fs::create_dir(directory.path().join("folder"))
            .unwrap_or_else(|error| panic!("create non-regular target: {error}"));
        let error = PathPolicy::write_atomic_in_dir(&dir_fd, "folder", b"replacement bytes")
            .err()
            .unwrap_or_else(|| panic!("atomic write accepted a non-regular target"));
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);

        PathPolicy::write_atomic_in_dir(&dir_fd, "regular.txt", b"fresh contents")
            .unwrap_or_else(|error| panic!("atomic write to absent target: {error}"));
        assert_eq!(
            std::fs::read(directory.path().join("regular.txt"))
                .unwrap_or_else(|error| panic!("read written file: {error}"))
                .as_slice(),
            b"fresh contents".as_slice()
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_files_read_calls_skip_dir_once_per_directory() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        let workspace = directory.path();
        std::fs::create_dir_all(workspace.join("alpha/nested"))
            .unwrap_or_else(|error| panic!("create nested directories: {error}"));
        std::fs::create_dir_all(workspace.join("beta"))
            .unwrap_or_else(|error| panic!("create beta directory: {error}"));
        std::fs::write(workspace.join("root.txt"), b"root")
            .unwrap_or_else(|error| panic!("write root file: {error}"));
        std::fs::write(workspace.join("alpha/nested/leaf.txt"), b"leaf")
            .unwrap_or_else(|error| panic!("write nested file: {error}"));

        let policy = PathPolicy::new(workspace)
            .unwrap_or_else(|error| panic!("create path policy: {error}"));
        let mut skipped: Vec<String> = Vec::new();
        let mut visited: Vec<PathBuf> = Vec::new();
        let resolved = policy
            .walk_files_read(
                Path::new("."),
                |name| {
                    skipped.push(name.to_string_lossy().into_owned());
                    false
                },
                |path, _file| {
                    visited.push(path.to_path_buf());
                    Ok(ControlFlow::Continue(()))
                },
            )
            .unwrap_or_else(|error| panic!("walk workspace files: {error}"));
        assert_eq!(resolved, policy.root().to_path_buf());
        skipped.sort();
        let expected_skipped = ["alpha", "beta", "nested"].map(String::from);
        assert_eq!(skipped.as_slice(), expected_skipped.as_slice());
        visited.sort();
        let expected_visited = [
            PathBuf::from("alpha/nested/leaf.txt"),
            PathBuf::from("root.txt"),
        ];
        assert_eq!(visited.as_slice(), expected_visited.as_slice());
    }

    #[cfg(unix)]
    #[test]
    fn walk_entry_budgets_fail_closed_per_directory_and_cumulatively() {
        let mut total = 0_usize;
        reserve_walk_entry(Path::new("dir"), 0, &mut total, 2, 10)
            .unwrap_or_else(|error| panic!("rejected entry within directory budget: {error}"));
        reserve_walk_entry(Path::new("dir"), 1, &mut total, 2, 10)
            .unwrap_or_else(|error| panic!("rejected entry within directory budget: {error}"));
        let per_dir = reserve_walk_entry(Path::new("dir"), 2, &mut total, 2, 10)
            .err()
            .unwrap_or_else(|| panic!("accepted a directory entry over its budget"));
        assert!(
            matches!(
                &per_dir,
                HermesError::Security(message) if message.contains("maximum of 2 entries")
            ),
            "unexpected error: {per_dir:?}"
        );

        total = 0;
        for _ in 0..2 {
            reserve_walk_entry(Path::new("dir"), 0, &mut total, 10, 2)
                .unwrap_or_else(|error| panic!("rejected entry within cumulative budget: {error}"));
        }
        assert_eq!(total, 2);
        let cumulative = reserve_walk_entry(Path::new("dir"), 0, &mut total, 10, 2)
            .err()
            .unwrap_or_else(|| panic!("accepted a directory entry over the cumulative budget"));
        assert!(
            matches!(
                &cumulative,
                HermesError::Security(message)
                    if message.contains("maximum of 2 total entries")
            ),
            "unexpected error: {cumulative:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn walk_frame_refuses_directory_over_limit_before_sorting() {
        let directory = tempfile::tempdir()
            .unwrap_or_else(|error| panic!("create temporary directory: {error}"));
        for name in ["a.txt", "b.txt", "c.txt"] {
            std::fs::write(directory.path().join(name), b"x")
                .unwrap_or_else(|error| panic!("write {name}: {error}"));
        }
        let dir_fd = openat(
            CWD,
            directory.path(),
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap_or_else(|error| panic!("open temporary directory: {error}"));
        let mut total = 0_usize;
        let error = WalkFrame::new_with_limits(
            dir_fd,
            PathBuf::new(),
            directory.path(),
            &mut total,
            2,
            MAX_WALK_TOTAL_ENTRIES,
        )
        .err()
        .unwrap_or_else(|| panic!("accepted a directory over its entry budget"));
        assert!(
            matches!(
                &error,
                HermesError::Security(message) if message.contains("maximum of 2 entries")
            ),
            "unexpected error: {error:?}"
        );
        assert_eq!(total, 2);
    }
}
