//! Profile-aware path resolution for Hermes state directories.
//!
//! Never hardcode `~/.hermes` directly; every subsystem resolves paths through
//! [`HermesHome`] so multiple profiles can run concurrently inside one process
//! without cross-profile leakage.

use std::path::{Path, PathBuf};

use crate::error::{HermesError, HermesResult};

/// Default profile name when no explicit profile is selected.
pub const DEFAULT_PROFILE: &str = "default";

/// Resolved, profile-scoped Hermes home directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HermesHome {
    root: PathBuf,
    profile: String,
}

impl HermesHome {
    /// Construct a `HermesHome` pinned to an explicit directory and profile name.
    pub fn new(root: impl Into<PathBuf>, profile: impl Into<String>) -> HermesResult<Self> {
        let profile = validate_profile_name(&profile.into())?;
        Ok(Self {
            root: root.into(),
            profile,
        })
    }

    /// Resolve the active `HermesHome` from an optional explicit home override,
    /// optional profile name, `HERMES_HOME` env var, or `<HOME>/.hermes`.
    pub fn resolve(explicit_home: Option<&Path>, profile: Option<&str>) -> HermesResult<Self> {
        let profile_name = match profile {
            Some(p) if !p.trim().is_empty() => validate_profile_name(p.trim())?,
            _ => DEFAULT_PROFILE.to_owned(),
        };

        let base = if let Some(dir) = explicit_home {
            dir.to_path_buf()
        } else if let Ok(env_home) = std::env::var("HERMES_HOME")
            && !env_home.trim().is_empty()
        {
            PathBuf::from(env_home.trim())
        } else {
            user_home_dir()?.join(".hermes")
        };

        let root = if profile_name == DEFAULT_PROFILE {
            base
        } else {
            base.join("profiles").join(&profile_name)
        };

        Ok(Self {
            root,
            profile: profile_name,
        })
    }

    /// Profile name owning this home.
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// Root directory of this profile home.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Path to the configuration file.
    ///
    /// Honors a nonblank `HERMES_CONFIG_PATH` override only for the default profile
    /// so named profiles remain isolated to `<profile_root>/config.yaml`.
    pub fn config_file(&self) -> PathBuf {
        if self.profile == DEFAULT_PROFILE
            && let Ok(path) = std::env::var("HERMES_CONFIG_PATH")
        {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        self.root.join("config.yaml")
    }

    /// Path to the profile-scoped `.env` secrets file.
    pub fn env_file(&self) -> PathBuf {
        self.root.join(".env")
    }

    /// Path to the SQLite state database (`state.db`).
    pub fn db_file(&self) -> PathBuf {
        self.root.join("state.db")
    }

    /// Path to the user skills directory.
    pub fn skills_dir(&self) -> PathBuf {
        self.root.join("skills")
    }

    /// Path to user locale overlays (`locales/`).
    pub fn locales_dir(&self) -> PathBuf {
        self.root.join("locales")
    }

    /// Path to profile logs directory.
    pub fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// Path to trajectory / export archives.
    pub fn trajectories_dir(&self) -> PathBuf {
        self.root.join("trajectories")
    }

    /// Path to atomic backup snapshots.
    pub fn backups_dir(&self) -> PathBuf {
        self.root.join("backups")
    }

    /// Path to profile cache directory.
    pub fn cache_dir(&self) -> PathBuf {
        self.root.join("cache")
    }

    /// Path to profile-level `SOUL.md` persona file.
    pub fn soul_file(&self) -> PathBuf {
        self.root.join("SOUL.md")
    }

    /// Human-readable display representation replacing the OS home prefix with `~`.
    pub fn display_path(&self) -> String {
        if let Ok(home) = user_home_dir()
            && let Ok(stripped) = self.root.strip_prefix(&home)
        {
            if stripped.as_os_str().is_empty() {
                return "~".to_owned();
            }
            return format!("~/{}", stripped.display());
        }
        self.root.display().to_string()
    }

    /// Ensure all standard subdirectories exist with private permissions (`0700` on Unix).
    pub fn ensure_layout(&self) -> HermesResult<()> {
        for dir in [
            self.root.clone(),
            self.skills_dir(),
            self.locales_dir(),
            self.logs_dir(),
            self.trajectories_dir(),
            self.backups_dir(),
            self.cache_dir(),
        ] {
            ensure_private_dir(&dir)?;
        }
        Ok(())
    }
}

/// Validate a profile name against traversal and shell metacharacters.
pub fn validate_profile_name(name: &str) -> HermesResult<String> {
    if name.is_empty() || name.len() > 64 {
        return Err(HermesError::Validation(
            "profile name must be 1..=64 ASCII characters".to_owned(),
        ));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(HermesError::Validation(format!(
            "invalid profile name '{name}': only [A-Za-z0-9_-] allowed"
        )));
    }
    Ok(name.to_owned())
}

/// Resolve the OS user home directory without panicking.
pub fn user_home_dir() -> HermesResult<PathBuf> {
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return Ok(PathBuf::from(home.trim()));
    }
    if let Ok(profile) = std::env::var("USERPROFILE")
        && !profile.trim().is_empty()
    {
        return Ok(PathBuf::from(profile.trim()));
    }
    Err(HermesError::Config(
        "cannot determine user home directory (HOME/USERPROFILE unset)".to_owned(),
    ))
}

/// Split `path` into a canonicalized trusted OS-level prefix anchor and the
/// remaining relative tail whose components must all be validated with
/// `O_NOFOLLOW` / `symlink_metadata`.
///
/// Only a fixed allowlist of standard OS directories (plus `std::env::temp_dir()`
/// when it itself traverses a symlink outside those prefixes) may be
/// canonicalized as the anchor. Every component beneath the anchor — including
/// symlinks created inside `/tmp/<dir>` or `/home/<user>` — remains in the
/// returned relative tail so callers reject them strictly.
pub fn split_trusted_os_prefix(path: &Path) -> (PathBuf, PathBuf) {
    use std::path::Component;

    if path.as_os_str().is_empty() {
        return (PathBuf::from("."), PathBuf::new());
    }
    #[cfg(unix)]
    if path.is_absolute() {
        const TRUSTED_OS_PREFIXES: &[&str] =
            &["/var/run", "/var/lock", "/var/tmp", "/tmp", "/var", "/home"];
        for raw_prefix in TRUSTED_OS_PREFIXES {
            let prefix = Path::new(raw_prefix);
            if let Ok(rest) = path.strip_prefix(prefix)
                && let Ok(canonical) = std::fs::canonicalize(prefix)
                && canonical.is_dir()
            {
                return (canonical, rest.to_path_buf());
            }
        }
        let env_tmp = std::env::temp_dir();
        if env_tmp.is_absolute()
            && env_tmp != Path::new("/")
            && !TRUSTED_OS_PREFIXES
                .iter()
                .any(|prefix| env_tmp.starts_with(prefix))
            && path_has_symlink_component(&env_tmp)
            && let Ok(rest) = path.strip_prefix(&env_tmp)
            && let Ok(canonical) = std::fs::canonicalize(&env_tmp)
            && canonical.is_dir()
        {
            return (canonical, rest.to_path_buf());
        }
        let rest = path
            .strip_prefix(Component::RootDir.as_os_str())
            .unwrap_or(path);
        return (PathBuf::from("/"), rest.to_path_buf());
    }
    #[cfg(not(unix))]
    if path.is_absolute() {
        let mut root = PathBuf::new();
        for component in path.components() {
            match component {
                Component::Prefix(prefix) => root.push(prefix.as_os_str()),
                Component::RootDir => root.push(Component::RootDir.as_os_str()),
                _ => break,
            }
        }
        let rest = path.strip_prefix(&root).unwrap_or(path);
        return (root, rest.to_path_buf());
    }
    let _ = Component::CurDir;
    (PathBuf::from("."), path.to_path_buf())
}

#[cfg(unix)]
fn path_has_symlink_component(path: &Path) -> bool {
    let mut cursor = PathBuf::new();
    for component in path.components() {
        cursor.push(component.as_os_str());
        if std::fs::symlink_metadata(&cursor).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return true;
        }
    }
    false
}

/// Create `dir` (and any missing parents) with owner-only `0700` permissions on
/// Unix, walking component by component and refusing symlinks and `..` segments.
pub fn ensure_private_dir(dir: &Path) -> HermesResult<()> {
    use std::path::Component;

    if dir.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "state directory path must not be empty".to_owned(),
        ));
    }

    let (anchor, tail) = split_trusted_os_prefix(dir);
    let mut current = anchor;
    let mut saw_normal = false;
    for component in tail.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(Component::RootDir.as_os_str()),
            Component::CurDir => {
                if current.as_os_str().is_empty() {
                    current.push(Component::CurDir.as_os_str());
                }
            }
            Component::ParentDir => {
                return Err(HermesError::Security(format!(
                    "refusing parent-directory traversal in state directory: {}",
                    dir.display()
                )));
            }
            Component::Normal(part) => {
                saw_normal = true;
                current.push(part);
                ensure_private_dir_component(&current)?;
            }
        }
    }
    if !saw_normal {
        if !current.is_dir() {
            return Err(HermesError::Validation(format!(
                "expected directory, found file: {}",
                dir.display()
            )));
        }
        return Ok(());
    }
    tighten_private_dir_leaf(&current)?;
    Ok(())
}

fn ensure_private_dir_component(path: &Path) -> HermesResult<()> {
    use std::io::ErrorKind;

    match std::fs::symlink_metadata(path) {
        Ok(meta) => validate_existing_dir(path, &meta),
        Err(error) if error.kind() == ErrorKind::NotFound => {
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    let meta = std::fs::symlink_metadata(path)?;
                    validate_existing_dir(path, &meta)
                }
                Err(error) => Err(error.into()),
            }
        }
        Err(error) => Err(error.into()),
    }
}

fn validate_existing_dir(path: &Path, meta: &std::fs::Metadata) -> HermesResult<()> {
    if meta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink state directory: {}",
            path.display()
        )));
    }
    if !meta.is_dir() {
        return Err(HermesError::Validation(format!(
            "expected directory, found file: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Maximum byte length allowed when reading YAML configuration or locale files (1 MiB).
pub(crate) const MAX_YAML_FILE_BYTES: u64 = 1024 * 1024;

/// RAII guard that unlinks a temporary file on drop unless disarmed after a successful rename.
pub(crate) struct TempFileGuard<'a> {
    path: &'a Path,
    armed: bool,
}

impl<'a> TempFileGuard<'a> {
    pub(crate) const fn new(path: &'a Path) -> Self {
        Self { path, armed: true }
    }

    pub(crate) const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(self.path);
        }
    }
}

/// Create a brand-new file at `path` and write `bytes` into it with owner-only
/// `0600` permissions from the very first byte on Unix.
///
/// The file is created with [`std::fs::OpenOptions::create_new`], so callers get an
/// error instead of clobbering an existing file, and the mode is set at creation time
/// (eliminating the `0644 -> 0600` umask race of create-then-chmod). If writing fails
/// (e.g. `ENOSPC`), the newly created file is automatically unlinked.
#[cfg(unix)]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    let mut guard = TempFileGuard::new(path);
    let write_result = file.write_all(bytes);
    drop(file);
    write_result?;
    guard.disarm();
    Ok(())
}

/// Non-Unix fallback for [`write_private_new`] without owner-only mode support.
#[cfg(not(unix))]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;

    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    let mut guard = TempFileGuard::new(path);
    let write_result = file.write_all(bytes);
    drop(file);
    write_result?;
    guard.disarm();
    Ok(())
}

/// Return the exact `(O_NOFOLLOW, O_NONBLOCK)` values for the target ABI.
///
/// Linux does not share one `fcntl.h` flag layout across architectures:
/// `O_NOFOLLOW` is `0o0100000` on arm/aarch64 (and several other ABIs) but
/// `0o0400000` on x86/x86_64, riscv, s390x, and loongarch64. Unknown Unix
/// targets fail compilation instead of falling back to a possibly unsafe flag.
#[cfg(unix)]
const fn unix_open_flag_values() -> (i32, i32) {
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
    const VALUES: (i32, i32) = (0o0400, 0o0004); // O_NOFOLLOW, O_NONBLOCK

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
    const VALUES: (i32, i32) = (0o0_100_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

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
    const VALUES: (i32, i32) = (0o0_400_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o00200); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o40000); // O_NOFOLLOW, O_NONBLOCK

    #[cfg(all(
        target_os = "android",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
    ))]
    const VALUES: (i32, i32) = (0o0_400_000, 0o04000); // O_NOFOLLOW, O_NONBLOCK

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

    VALUES
}

#[cfg(unix)]
const fn unix_nofollow_nonblock_flags() -> i32 {
    let (nofollow, nonblock) = unix_open_flag_values();
    nofollow | nonblock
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

/// Open `path` read-only with `O_NOFOLLOW | O_NONBLOCK` on Unix.
pub(crate) fn open_readonly_nofollow(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_nofollow_nonblock_flags())
            .open(path)
    }
    #[cfg(not(unix))]
    {
        std::fs::File::open(path)
    }
}

/// Open `path` as a regular file without following symlinks or blocking on FIFOs.
///
/// Returns `Ok(None)` when `path` does not exist, and `Err(HermesError::Security)` if
/// `path` is a symlink, non-regular file (unless `skip_dir` is true and it is a directory),
/// or swapped between `symlink_metadata` and `open`.
pub fn open_regular_nofollow(
    path: &Path,
    label: &str,
    skip_dir: bool,
) -> HermesResult<Option<(std::fs::File, std::fs::Metadata)>> {
    use std::io::ErrorKind;

    let lmeta = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if lmeta.file_type().is_symlink() {
        return Err(HermesError::Security(format!(
            "refusing symlink {label}: {}",
            path.display()
        )));
    }
    if lmeta.is_dir() && skip_dir {
        return Ok(None);
    }
    if !lmeta.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    let file = match open_readonly_nofollow(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        #[cfg(unix)]
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink {label}: {}",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    let fmeta = file.metadata()?;
    if !fmeta.is_file() {
        return Err(HermesError::Security(format!(
            "refusing non-regular {label}: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;

        if (fmeta.dev(), fmeta.ino()) != (lmeta.dev(), lmeta.ino()) {
            return Err(HermesError::Security(format!(
                "{label} changed while opening: {}",
                path.display()
            )));
        }
    }
    Ok(Some((file, fmeta)))
}

/// Read up to `max_bytes` of UTF-8 text from a regular, non-symlink file.
pub(crate) fn read_regular_string_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> HermesResult<Option<String>> {
    use std::io::Read as _;

    let Some((file, _meta)) = open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > max_bytes {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {max_bytes}-byte limit: {}",
            path.display()
        )));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        HermesError::Validation(format!(
            "{label} must contain valid UTF-8: {}",
            path.display()
        ))
    })?;
    Ok(Some(text))
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn current_effective_uid() -> Option<u32> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            return rest.split_whitespace().nth(1)?.parse::<u32>().ok();
        }
    }
    None
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
const fn current_effective_uid() -> Option<u32> {
    None
}

#[cfg(unix)]
fn tighten_private_dir_leaf(path: &Path) -> HermesResult<()> {
    use std::io::ErrorKind;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    const EROFS: i32 = 30;

    let file = match open_readonly_nofollow(path) {
        Ok(file) => file,
        Err(err) if is_nofollow_errno(err.raw_os_error()) => {
            return Err(HermesError::Security(format!(
                "refusing symlink state directory: {}",
                path.display()
            )));
        }
        Err(err) => return Err(err.into()),
    };
    let meta = file.metadata()?;
    if !meta.is_dir() {
        return Err(HermesError::Validation(format!(
            "expected directory, found file: {}",
            path.display()
        )));
    }
    let mode = meta.permissions().mode() & 0o777;
    let tightened = mode & 0o700;
    if tightened == mode {
        return Ok(());
    }
    if let Some(euid) = current_effective_uid()
        && meta.uid() != euid
    {
        return Ok(());
    }
    match file.set_permissions(std::fs::Permissions::from_mode(tightened)) {
        Ok(()) => Ok(()),
        Err(err)
            if err.kind() == ErrorKind::PermissionDenied || err.raw_os_error() == Some(EROFS) =>
        {
            Ok(())
        }
        Err(err) => Err(err.into()),
    }
}

#[cfg(not(unix))]
const fn tighten_private_dir_leaf(_path: &Path) -> HermesResult<()> {
    Ok(())
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::{ensure_private_dir, split_trusted_os_prefix};
    use crate::HermesError;

    #[test]
    fn split_trusted_os_prefix_allows_var_run_but_keeps_tempdir_symlinks_in_tail() {
        use std::path::Path;

        let (anchor, rel) = split_trusted_os_prefix(Path::new("/var/run/hermes/offset"));
        assert_eq!(rel, Path::new("hermes/offset"));
        if let Ok(canon) = std::fs::canonicalize("/var/run") {
            assert_eq!(anchor, canon);
            assert!(
                !std::fs::symlink_metadata(&anchor)
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
        }

        // Prefix matching must be component-aware.
        let (other_anchor, other_rel) = split_trusted_os_prefix(Path::new("/var/runtime/x"));
        if let Ok(canon_var) = std::fs::canonicalize("/var") {
            assert_eq!(other_anchor, canon_var);
            assert_eq!(other_rel, Path::new("runtime/x"));
        }

        let root = tempfile::tempdir().unwrap();
        let evil = root.path().join("symlink_dir").join("sub");
        let (tmp_anchor, tmp_rel) = split_trusted_os_prefix(&evil);
        assert!(tmp_rel.ends_with("symlink_dir/sub"));
        assert_ne!(tmp_anchor, evil);
    }

    #[test]
    fn ensure_private_dir_sets_0700_on_intermediate_dirs_and_rejects_symlinks() {
        let root = tempfile::tempdir().unwrap();
        let nested = root.path().join("level1").join("level2").join("leaf");
        ensure_private_dir(&nested).unwrap();

        for dir in [
            root.path().join("level1"),
            root.path().join("level1").join("level2"),
            nested,
        ] {
            let mode = std::fs::symlink_metadata(&dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700, "dir {} had mode {:o}", dir.display(), mode);
        }

        let target = root.path().join("real");
        let link = root.path().join("link");
        std::fs::create_dir(&target).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(matches!(
            ensure_private_dir(&link.join("child").join("grandchild")),
            Err(HermesError::Security(_))
        ));
        assert!(!target.join("child").exists());
        assert!(matches!(
            ensure_private_dir(&root.path().join("level1").join("..").join("escape")),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn ensure_private_dir_tightens_existing_leaf_without_touching_existing_parent() {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("shared-parent");
        let leaf = parent.join("leaf");
        std::fs::create_dir(&parent).unwrap();
        std::fs::create_dir(&leaf).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&leaf, std::fs::Permissions::from_mode(0o755)).unwrap();

        ensure_private_dir(&leaf).unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&parent)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
        assert_eq!(
            std::fs::symlink_metadata(&leaf)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o700
        );

        // write_private_new refuses to clobber an existing file.
        let existing = leaf.join("keep");
        std::fs::write(&existing, b"orig").unwrap();
        assert!(super::write_private_new(&existing, b"new").is_err());
        assert_eq!(std::fs::read(&existing).unwrap(), b"orig");

        // TempFileGuard unlinks when armed and keeps when disarmed.
        let doomed = leaf.join("doomed");
        std::fs::write(&doomed, b"x").unwrap();
        {
            let _guard = super::TempFileGuard::new(&doomed);
        }
        assert!(!doomed.exists());
    }

    #[test]
    fn unix_open_flags_match_target_fcntl_values() {
        let (nofollow, nonblock) = super::unix_open_flag_values();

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
        assert_eq!((nofollow, nonblock), (0o0400, 0o0004));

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
        assert_eq!((nofollow, nonblock), (0o0100000, 0o04000));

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
        assert_eq!((nofollow, nonblock), (0o0_400_000, 0o04000));

        #[cfg(all(target_os = "linux", any(target_arch = "mips", target_arch = "mips64")))]
        assert_eq!((nofollow, nonblock), (0o0400000, 0o00200));

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "sparc", target_arch = "sparc64")
        ))]
        assert_eq!((nofollow, nonblock), (0o0400000, 0o40000));

        #[cfg(all(
            target_os = "android",
            any(target_arch = "x86", target_arch = "x86_64", target_arch = "riscv64")
        ))]
        assert_eq!((nofollow, nonblock), (0o0_400_000, 0o04000));

        assert_eq!(super::unix_nofollow_nonblock_flags(), nofollow | nonblock);
    }

    #[test]
    fn hermes_config_path_applies_only_to_default_profile() {
        const CHILD: &str = "HERMES_CORE_TEST_CONFIG_PATH_PROFILE";
        if std::env::var_os(CHILD).is_some() {
            let base = std::path::Path::new("/tmp/hermes-profile-test-base");
            let override_path = std::env::var("HERMES_CONFIG_PATH").unwrap();
            let default_home = super::HermesHome::resolve(Some(base), None).unwrap();
            let named_home = super::HermesHome::resolve(Some(base), Some("work")).unwrap();
            assert_eq!(
                default_home.config_file(),
                std::path::PathBuf::from(override_path)
            );
            assert_eq!(
                named_home.config_file(),
                base.join("profiles").join("work").join("config.yaml")
            );
            return;
        }
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("paths::tests::hermes_config_path_applies_only_to_default_profile")
            .arg("--exact")
            .env_clear()
            .env(CHILD, "1")
            .env("HERMES_CONFIG_PATH", "/etc/hermes/override.yaml")
            .status()
            .unwrap();
        assert!(status.success());
    }
}
