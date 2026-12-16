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

    /// Path to the configuration file, honoring a nonblank `HERMES_CONFIG_PATH` override.
    pub fn config_file(&self) -> PathBuf {
        std::env::var("HERMES_CONFIG_PATH")
            .ok()
            .map(|path| path.trim().to_owned())
            .filter(|path| !path.is_empty())
            .map_or_else(|| self.root.join("config.yaml"), PathBuf::from)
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
    if !saw_normal && !current.is_dir() {
        return Err(HermesError::Validation(format!(
            "expected directory, found file: {}",
            dir.display()
        )));
    }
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

/// Create a brand-new file at `path` and write `bytes` into it with owner-only
/// `0600` permissions from the very first byte on Unix.
///
/// The file is created with [`std::fs::OpenOptions::create_new`], so callers get an
/// error instead of clobbering an existing file, and the mode is set at creation time
/// (eliminating the `0644 -> 0600` umask race of create-then-chmod).
#[cfg(unix)]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    Ok(())
}

/// Non-Unix fallback for [`write_private_new`] without ownership-only mode support.
#[cfg(not(unix))]
pub(crate) fn write_private_new(path: &Path, bytes: &[u8]) -> HermesResult<()> {
    std::fs::write(path, bytes)?;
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
}
