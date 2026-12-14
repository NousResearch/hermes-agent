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

/// Create `dir` (and parents) with owner-only `0700` permissions on Unix, refusing symlinks.
pub fn ensure_private_dir(dir: &Path) -> HermesResult<()> {
    if let Ok(meta) = std::fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing symlink state directory: {}",
                dir.display()
            )));
        }
        if !meta.is_dir() {
            return Err(HermesError::Validation(format!(
                "expected directory, found file: {}",
                dir.display()
            )));
        }
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))?;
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
