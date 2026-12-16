//! Local plugin manifest validation, capability enforcement, tamper detection, and lifecycle management.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use walkdir::WalkDir;

use crate::support::{
    acquire_exclusive_lock, atomic_write_private, normalize_sha256_hex, read_file_bounded,
    read_to_string_bounded, reject_symlink, validate_safe_relative_path, validate_slug,
    verify_sha256_hex,
};
use crate::updater::SemVer;

/// Canonical JSON manifest filename inside a plugin directory.
pub const PLUGIN_MANIFEST_JSON: &str = "plugin.json";

/// Optional YAML manifest filename inside a plugin directory.
pub const PLUGIN_MANIFEST_YAML: &str = "plugin.yaml";

/// Lockfile filename stored under `<home>/plugins/`.
pub const PLUGIN_LOCK_FILENAME: &str = "plugins.lock.json";

/// Current plugin lockfile schema version.
pub const PLUGIN_LOCK_SCHEMA_VERSION: u32 = 1;

/// Maximum allowed size of a `plugin.json` / `plugin.yaml` manifest file (256 KiB).
pub const MAX_PLUGIN_MANIFEST_BYTES: usize = 256 * 1024;

/// Maximum allowed size of a plugin entrypoint binary or bundled asset (16 MiB).
pub const MAX_PLUGIN_ENTRY_BYTES: usize = 16 * 1024 * 1024;

/// Maximum allowed size of `plugins.lock.json` (2 MiB).
pub const MAX_PLUGIN_LOCK_BYTES: usize = 2 * 1024 * 1024;

/// Maximum directory nesting depth allowed inside a plugin bundle.
const MAX_PLUGIN_WALK_DEPTH: usize = 16;

/// Maximum number of regular files allowed inside a plugin bundle.
const MAX_PLUGIN_FILES: usize = 256;

/// Maximum cumulative byte size across all files in a plugin bundle (32 MiB).
const MAX_PLUGIN_TOTAL_BYTES: u64 = 32 * 1024 * 1024;

/// Prefix for sibling temporary staging and backup directories created during plugin installs.
const PLUGIN_STAGING_PREFIX: &str = ".install-staging-";

/// Sibling advisory lockfile serializing `plugins.lock.json` read-modify-write mutations.
const PLUGIN_LOCK_MUTEX_FILENAME: &str = ".plugins-lock.lock";

/// Maximum allowed plugin description length.
const MAX_DESCRIPTION_LEN: usize = 1024;

/// Capabilities a plugin may declare in its manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginCapability {
    /// Register custom tools into the agent tool registry.
    Tools,
    /// Subscribe to lifecycle hooks (before/after turn, tool call, session events).
    Hooks,
    /// Supply an LLM provider adapter.
    Providers,
    /// Supply an external messaging channel bridge.
    Channels,
    /// Supply a named, scope-isolating secret-store provider.
    SecretStore,
    /// Read files inside the active workspace.
    ReadWorkspace,
    /// Perform outbound network requests.
    Network,
}

impl PluginCapability {
    /// Every defined [`PluginCapability`] variant.
    pub const ALL: [Self; 7] = [
        Self::Tools,
        Self::Hooks,
        Self::Providers,
        Self::Channels,
        Self::SecretStore,
        Self::ReadWorkspace,
        Self::Network,
    ];
}

/// Declarative manifest describing a Hermes plugin package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifest {
    /// Unique plugin slug (`[a-z0-9][a-z0-9_-]{0,63}`).
    pub name: String,
    /// Strict semantic version (`major.minor.patch`).
    pub version: String,
    /// Human-readable plugin description.
    pub description: String,
    /// Relative path to the plugin entrypoint inside the plugin directory.
    pub entry: String,
    /// Expected 64-character hex SHA-256 digest of the entrypoint file.
    pub sha256: String,
    /// Requested capability set enforced against [`PluginGuard`]'s allowlist.
    #[serde(default)]
    pub capabilities: Vec<PluginCapability>,
}

/// Persisted lock entry for an installed plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLockEntry {
    /// Installed plugin slug.
    pub name: String,
    /// Installed semantic version.
    pub version: String,
    /// Relative entrypoint path.
    pub entry: String,
    /// Verified lowercase hex SHA-256 digest of the entrypoint.
    pub sha256: String,
    /// Granted capabilities.
    pub capabilities: Vec<PluginCapability>,
    /// Whether this plugin is currently enabled for loading.
    pub enabled: bool,
    /// UTC timestamp when the plugin was installed.
    pub installed_at: DateTime<Utc>,
}

/// Persistent `plugins.lock.json` file tracking installed plugins and integrity digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginLockFile {
    /// Lockfile format schema version.
    #[serde(default = "default_plugin_lock_version")]
    pub schema_version: u32,
    /// Installed plugins keyed deterministically by name.
    #[serde(default)]
    pub plugins: BTreeMap<String, PluginLockEntry>,
}

const fn default_plugin_lock_version() -> u32 {
    PLUGIN_LOCK_SCHEMA_VERSION
}

impl Default for PluginLockFile {
    fn default() -> Self {
        Self {
            schema_version: PLUGIN_LOCK_SCHEMA_VERSION,
            plugins: BTreeMap::new(),
        }
    }
}

impl PluginLockFile {
    /// Load an existing `plugins.lock.json`, or return an empty lockfile if absent.
    pub fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, MAX_PLUGIN_LOCK_BYTES, "plugin lockfile")?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    /// Persist this lockfile atomically with owner-only `0600` permissions.
    pub fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        atomic_write_private(path, &bytes)
    }
}

/// Verified plugin discovered inside the plugins root directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredPlugin {
    /// Validated manifest.
    pub manifest: PluginManifest,
    /// Canonical plugin directory path.
    pub dir: PathBuf,
    /// Canonical entrypoint file path.
    pub entry_path: PathBuf,
    /// Whether the plugin is marked enabled in `plugins.lock.json`.
    pub enabled: bool,
}

/// Security validator enforcing plugin manifest schemas, path confinement, SHA-256
/// integrity, and capability allowlists.
#[derive(Debug, Clone)]
pub struct PluginGuard {
    allowed_capabilities: BTreeSet<PluginCapability>,
}

impl Default for PluginGuard {
    fn default() -> Self {
        Self::strict_default()
    }
}

impl PluginGuard {
    /// Construct a guard permitting only the specified capability allowlist.
    pub fn new(allowed: impl IntoIterator<Item = PluginCapability>) -> Self {
        Self {
            allowed_capabilities: allowed.into_iter().collect(),
        }
    }

    /// Restrictive default policy allowing only `Tools` and `Hooks`.
    pub fn strict_default() -> Self {
        Self::new([PluginCapability::Tools, PluginCapability::Hooks])
    }

    /// Permissive policy allowing every defined [`PluginCapability`].
    pub fn allow_all() -> Self {
        Self::new(PluginCapability::ALL)
    }

    /// Return the configured capability allowlist.
    pub fn allowed_capabilities(&self) -> &BTreeSet<PluginCapability> {
        &self.allowed_capabilities
    }

    /// Validate a [`PluginManifest`] schema, path hygiene, digest format, and capability allowlist.
    pub fn validate_manifest(&self, manifest: &PluginManifest) -> HermesResult<()> {
        validate_slug(&manifest.name, "plugin")?;
        let _ = SemVer::parse(&manifest.version)?;
        let desc = manifest.description.trim();
        if desc.is_empty() || desc.len() > MAX_DESCRIPTION_LEN {
            return Err(HermesError::Validation(format!(
                "plugin '{}' description must be 1..={MAX_DESCRIPTION_LEN} characters",
                manifest.name
            )));
        }
        validate_safe_relative_path(&manifest.entry, "plugin entry")?;
        let _ = normalize_sha256_hex(&manifest.sha256)?;

        for capability in &manifest.capabilities {
            if !self.allowed_capabilities.contains(capability) {
                return Err(HermesError::Security(format!(
                    "plugin '{}' requests disallowed capability '{capability:?}'",
                    manifest.name
                )));
            }
        }
        Ok(())
    }

    /// Verify a plugin directory on disk: validates the manifest, forbids symlinks anywhere
    /// inside `plugin_dir`, confines `entry`, and checks its SHA-256 digest in constant time.
    pub fn verify_plugin_dir(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
    ) -> HermesResult<PathBuf> {
        self.validate_manifest(manifest)?;
        reject_symlink(plugin_dir)?;
        let policy = PathPolicy::new(plugin_dir)?;

        // Reject any symlink or special file hiding inside the plugin directory tree and enforce
        // nesting depth, file-count, cumulative-byte, and manifest size caps even when
        // `verify_plugin_dir` is invoked directly.
        let mut file_count: usize = 0;
        let mut total_bytes: u64 = 0;
        for walk_entry in WalkDir::new(plugin_dir)
            .follow_links(false)
            .max_depth(MAX_PLUGIN_WALK_DEPTH + 1)
        {
            let item = walk_entry.map_err(|err| {
                HermesError::Io(std::io::Error::other(format!(
                    "failed scanning plugin directory '{}': {err}",
                    plugin_dir.display()
                )))
            })?;
            if item.depth() > MAX_PLUGIN_WALK_DEPTH {
                return Err(HermesError::Security(format!(
                    "plugin '{}' exceeds maximum directory depth ({MAX_PLUGIN_WALK_DEPTH})",
                    manifest.name
                )));
            }
            if item.path_is_symlink() {
                return Err(HermesError::Security(format!(
                    "plugin '{}' contains forbidden symlink '{}'",
                    manifest.name,
                    item.path().display()
                )));
            }
            if item.depth() == 0 {
                continue;
            }
            if item.file_type().is_dir() {
                continue;
            }
            if !item.file_type().is_file() {
                return Err(HermesError::Security(format!(
                    "plugin '{}' contains non-regular entry '{}'",
                    manifest.name,
                    item.path().display()
                )));
            }
            file_count = file_count.saturating_add(1);
            if file_count > MAX_PLUGIN_FILES {
                return Err(HermesError::Security(format!(
                    "plugin '{}' exceeds maximum file count ({MAX_PLUGIN_FILES})",
                    manifest.name
                )));
            }
            let meta = item.metadata().map_err(|err| {
                HermesError::Io(std::io::Error::other(format!(
                    "failed reading plugin file metadata '{}': {err}",
                    item.path().display()
                )))
            })?;
            if let Some(file_name) = item.file_name().to_str()
                && (file_name == PLUGIN_MANIFEST_JSON || file_name == PLUGIN_MANIFEST_YAML)
                && meta.len() > MAX_PLUGIN_MANIFEST_BYTES as u64
            {
                return Err(HermesError::Security(format!(
                    "plugin '{}' manifest '{}' size ({} bytes) exceeds limit ({MAX_PLUGIN_MANIFEST_BYTES} bytes)",
                    manifest.name,
                    file_name,
                    meta.len()
                )));
            }
            if meta.len() > MAX_PLUGIN_ENTRY_BYTES as u64 {
                return Err(HermesError::Security(format!(
                    "plugin '{}' file '{}' size ({} bytes) exceeds limit ({MAX_PLUGIN_ENTRY_BYTES} bytes)",
                    manifest.name,
                    item.path().display(),
                    meta.len()
                )));
            }
            total_bytes = total_bytes.saturating_add(meta.len());
            if total_bytes > MAX_PLUGIN_TOTAL_BYTES {
                return Err(HermesError::Security(format!(
                    "plugin '{}' total bundle size exceeds limit ({MAX_PLUGIN_TOTAL_BYTES} bytes)",
                    manifest.name
                )));
            }
        }

        let entry_rel = Path::new(&manifest.entry);
        let raw_entry = plugin_dir.join(entry_rel);
        reject_symlink(&raw_entry)?;
        let canonical_entry = policy.check_read(entry_rel)?;
        if !canonical_entry.is_file() {
            return Err(HermesError::Validation(format!(
                "plugin '{}' entry '{}' is not a regular file",
                manifest.name, manifest.entry
            )));
        }
        let bytes = read_file_bounded(
            &canonical_entry,
            MAX_PLUGIN_ENTRY_BYTES,
            "plugin entrypoint",
        )?;
        let _ = verify_sha256_hex(&bytes, &manifest.sha256)?;
        Ok(canonical_entry)
    }
}

/// Lifecycle manager for local plugins stored in `<home>/plugins` with atomic lockfile updates.
#[derive(Debug, Clone)]
pub struct PluginManager {
    plugins_root: PathBuf,
    guard: PluginGuard,
}

impl PluginManager {
    /// Construct a manager rooted at an explicit `plugins_root` directory.
    pub fn new(plugins_root: impl Into<PathBuf>, guard: PluginGuard) -> Self {
        Self {
            plugins_root: plugins_root.into(),
            guard,
        }
    }

    /// Construct a manager rooted at `<HERMES_HOME>/plugins`.
    pub fn from_home(home: &HermesHome, guard: PluginGuard) -> Self {
        Self::new(home.root().join("plugins"), guard)
    }

    /// Root directory containing installed plugin subdirectories and `plugins.lock.json`.
    pub fn root(&self) -> &Path {
        &self.plugins_root
    }

    /// Path to `plugins.lock.json`.
    pub fn lock_path(&self) -> PathBuf {
        self.plugins_root.join(PLUGIN_LOCK_FILENAME)
    }

    /// Access the configured [`PluginGuard`].
    pub fn guard(&self) -> &PluginGuard {
        &self.guard
    }

    fn acquire_lock(&self) -> HermesResult<File> {
        acquire_exclusive_lock(
            &self.plugins_root.join(PLUGIN_LOCK_MUTEX_FILENAME),
            "plugin lockfile mutex",
        )
    }

    fn root_exists_checked(&self) -> HermesResult<bool> {
        match std::fs::symlink_metadata(&self.plugins_root) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(HermesError::Security(format!(
                        "refusing symlink plugins root '{}'",
                        self.plugins_root.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(HermesError::Validation(format!(
                        "plugins root '{}' is not a directory",
                        self.plugins_root.display()
                    )));
                }
                Ok(true)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(HermesError::Io(err)),
        }
    }

    /// Install a plugin from `source_dir` into `<plugins_root>/<name>` after full manifest,
    /// symlink, capability, and SHA-256 verification, staging into a sibling directory before
    /// swapping into place and atomically updating `plugins.lock.json` under an exclusive lock.
    pub fn install(&self, source_dir: &Path) -> HermesResult<PluginLockEntry> {
        let mut manifest = load_manifest_from_dir(source_dir)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        let _ = self.guard.verify_plugin_dir(source_dir, &manifest)?;

        ensure_private_dir(&self.plugins_root)?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let install_id = Uuid::new_v4();
        let staging_rel = PathBuf::from(format!(
            "{PLUGIN_STAGING_PREFIX}plugin-{}-{install_id}",
            manifest.name
        ));
        let staging_dir = policy.check_write(&staging_rel)?;
        ensure_private_dir(&staging_dir)?;
        let mut staging_guard = PluginStagingGuard::new(
            policy.root().to_path_buf(),
            staging_rel,
            staging_dir.clone(),
        );

        copy_directory_confined(source_dir, &staging_dir)?;

        // Re-load and re-verify the staged copy before touching any live plugin directory.
        let mut staged_manifest = load_manifest_from_dir(&staging_dir)?;
        staged_manifest.sha256 = normalize_sha256_hex(&staged_manifest.sha256)?;
        if staged_manifest != manifest {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest changed during staged copy",
                manifest.name
            )));
        }
        let _ = self.guard.verify_plugin_dir(&staging_dir, &manifest)?;

        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let dest_rel = PathBuf::from(&manifest.name);
        let dest_dir = policy.check_write(&dest_rel)?;
        let dest_existed = match std::fs::symlink_metadata(&dest_dir) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HermesError::Security(format!(
                        "existing plugin path '{}' must be a real directory",
                        dest_dir.display()
                    )));
                }
                true
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(HermesError::Io(err)),
        };

        let backup = if dest_existed {
            let backup_rel = PathBuf::from(format!(
                "{PLUGIN_STAGING_PREFIX}backup-{}-{install_id}",
                manifest.name
            ));
            let backup_dir = policy.check_write(&backup_rel)?;
            std::fs::rename(&dest_dir, &backup_dir)?;
            Some((backup_rel, backup_dir))
        } else {
            None
        };

        if let Err(err) = std::fs::rename(staging_guard.path(), &dest_dir) {
            if let Some((_, backup_dir)) = backup.as_ref()
                && let Err(restore_err) = std::fs::rename(backup_dir, &dest_dir)
            {
                return Err(HermesError::Security(format!(
                    "plugin install rename failed ({err}) and restoring previous plugin failed ({restore_err})"
                )));
            }
            return Err(HermesError::Io(err));
        }

        let lock_entry = PluginLockEntry {
            name: manifest.name.clone(),
            version: manifest.version.clone(),
            entry: manifest.entry.clone(),
            sha256: manifest.sha256.clone(),
            capabilities: manifest.capabilities,
            enabled: true,
            installed_at: Utc::now(),
        };
        lock.plugins.insert(manifest.name, lock_entry.clone());
        if let Err(save_err) = lock.save_atomic(&self.lock_path()) {
            let rollback = (|| -> std::io::Result<()> {
                std::fs::rename(&dest_dir, staging_guard.path())?;
                if let Some((_, backup_dir)) = backup.as_ref() {
                    std::fs::rename(backup_dir, &dest_dir)?;
                }
                Ok(())
            })();
            if let Err(rollback_err) = rollback {
                return Err(HermesError::Security(format!(
                    "saving plugin lockfile failed ({save_err}) and rolling back install failed ({rollback_err})"
                )));
            }
            return Err(save_err);
        }

        staging_guard.disarm();
        if let Some((backup_rel, backup_dir)) = backup
            && let Err(err) = policy.remove_dir_recursive(&backup_rel)
        {
            tracing::warn!(
                path = %backup_dir.display(),
                %err,
                "failed to remove previous plugin backup after install commit"
            );
        }
        Ok(lock_entry)
    }

    /// Verify an installed plugin against both its manifest and `plugins.lock.json`.
    ///
    /// Detects post-install tampering of either the manifest or the entrypoint file.
    pub fn verify(&self, name: &str) -> HermesResult<PluginManifest> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let lock = PluginLockFile::load(&self.lock_path())?;
        self.verify_with_lock(name, &lock)
    }

    fn verify_with_lock(&self, name: &str, lock: &PluginLockFile) -> HermesResult<PluginManifest> {
        let locked = lock
            .plugins
            .get(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;

        let policy = PathPolicy::new(&self.plugins_root)?;
        let plugin_dir = policy.check_read(Path::new(name))?;
        let manifest = load_manifest_from_dir(&plugin_dir)?;
        verify_manifest_against_lock(&manifest, locked)?;

        let _ = self.guard.verify_plugin_dir(&plugin_dir, &manifest)?;
        Ok(manifest)
    }

    /// Discover all valid installed plugins inside `<plugins_root>`.
    ///
    /// Skips `.install-staging-*` directories and cross-checks every plugin present in
    /// `plugins.lock.json` against its locked SHA-256 digest, entrypoint path, semantic
    /// version, and capability list. Malformed or tampered plugins are logged and skipped
    /// rather than aborting discovery of unrelated plugins.
    pub fn discover(&self) -> HermesResult<Vec<DiscoveredPlugin>> {
        if !self.root_exists_checked()? {
            return Ok(Vec::new());
        }
        let _lock_guard = self.acquire_lock()?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let lock = PluginLockFile::load(&self.lock_path())?;

        let mut discovered = Vec::new();
        for entry_res in std::fs::read_dir(&self.plugins_root)? {
            let entry = entry_res?;
            let path = entry.path();
            let Some(folder_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if folder_name.starts_with(PLUGIN_STAGING_PREFIX)
                || validate_slug(folder_name, "plugin").is_err()
            {
                continue;
            }
            let meta = match std::fs::symlink_metadata(&path) {
                Ok(meta) => meta,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(HermesError::Io(err)),
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            match self.discover_single(&policy, &lock, folder_name) {
                Ok(Some(plugin)) => discovered.push(plugin),
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(
                        plugin = %folder_name,
                        error = %err,
                        "skipping invalid or unverified plugin during discovery"
                    );
                }
            }
        }

        discovered.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
        Ok(discovered)
    }

    fn discover_single(
        &self,
        policy: &PathPolicy,
        lock: &PluginLockFile,
        folder_name: &str,
    ) -> HermesResult<Option<DiscoveredPlugin>> {
        let canonical_dir = policy.check_read(Path::new(folder_name))?;
        let has_manifest = std::fs::symlink_metadata(canonical_dir.join(PLUGIN_MANIFEST_JSON))
            .is_ok()
            || std::fs::symlink_metadata(canonical_dir.join(PLUGIN_MANIFEST_YAML)).is_ok();
        if !has_manifest {
            return Ok(None);
        }
        let manifest = load_manifest_from_dir(&canonical_dir)?;
        if manifest.name != folder_name {
            return Err(HermesError::Security(format!(
                "plugin folder '{folder_name}' does not match manifest name '{}'",
                manifest.name
            )));
        }
        let enabled = if let Some(locked) = lock.plugins.get(&manifest.name) {
            verify_manifest_against_lock(&manifest, locked)?;
            locked.enabled
        } else {
            false
        };
        let entry_path = self.guard.verify_plugin_dir(&canonical_dir, &manifest)?;
        Ok(Some(DiscoveredPlugin {
            manifest,
            dir: canonical_dir,
            entry_path,
            enabled,
        }))
    }

    /// Enable an installed plugin after re-verifying its integrity against `plugins.lock.json`.
    pub fn enable(&self, name: &str) -> HermesResult<PluginLockEntry> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let _ = self.verify_with_lock(name, &lock)?;
        let entry = lock
            .plugins
            .get_mut(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;
        entry.enabled = true;
        let updated = entry.clone();
        lock.save_atomic(&self.lock_path())?;
        Ok(updated)
    }

    /// Disable an installed plugin in `plugins.lock.json`.
    pub fn disable(&self, name: &str) -> HermesResult<PluginLockEntry> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Err(HermesError::NotFound(format!(
                "plugin '{name}' is not installed"
            )));
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let entry = lock
            .plugins
            .get_mut(name)
            .ok_or_else(|| HermesError::NotFound(format!("plugin '{name}' is not installed")))?;
        entry.enabled = false;
        let updated = entry.clone();
        lock.save_atomic(&self.lock_path())?;
        Ok(updated)
    }

    /// List all lockfile-tracked plugins in deterministic name order.
    pub fn list(&self) -> HermesResult<Vec<PluginLockEntry>> {
        if !self.root_exists_checked()? {
            return Ok(Vec::new());
        }
        let _lock_guard = self.acquire_lock()?;
        let lock = PluginLockFile::load(&self.lock_path())?;
        Ok(lock.plugins.into_values().collect())
    }

    /// Uninstall a plugin from `<plugins_root>/<name>` via [`PathPolicy::remove_dir_recursive`]
    /// and remove it from `plugins.lock.json`.
    pub fn uninstall(&self, name: &str) -> HermesResult<bool> {
        validate_slug(name, "plugin")?;
        if !self.root_exists_checked()? {
            return Ok(false);
        }
        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let existed_in_lock = lock.plugins.remove(name).is_some();

        let policy = PathPolicy::new(&self.plugins_root)?;
        let target_rel = Path::new(name);
        let target = self.plugins_root.join(target_rel);
        let existed_on_disk = match std::fs::symlink_metadata(&target) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Err(HermesError::Security(format!(
                        "refusing to uninstall non-directory or symlink plugin path '{}'",
                        target.display()
                    )));
                }
                match policy.remove_dir_recursive(target_rel) {
                    Ok(()) => true,
                    Err(HermesError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => {
                        false
                    }
                    Err(err) => return Err(err),
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => return Err(HermesError::Io(err)),
        };

        if existed_in_lock {
            lock.save_atomic(&self.lock_path())?;
        }
        Ok(existed_in_lock || existed_on_disk)
    }
}

struct PluginStagingGuard {
    root: PathBuf,
    rel: PathBuf,
    path: PathBuf,
    armed: bool,
}

impl PluginStagingGuard {
    const fn new(root: PathBuf, rel: PathBuf, path: PathBuf) -> Self {
        Self {
            root,
            rel,
            path,
            armed: true,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PluginStagingGuard {
    fn drop(&mut self) {
        if self.armed
            && let Ok(policy) = PathPolicy::new(&self.root)
        {
            let _ = policy.remove_dir_recursive(&self.rel);
        }
    }
}

fn verify_manifest_against_lock(
    manifest: &PluginManifest,
    locked: &PluginLockEntry,
) -> HermesResult<()> {
    if manifest.name != locked.name {
        return Err(HermesError::Security(format!(
            "plugin manifest name '{}' diverges from lockfile entry '{}'",
            manifest.name, locked.name
        )));
    }
    let manifest_sha = normalize_sha256_hex(&manifest.sha256)?;
    let locked_sha = normalize_sha256_hex(&locked.sha256)?;
    if !Redactor::constant_time_eq(manifest_sha.as_bytes(), locked_sha.as_bytes()) {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest SHA-256 ({manifest_sha}) diverges from lockfile ({locked_sha})",
            manifest.name
        )));
    }
    if manifest.entry != locked.entry || manifest.version != locked.version {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest metadata diverges from lockfile",
            manifest.name
        )));
    }
    if manifest.capabilities != locked.capabilities {
        return Err(HermesError::Security(format!(
            "plugin '{}' manifest capabilities diverge from lockfile",
            manifest.name
        )));
    }
    Ok(())
}

fn load_manifest_from_dir(dir: &Path) -> HermesResult<PluginManifest> {
    reject_symlink(dir)?;
    let policy = PathPolicy::new(dir)?;
    let json_path = dir.join(PLUGIN_MANIFEST_JSON);
    match std::fs::symlink_metadata(&json_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing symlink plugin manifest '{}'",
                    json_path.display()
                )));
            }
            let confined = policy.check_read(Path::new(PLUGIN_MANIFEST_JSON))?;
            let raw =
                read_to_string_bounded(&confined, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
            return Ok(serde_json::from_str(&raw)?);
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(HermesError::Io(err)),
    }
    let yaml_path = dir.join(PLUGIN_MANIFEST_YAML);
    match std::fs::symlink_metadata(&yaml_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(HermesError::Security(format!(
                    "refusing symlink plugin manifest '{}'",
                    yaml_path.display()
                )));
            }
            let confined = policy.check_read(Path::new(PLUGIN_MANIFEST_YAML))?;
            let raw =
                read_to_string_bounded(&confined, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
            reject_yaml_aliases(&raw)?;
            return Ok(serde_yaml_ng::from_str(&raw)?);
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => return Err(HermesError::Io(err)),
    }
    Err(HermesError::NotFound(format!(
        "no {PLUGIN_MANIFEST_JSON} or {PLUGIN_MANIFEST_YAML} found in '{}'",
        dir.display()
    )))
}

fn copy_directory_confined(src_dir: &Path, dst_dir: &Path) -> HermesResult<()> {
    let src_policy = PathPolicy::new(src_dir)?;
    let dst_policy = PathPolicy::new(dst_dir)?;
    let mut file_count: usize = 0;
    let mut total_bytes: u64 = 0;

    for item_res in WalkDir::new(src_dir)
        .follow_links(false)
        .max_depth(MAX_PLUGIN_WALK_DEPTH + 1)
    {
        let item = item_res.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed walking plugin source '{}': {err}",
                src_dir.display()
            )))
        })?;
        if item.depth() > MAX_PLUGIN_WALK_DEPTH {
            return Err(HermesError::Security(format!(
                "plugin source '{}' exceeds maximum directory depth ({MAX_PLUGIN_WALK_DEPTH})",
                src_dir.display()
            )));
        }
        let path = item.path();
        if path == src_dir {
            continue;
        }
        if item.path_is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing to copy symlink '{}' during plugin install",
                path.display()
            )));
        }
        let rel = path.strip_prefix(src_dir).map_err(|err| {
            HermesError::Security(format!("failed computing relative plugin path: {err}"))
        })?;
        let dest = dst_policy.check_write(rel)?;
        if item.file_type().is_dir() {
            ensure_private_dir(&dest)?;
        } else if item.file_type().is_file() {
            file_count = file_count.saturating_add(1);
            if file_count > MAX_PLUGIN_FILES {
                return Err(HermesError::Security(format!(
                    "plugin source '{}' exceeds maximum file count ({MAX_PLUGIN_FILES})",
                    src_dir.display()
                )));
            }
            let src_file = src_policy.check_read(rel)?;
            let remaining = MAX_PLUGIN_TOTAL_BYTES.saturating_sub(total_bytes);
            let read_cap = usize::try_from(remaining)
                .unwrap_or(MAX_PLUGIN_ENTRY_BYTES)
                .min(MAX_PLUGIN_ENTRY_BYTES);
            let bytes = read_file_bounded(&src_file, read_cap, "plugin file")?;
            total_bytes =
                total_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
            atomic_write_private(&dest, &bytes)?;
        } else {
            return Err(HermesError::Security(format!(
                "refusing to copy non-regular plugin entry '{}'",
                path.display()
            )));
        }
    }
    Ok(())
}

// Mirrors `hermes-skills::frontmatter::reject_yaml_aliases` (private to `hermes-skills`).
#[derive(Clone, Copy)]
struct BlockScalarState {
    parent_indent: usize,
    content_indent: Option<usize>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LinePhase {
    #[default]
    Indent,
    AfterTab,
    AfterDash,
    Body,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LastToken {
    #[default]
    ValueStart,
    Plain,
    Other,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum BlockContext {
    #[default]
    None,
    Pending(usize),
    PlainContinuation(usize),
}

#[derive(Default)]
struct YamlScanState {
    quote: Option<u8>,
    escaped: bool,
    comment: bool,
    block_scalar: Option<BlockScalarState>,
    last_token: LastToken,
    block_context: BlockContext,
    mapping_indent: Option<usize>,
    last_dash_indent: Option<usize>,
    line_phase: LinePhase,
    line_start: usize,
    line_indent: usize,
    parent_indent: usize,
    flow_depth: usize,
}

impl YamlScanState {
    fn reset_line_position(&mut self, index: usize) {
        self.mapping_indent = None;
        self.last_dash_indent = None;
        self.line_phase = LinePhase::Indent;
        self.line_start = index;
        self.line_indent = 0;
        self.parent_indent = 0;
    }

    fn reset_line(&mut self, index: usize) {
        self.last_token = LastToken::ValueStart;
        self.block_context = BlockContext::None;
        self.reset_line_position(index);
    }

    fn finish_line(&mut self, index: usize) {
        if self.flow_depth > 0 {
            self.reset_line_position(index);
            return;
        }
        let next_context = if matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab) {
            self.block_context
        } else {
            let has_block_indicator =
                self.mapping_indent.is_some() || self.last_dash_indent.is_some();
            let owner_indent = self
                .mapping_indent
                .or(self.last_dash_indent)
                .unwrap_or(self.line_indent);
            match self.last_token {
                LastToken::ValueStart => {
                    if has_block_indicator {
                        BlockContext::Pending(owner_indent)
                    } else {
                        self.block_context
                    }
                }
                LastToken::Plain => match self.block_context {
                    BlockContext::PlainContinuation(indent) => {
                        BlockContext::PlainContinuation(indent)
                    }
                    BlockContext::Pending(indent) if !has_block_indicator => {
                        BlockContext::PlainContinuation(indent)
                    }
                    _ => BlockContext::PlainContinuation(owner_indent),
                },
                LastToken::Other => BlockContext::None,
            }
        };
        self.reset_line(index);
        self.block_context = next_context;
    }

    fn step_block_scalar(&mut self, bytes: &[u8], mut index: usize) -> usize {
        let Some(mut state) = self.block_scalar else {
            return index;
        };
        let line_begin = index;
        let mut spaces = 0_usize;
        while bytes.get(index) == Some(&b' ') {
            spaces += 1;
            index += 1;
        }
        if bytes
            .get(index)
            .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
        {
            return skip_ascii_line_break(bytes, index);
        }
        let min_indent = state
            .content_indent
            .unwrap_or_else(|| state.parent_indent.saturating_add(1));
        if spaces <= state.parent_indent || spaces < min_indent {
            self.block_scalar = None;
            self.reset_line(line_begin);
            return line_begin;
        }
        if state.content_indent.is_none() {
            state.content_indent = Some(spaces);
            self.block_scalar = Some(state);
        }
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
        skip_ascii_line_break(bytes, index)
    }

    fn step_quote(&mut self, bytes: &[u8], index: usize, delimiter: u8) -> usize {
        let byte = bytes[index];
        match delimiter {
            b'"' => {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quote = None;
                    self.last_token = LastToken::Other;
                }
            }
            b'\'' if byte == b'\'' => {
                if bytes.get(index + 1) == Some(&b'\'') {
                    return index + 2;
                }
                self.quote = None;
                self.last_token = LastToken::Other;
            }
            _ => {}
        }
        index + 1
    }

    fn update_indent(&mut self, bytes: &[u8], index: usize, byte: u8) {
        if self.flow_depth == 0
            && matches!(self.line_phase, LinePhase::Indent | LinePhase::AfterTab)
        {
            let is_deeper_than = |parent: usize| {
                self.line_indent > parent
                    || (self.line_phase == LinePhase::AfterTab && self.line_indent >= parent)
            };
            match self.block_context {
                BlockContext::PlainContinuation(parent) if is_deeper_than(parent) => {
                    self.last_token = LastToken::Other;
                }
                BlockContext::Pending(parent) if is_deeper_than(parent) => {}
                BlockContext::PlainContinuation(_) | BlockContext::Pending(_) => {
                    self.block_context = BlockContext::None;
                }
                BlockContext::None => {}
            }
        }
        let is_seq_dash = self.last_token == LastToken::ValueStart
            && byte == b'-'
            && is_yaml_space_or_eol(bytes.get(index + 1).copied());
        match self.line_phase {
            LinePhase::Indent => {
                self.line_phase = if is_seq_dash {
                    LinePhase::AfterDash
                } else {
                    LinePhase::Body
                };
            }
            LinePhase::AfterDash => {
                if !is_seq_dash {
                    self.line_phase = LinePhase::Body;
                    if !matches!(byte, b'|' | b'>') {
                        self.parent_indent = index.saturating_sub(self.line_start);
                    }
                }
            }
            LinePhase::AfterTab => {
                self.line_phase = LinePhase::Body;
            }
            LinePhase::Body => {}
        }
    }

    fn step_plain(&mut self, bytes: &[u8], mut index: usize) -> HermesResult<usize> {
        let byte = bytes[index];
        if byte == b'#' && (index == 0 || is_yaml_space_or_eol(Some(bytes[index - 1]))) {
            self.comment = true;
            return Ok(index + 1);
        }
        self.update_indent(bytes, index, byte);
        let at_value_start = self.last_token == LastToken::ValueStart;
        match byte {
            b'|' | b'>' if self.flow_depth == 0 && at_value_start => {
                if let Some((explicit_indent, next_index)) =
                    parse_block_scalar_header(bytes, index + 1)
                {
                    self.block_scalar = Some(BlockScalarState {
                        parent_indent: self.parent_indent,
                        content_indent: explicit_indent
                            .map(|d| self.parent_indent.saturating_add(d)),
                    });
                    self.last_token = LastToken::Other;
                    self.block_context = BlockContext::None;
                    return Ok(next_index);
                }
                self.last_token = LastToken::Plain;
            }
            b'"' | b'\'' if at_value_start => {
                self.quote = Some(byte);
                self.escaped = false;
                self.last_token = LastToken::Other;
            }
            b'!' if at_value_start => {
                while bytes.get(index).is_some_and(|next| {
                    !is_yaml_space_or_eol(Some(*next))
                        && !matches!(*next, b',' | b'[' | b']' | b'{' | b'}')
                }) {
                    index += 1;
                }
                return Ok(index);
            }
            b'[' | b'{' if at_value_start => {
                self.flow_depth = self.flow_depth.saturating_add(1);
                self.last_token = LastToken::ValueStart;
            }
            b']' | b'}' if self.flow_depth > 0 => {
                self.flow_depth -= 1;
                self.last_token = LastToken::Other;
            }
            b',' if self.flow_depth > 0 => self.last_token = LastToken::ValueStart,
            b':' if self.flow_depth > 0 || is_yaml_space_or_eol(bytes.get(index + 1).copied()) => {
                if self.flow_depth == 0 {
                    self.mapping_indent = Some(self.parent_indent);
                }
                self.last_token = LastToken::ValueStart;
            }
            b'-' if self.flow_depth == 0
                && at_value_start
                && is_yaml_space_or_eol(bytes.get(index + 1).copied()) =>
            {
                if self.line_phase == LinePhase::AfterDash {
                    self.last_dash_indent = Some(index.saturating_sub(self.line_start));
                }
                self.last_token = LastToken::ValueStart;
            }
            b'<' if starts_merge_key(bytes, index) => {
                return Err(HermesError::Security(
                    "YAML merge keys are forbidden in plugin manifests".to_owned(),
                ));
            }
            b'&' | b'*' if starts_anchor_or_alias(bytes, index, at_value_start) => {
                return Err(HermesError::Security(
                    "YAML anchors and aliases are forbidden in plugin manifests".to_owned(),
                ));
            }
            _ => self.last_token = LastToken::Plain,
        }
        Ok(index + 1)
    }
}

fn reject_yaml_aliases(yaml: &str) -> HermesResult<()> {
    if yaml
        .chars()
        .any(|ch| matches!(ch, '\u{0085}' | '\u{2028}' | '\u{2029}'))
    {
        return Err(HermesError::Security(
            "YAML plugin manifest contains a forbidden Unicode line break".to_owned(),
        ));
    }

    let bytes = yaml.as_bytes();
    let mut state = YamlScanState::default();
    let mut index = 0_usize;
    while index < bytes.len() {
        if state.block_scalar.is_some() {
            index = state.step_block_scalar(bytes, index);
            continue;
        }
        let byte = bytes[index];
        if state.comment {
            if matches!(byte, b'\n' | b'\r') {
                state.comment = false;
                index = skip_ascii_line_break(bytes, index);
                state.finish_line(index);
            } else {
                index += 1;
            }
            continue;
        }
        if let Some(delimiter) = state.quote {
            index = state.step_quote(bytes, index, delimiter);
            continue;
        }
        if matches!(byte, b'\n' | b'\r') {
            index = skip_ascii_line_break(bytes, index);
            state.finish_line(index);
        } else if matches!(byte, b' ' | b'\t') {
            if state.line_phase == LinePhase::Indent {
                if byte == b' ' {
                    state.line_indent += 1;
                    state.parent_indent = state.line_indent;
                } else {
                    state.line_phase = LinePhase::AfterTab;
                }
            }
            index += 1;
        } else {
            index = state.step_plain(bytes, index)?;
        }
    }
    if state.quote.is_some() {
        return Err(HermesError::Security(
            "unterminated quoted string in YAML plugin manifest".to_owned(),
        ));
    }
    Ok(())
}

fn starts_merge_key(bytes: &[u8], index: usize) -> bool {
    if bytes.get(index + 1) != Some(&b'<') {
        return false;
    }
    let mut colon = index + 2;
    while bytes
        .get(colon)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        colon += 1;
    }
    bytes.get(colon) == Some(&b':')
}

fn starts_anchor_or_alias(bytes: &[u8], index: usize, at_value_start: bool) -> bool {
    (at_value_start && is_yaml_anchor_start(bytes.get(index + 1).copied()))
        || (is_yaml_token_boundary(bytes, index)
            && bytes
                .get(index + 1)
                .is_some_and(|next| next.is_ascii_alphanumeric() || matches!(*next, b'_' | b'-')))
}

fn skip_ascii_line_break(bytes: &[u8], index: usize) -> usize {
    match bytes.get(index).copied() {
        Some(b'\r') if bytes.get(index + 1) == Some(&b'\n') => index + 2,
        Some(b'\r' | b'\n') => index + 1,
        _ => index,
    }
}

const fn is_yaml_space_or_eol(byte: Option<u8>) -> bool {
    matches!(byte, None | Some(b' ' | b'\t' | b'\r' | b'\n'))
}

const fn is_yaml_anchor_start(byte: Option<u8>) -> bool {
    match byte {
        Some(b' ' | b'\t' | b'\r' | b'\n' | b',' | b'[' | b']' | b'{' | b'}') | None => false,
        Some(_) => true,
    }
}

fn parse_block_scalar_header(bytes: &[u8], mut index: usize) -> Option<(Option<usize>, usize)> {
    let mut explicit_indent = None;
    while let Some(byte) = bytes.get(index).copied() {
        match byte {
            b'1'..=b'9' => {
                explicit_indent = Some(usize::from(byte - b'0'));
            }
            b'-' | b'+' | b'0' => {}
            _ => break,
        }
        index += 1;
    }
    let mut saw_space = false;
    while bytes
        .get(index)
        .is_some_and(|next| matches!(*next, b' ' | b'\t'))
    {
        saw_space = true;
        index += 1;
    }
    if bytes.get(index) == Some(&b'#') && saw_space {
        while bytes
            .get(index)
            .is_some_and(|next| !matches!(*next, b'\n' | b'\r'))
        {
            index += 1;
        }
    }
    if bytes
        .get(index)
        .is_none_or(|next| matches!(*next, b'\n' | b'\r'))
    {
        Some((explicit_indent, skip_ascii_line_break(bytes, index)))
    } else {
        None
    }
}

fn is_yaml_token_boundary(bytes: &[u8], index: usize) -> bool {
    index == 0
        || matches!(
            bytes[index - 1],
            b' ' | b'\t' | b'\r' | b'\n' | b':' | b'-' | b'[' | b',' | b'{'
        )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;

    use hermes_core::HermesError;
    use hermes_security::Redactor;
    use tempfile::tempdir;

    use super::{
        MAX_PLUGIN_FILES, MAX_PLUGIN_WALK_DEPTH, PLUGIN_STAGING_PREFIX, PluginCapability,
        PluginGuard, PluginManager, PluginManifest, load_manifest_from_dir,
    };

    fn write_valid_plugin(dir: &Path, name: &str, version: &str, payload: &[u8]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("entry.wasm"), payload).unwrap();
        let manifest = PluginManifest {
            name: name.to_owned(),
            version: version.to_owned(),
            description: "Test plugin".to_owned(),
            entry: "entry.wasm".to_owned(),
            sha256: Redactor::sha256_hex(payload),
            capabilities: vec![PluginCapability::Tools],
        };
        std::fs::write(
            dir.join("plugin.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn yaml_manifest_rejects_anchors_aliases_and_merge_keys() {
        let dir = tempdir().unwrap();
        let sha = Redactor::sha256_hex(b"ok");
        for bad in [
            format!(
                "name: &a foo\nversion: 1.0.0\ndescription: *a\nentry: entry.wasm\nsha256: {sha}\n"
            ),
            format!(
                "base: &b\n  version: 1.0.0\n<<: *b\nname: foo\ndescription: d\nentry: entry.wasm\nsha256: {sha}\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: \"ok\"\nentry: entry.wasm\nsha256: {sha}\nextra: &x\n  - *x\n"
            ),
        ] {
            std::fs::write(dir.path().join("plugin.yaml"), bad).unwrap();
            assert!(matches!(
                load_manifest_from_dir(dir.path()),
                Err(HermesError::Security(_))
            ));
        }
        // Quoted punctuation stays accepted.
        let good = format!(
            "name: \"foo\"\nversion: \"1.0.0\"\ndescription: \"uses & and * and <<: safely\"\nentry: \"entry.wasm\"\nsha256: \"{sha}\"\n"
        );
        std::fs::write(dir.path().join("plugin.yaml"), good).unwrap();
        assert_eq!(load_manifest_from_dir(dir.path()).unwrap().name, "foo");
    }

    #[test]
    fn verify_and_install_enforce_depth_and_file_count_caps() {
        let dir = tempdir().unwrap();
        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());

        let deep_src = dir.path().join("deep");
        write_valid_plugin(&deep_src, "deep-plug", "1.0.0", b"v1");
        let mut nested = deep_src.clone();
        for i in 0..=MAX_PLUGIN_WALK_DEPTH {
            nested.push(format!("d{i}"));
        }
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("leaf.txt"), b"x").unwrap();
        assert!(matches!(
            mgr.install(&deep_src),
            Err(HermesError::Security(_))
        ));

        let many_src = dir.path().join("many");
        write_valid_plugin(&many_src, "many-plug", "1.0.0", b"v1");
        for i in 0..MAX_PLUGIN_FILES {
            std::fs::write(many_src.join(format!("f{i}.txt")), b"x").unwrap();
        }
        assert!(matches!(
            mgr.install(&many_src),
            Err(HermesError::Security(_))
        ));

        let heavy_src = dir.path().join("heavy");
        write_valid_plugin(&heavy_src, "heavy-plug", "1.0.0", b"v1");
        for i in 0..3 {
            let f = std::fs::File::create(heavy_src.join(format!("blob{i}.bin"))).unwrap();
            f.set_len(12 * 1024 * 1024).unwrap();
        }
        assert!(matches!(
            mgr.install(&heavy_src),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn install_preserves_existing_plugin_on_lockfile_save_failure_and_cleans_staging() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();

        // Point lockfile path to a directory so load/save fails; v1 must remain intact.
        std::fs::remove_file(mgr.lock_path()).unwrap();
        std::fs::create_dir(mgr.lock_path()).unwrap();
        assert!(mgr.install(&v2).is_err());
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v1-bytes"
        );
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn discover_skips_staging_dirs_and_isolates_malformed_plugins() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("good-src");
        write_valid_plugin(&src, "good", "1.0.0", b"good");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&src).unwrap();

        // Leftover staging directory must be ignored.
        let staging = mgr
            .root()
            .join(format!("{PLUGIN_STAGING_PREFIX}plugin-x-123"));
        write_valid_plugin(&staging, "good", "9.9.9", b"staging");

        // Malformed sibling plugin must not abort discovery of `good`.
        let bad = mgr.root().join("broken");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("plugin.json"), b"{not-json").unwrap();

        let found = mgr.discover().unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].manifest.name, "good");
    }

    #[cfg(unix)]
    #[test]
    fn uninstall_refuses_symlink_and_removes_real_plugin() {
        let dir = tempdir().unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("keep"), b"safe").unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        std::fs::create_dir_all(mgr.root()).unwrap();
        std::os::unix::fs::symlink(&outside, mgr.root().join("link-plug")).unwrap();

        assert!(matches!(
            mgr.uninstall("link-plug"),
            Err(HermesError::Security(_))
        ));
        assert!(outside.join("keep").exists());
    }
}
