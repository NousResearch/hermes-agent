//! Local plugin manifest validation, capability enforcement, tamper detection, and lifecycle management.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::support::{
    atomic_write_private, normalize_sha256_hex, read_file_bounded, read_to_string_bounded,
    reject_symlink, validate_safe_relative_path, validate_slug, verify_sha256_hex,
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

        // Reject any symlink hiding inside the plugin directory tree and enforce
        // manifest size caps even when `verify_plugin_dir` is invoked directly.
        for walk_entry in WalkDir::new(plugin_dir).follow_links(false) {
            let item = walk_entry.map_err(|err| {
                HermesError::Io(std::io::Error::other(format!(
                    "failed scanning plugin directory '{}': {err}",
                    plugin_dir.display()
                )))
            })?;
            if item.path_is_symlink() {
                return Err(HermesError::Security(format!(
                    "plugin '{}' contains forbidden symlink '{}'",
                    manifest.name,
                    item.path().display()
                )));
            }
            if item.file_type().is_file()
                && let Some(file_name) = item.file_name().to_str()
                && (file_name == PLUGIN_MANIFEST_JSON || file_name == PLUGIN_MANIFEST_YAML)
            {
                let meta = item.metadata().map_err(|err| {
                    HermesError::Io(std::io::Error::other(format!(
                        "failed reading plugin manifest metadata '{}': {err}",
                        item.path().display()
                    )))
                })?;
                if meta.len() > MAX_PLUGIN_MANIFEST_BYTES as u64 {
                    return Err(HermesError::Security(format!(
                        "plugin '{}' manifest '{}' size ({} bytes) exceeds limit ({MAX_PLUGIN_MANIFEST_BYTES} bytes)",
                        manifest.name,
                        file_name,
                        meta.len()
                    )));
                }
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

    /// Install a plugin from `source_dir` into `<plugins_root>/<name>` after full manifest,
    /// symlink, capability, and SHA-256 verification, then atomically update `plugins.lock.json`.
    pub fn install(&self, source_dir: &Path) -> HermesResult<PluginLockEntry> {
        let mut manifest = load_manifest_from_dir(source_dir)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        let _ = self.guard.verify_plugin_dir(source_dir, &manifest)?;

        ensure_private_dir(&self.plugins_root)?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let dest_rel = PathBuf::from(&manifest.name);
        let dest_dir = policy.check_write(&dest_rel)?;

        if dest_dir.exists() {
            let existing_canonical = policy.check_read(&dest_rel)?;
            if existing_canonical != policy.root() {
                std::fs::remove_dir_all(&existing_canonical)?;
            }
        }
        ensure_private_dir(&dest_dir)?;

        copy_directory_confined(source_dir, &dest_dir)?;

        // Re-verify the installed destination to defeat TOCTOU changes during copy.
        let _ = self.guard.verify_plugin_dir(&dest_dir, &manifest)?;

        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let lock_entry = PluginLockEntry {
            name: manifest.name.clone(),
            version: manifest.version.clone(),
            entry: manifest.entry.clone(),
            sha256: manifest.sha256.clone(),
            capabilities: manifest.capabilities.clone(),
            enabled: true,
            installed_at: Utc::now(),
        };
        lock.plugins.insert(manifest.name, lock_entry.clone());
        lock.save_atomic(&self.lock_path())?;
        Ok(lock_entry)
    }

    /// Verify an installed plugin against both its manifest and `plugins.lock.json`.
    ///
    /// Detects post-install tampering of either the manifest or the entrypoint file.
    pub fn verify(&self, name: &str) -> HermesResult<PluginManifest> {
        validate_slug(name, "plugin")?;
        let lock = PluginLockFile::load(&self.lock_path())?;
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
    /// Cross-checks every plugin present in `plugins.lock.json` against its locked SHA-256
    /// digest, entrypoint path, semantic version, and capability list, refusing tampered
    /// manifests or entrypoints rather than reporting them as enabled.
    pub fn discover(&self) -> HermesResult<Vec<DiscoveredPlugin>> {
        if !self.plugins_root.exists() {
            return Ok(Vec::new());
        }
        reject_symlink(&self.plugins_root)?;
        let policy = PathPolicy::new(&self.plugins_root)?;
        let lock = PluginLockFile::load(&self.lock_path())?;

        let mut discovered = Vec::new();
        for entry_res in std::fs::read_dir(&self.plugins_root)? {
            let entry = entry_res?;
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path)?;
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            let Some(folder_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if validate_slug(folder_name, "plugin").is_err() {
                continue;
            }
            let canonical_dir = policy.check_read(Path::new(folder_name))?;
            if !canonical_dir.join(PLUGIN_MANIFEST_JSON).exists()
                && !canonical_dir.join(PLUGIN_MANIFEST_YAML).exists()
            {
                continue;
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
            discovered.push(DiscoveredPlugin {
                manifest,
                dir: canonical_dir,
                entry_path,
                enabled,
            });
        }

        discovered.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
        Ok(discovered)
    }

    /// Enable an installed plugin after re-verifying its integrity against `plugins.lock.json`.
    pub fn enable(&self, name: &str) -> HermesResult<PluginLockEntry> {
        let _ = self.verify(name)?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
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
        let lock = PluginLockFile::load(&self.lock_path())?;
        Ok(lock.plugins.into_values().collect())
    }

    /// Uninstall a plugin from `<plugins_root>/<name>` and remove it from `plugins.lock.json`.
    pub fn uninstall(&self, name: &str) -> HermesResult<bool> {
        validate_slug(name, "plugin")?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        let existed_in_lock = lock.plugins.remove(name).is_some();

        let mut existed_on_disk = false;
        if self.plugins_root.exists() {
            let policy = PathPolicy::new(&self.plugins_root)?;
            let target = self.plugins_root.join(name);
            if target.exists() {
                reject_symlink(&target)?;
                let canonical = policy.check_read(Path::new(name))?;
                if canonical != policy.root() {
                    std::fs::remove_dir_all(&canonical)?;
                    existed_on_disk = true;
                }
            }
        }

        if existed_in_lock {
            lock.save_atomic(&self.lock_path())?;
        }
        Ok(existed_in_lock || existed_on_disk)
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
    if json_path.exists() {
        reject_symlink(&json_path)?;
        let confined = policy.check_read(Path::new(PLUGIN_MANIFEST_JSON))?;
        let raw = read_to_string_bounded(&confined, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
        return Ok(serde_json::from_str(&raw)?);
    }
    let yaml_path = dir.join(PLUGIN_MANIFEST_YAML);
    if yaml_path.exists() {
        reject_symlink(&yaml_path)?;
        let confined = policy.check_read(Path::new(PLUGIN_MANIFEST_YAML))?;
        let raw = read_to_string_bounded(&confined, MAX_PLUGIN_MANIFEST_BYTES, "plugin manifest")?;
        return Ok(serde_yaml_ng::from_str(&raw)?);
    }
    Err(HermesError::NotFound(format!(
        "no {PLUGIN_MANIFEST_JSON} or {PLUGIN_MANIFEST_YAML} found in '{}'",
        dir.display()
    )))
}

fn copy_directory_confined(src_dir: &Path, dst_dir: &Path) -> HermesResult<()> {
    let src_policy = PathPolicy::new(src_dir)?;
    let dst_policy = PathPolicy::new(dst_dir)?;

    for item_res in WalkDir::new(src_dir).follow_links(false) {
        let item = item_res.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed walking plugin source '{}': {err}",
                src_dir.display()
            )))
        })?;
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
        } else {
            let src_file = src_policy.check_read(rel)?;
            let bytes = read_file_bounded(&src_file, MAX_PLUGIN_ENTRY_BYTES, "plugin file")?;
            atomic_write_private(&dest, &bytes)?;
        }
    }
    Ok(())
}
