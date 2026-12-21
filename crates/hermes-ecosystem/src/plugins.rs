//! Local plugin manifest validation, capability enforcement, tamper detection, and lifecycle management.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesHome, HermesResult, ensure_private_dir, reject_yaml_aliases};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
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

/// Maximum total number of directory entries (files, directories, and symlinks) traversed or
/// created inside a plugin bundle.
const MAX_PLUGIN_ENTRIES: usize = MAX_PLUGIN_FILES.saturating_mul(4);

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
    /// Optional SHA-256 digests for bundled files other than `plugin.json`, keyed by
    /// slash-delimited relative path inside the plugin directory.
    #[serde(default)]
    pub extra_files_sha256: BTreeMap<String, String>,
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
    /// Complete SHA-256 inventory of every regular file installed under the plugin directory
    /// other than `plugin.json`, keyed by slash-delimited relative path.
    #[serde(default)]
    pub extra_files_sha256: BTreeMap<String, String>,
    /// Whether this plugin is currently enabled for loading.
    pub enabled: bool,
    /// UTC timestamp when the plugin was installed.
    #[serde(with = "time::serde::rfc3339")]
    pub installed_at: OffsetDateTime,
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
    ///
    /// Refuses unknown lockfile schema versions and entries whose map key diverges from the
    /// stored plugin name or is not a valid plugin slug.
    pub fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, MAX_PLUGIN_LOCK_BYTES, "plugin lockfile")?;
        let parsed: Self = serde_json::from_str(&raw)?;
        if parsed.schema_version != PLUGIN_LOCK_SCHEMA_VERSION {
            return Err(HermesError::Security(format!(
                "plugin lockfile '{}' uses unsupported schema version {} (expected {PLUGIN_LOCK_SCHEMA_VERSION})",
                path.display(),
                parsed.schema_version
            )));
        }
        for (key, entry) in &parsed.plugins {
            validate_slug(key, "plugin").map_err(|err| {
                HermesError::Security(format!(
                    "plugin lockfile key '{key}' is not a valid plugin slug: {err}"
                ))
            })?;
            validate_slug(&entry.name, "plugin").map_err(|err| {
                HermesError::Security(format!(
                    "plugin lockfile entry name '{}' is not a valid plugin slug: {err}",
                    entry.name
                ))
            })?;
            if key.as_str() != entry.name.as_str() {
                return Err(HermesError::Security(format!(
                    "plugin lockfile key '{key}' does not match entry name '{}'",
                    entry.name
                )));
            }
        }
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
        let _ = normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;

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
    /// inside `plugin_dir`, enforces entry-count/depth/file/size caps, confines `entry`, checks
    /// its SHA-256 digest in constant time, and verifies any manifest-declared bundle digests.
    pub fn verify_plugin_dir(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
    ) -> HermesResult<PathBuf> {
        self.verify_plugin_dir_with_limits(
            plugin_dir,
            manifest,
            MAX_PLUGIN_ENTRIES,
            MAX_PLUGIN_WALK_DEPTH,
        )
    }

    fn verify_plugin_dir_inventory(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
    ) -> HermesResult<VerifiedPluginDir> {
        self.verify_plugin_dir_inventory_with_limits(
            plugin_dir,
            manifest,
            MAX_PLUGIN_ENTRIES,
            MAX_PLUGIN_WALK_DEPTH,
        )
    }

    fn verify_plugin_dir_with_limits(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
        max_entries: usize,
        max_depth: usize,
    ) -> HermesResult<PathBuf> {
        Ok(self
            .verify_plugin_dir_inventory_with_limits(plugin_dir, manifest, max_entries, max_depth)?
            .entry_path)
    }

    fn verify_plugin_dir_inventory_with_limits(
        &self,
        plugin_dir: &Path,
        manifest: &PluginManifest,
        max_entries: usize,
        max_depth: usize,
    ) -> HermesResult<VerifiedPluginDir> {
        self.validate_manifest(manifest)?;
        reject_symlink(plugin_dir)?;
        let policy = PathPolicy::new(plugin_dir)?;
        let extra_files_sha256 =
            collect_plugin_bundle_inventory(plugin_dir, &policy, manifest, max_entries, max_depth)?;
        let entry_path =
            verify_plugin_bundle_claims(plugin_dir, &policy, manifest, &extra_files_sha256)?;
        Ok(VerifiedPluginDir {
            entry_path,
            extra_files_sha256,
        })
    }
}

struct VerifiedPluginDir {
    entry_path: PathBuf,
    extra_files_sha256: BTreeMap<String, String>,
}

fn collect_plugin_bundle_inventory(
    plugin_dir: &Path,
    policy: &PathPolicy,
    manifest: &PluginManifest,
    max_entries: usize,
    max_depth: usize,
) -> HermesResult<BTreeMap<String, String>> {
    // Reject any symlink or special file hiding inside the plugin directory tree and enforce
    // entry-count, nesting-depth, file-count, cumulative-byte, and manifest size caps even when
    // `verify_plugin_dir` is invoked directly.
    let mut entry_count: usize = 0;
    let mut file_count: usize = 0;
    let mut total_bytes: u64 = 0;
    let mut extra_files_sha256 = BTreeMap::new();
    for walk_entry in WalkDir::new(plugin_dir)
        .follow_links(false)
        .max_depth(max_depth.saturating_add(1))
    {
        let item = walk_entry.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed scanning plugin directory '{}': {err}",
                plugin_dir.display()
            )))
        })?;
        if item.depth() > 0 {
            entry_count = entry_count.saturating_add(1);
            if entry_count > max_entries {
                return Err(HermesError::Security(format!(
                    "plugin '{}' exceeds maximum entry count ({max_entries})",
                    manifest.name
                )));
            }
        }
        if item.depth() > max_depth {
            return Err(HermesError::Security(format!(
                "plugin '{}' exceeds maximum directory depth ({max_depth})",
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
        if item.depth() == 0 || item.file_type().is_dir() {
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
        if total_bytes.saturating_add(meta.len()) > MAX_PLUGIN_TOTAL_BYTES {
            return Err(HermesError::Security(format!(
                "plugin '{}' total bundle size exceeds limit ({MAX_PLUGIN_TOTAL_BYTES} bytes)",
                manifest.name
            )));
        }
        let relative = item.path().strip_prefix(plugin_dir).map_err(|err| {
            HermesError::Security(format!(
                "plugin '{}' file path escaped plugin directory: {err}",
                manifest.name
            ))
        })?;
        let relative_text = relative_bundle_path(relative, "plugin bundle file")?;
        let confined = policy.check_read(Path::new(&relative_text))?;
        let bytes = read_file_bounded(&confined, MAX_PLUGIN_ENTRY_BYTES, "plugin bundle file")?;
        total_bytes = total_bytes.saturating_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX));
        if total_bytes > MAX_PLUGIN_TOTAL_BYTES {
            return Err(HermesError::Security(format!(
                "plugin '{}' total bundle size exceeds limit ({MAX_PLUGIN_TOTAL_BYTES} bytes)",
                manifest.name
            )));
        }
        if relative_text != PLUGIN_MANIFEST_JSON {
            let digest = Redactor::sha256_hex(&bytes);
            if extra_files_sha256
                .insert(relative_text.clone(), digest)
                .is_some()
            {
                return Err(HermesError::Security(format!(
                    "plugin '{}' contains duplicate bundle path '{relative_text}'",
                    manifest.name
                )));
            }
        }
    }
    Ok(extra_files_sha256)
}

fn verify_plugin_bundle_claims(
    plugin_dir: &Path,
    policy: &PathPolicy,
    manifest: &PluginManifest,
    extra_files_sha256: &BTreeMap<String, String>,
) -> HermesResult<PathBuf> {
    let declared_extra =
        normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;
    for (path, expected_digest) in &declared_extra {
        let Some(actual_digest) = extra_files_sha256.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest declares missing bundle file '{path}'",
                manifest.name
            )));
        };
        if !Redactor::constant_time_eq(actual_digest.as_bytes(), expected_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' bundle file '{path}' SHA-256 diverges from manifest declaration",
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

fn normalize_bundle_relative_path(raw: &str, kind: &str) -> HermesResult<String> {
    validate_safe_relative_path(raw, kind)?;
    relative_bundle_path(Path::new(raw), kind)
}

fn relative_bundle_path(path: &Path, kind: &str) -> HermesResult<String> {
    let mut segments = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(segment) => {
                let segment = segment.to_str().ok_or_else(|| {
                    HermesError::Validation(format!(
                        "{kind} path '{}' is not valid UTF-8",
                        path.display()
                    ))
                })?;
                segments.push(segment);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(HermesError::Security(format!(
                    "{kind} path '{}' contains a forbidden path component",
                    path.display()
                )));
            }
        }
    }
    if segments.is_empty() {
        return Err(HermesError::Security(format!(
            "{kind} path '{}' has no file component",
            path.display()
        )));
    }
    let normalized = segments.join("/");
    validate_safe_relative_path(&normalized, kind)?;
    Ok(normalized)
}

fn normalize_plugin_extra_files(
    files: &BTreeMap<String, String>,
    plugin_name: &str,
) -> HermesResult<BTreeMap<String, String>> {
    if files.len() > MAX_PLUGIN_FILES {
        return Err(HermesError::Security(format!(
            "plugin '{plugin_name}' bundle digest map exceeds maximum file count ({MAX_PLUGIN_FILES})"
        )));
    }
    let mut normalized = BTreeMap::new();
    for (raw_path, raw_digest) in files {
        let path = normalize_bundle_relative_path(raw_path, "plugin bundle file")?;
        if path == PLUGIN_MANIFEST_JSON {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle digest map must not pin reserved manifest '{PLUGIN_MANIFEST_JSON}'"
            )));
        }
        let digest = normalize_sha256_hex(raw_digest)?;
        if normalized.insert(path, digest).is_some() {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle digest map contains duplicate path '{raw_path}' after normalization"
            )));
        }
    }
    Ok(normalized)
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
    /// symlink, capability, bundle-file, and SHA-256 verification, staging into a sibling
    /// directory before swapping into place and atomically updating `plugins.lock.json` under an
    /// exclusive lock.
    ///
    /// Replacing an already-locked plugin rejects semantic-version downgrades, keeps its recorded
    /// installation timestamp, and preserves its `enabled` state only when no new capability is
    /// requested; an update that adds capabilities disables the plugin until the explicit
    /// [`Self::enable`] re-consent path re-verifies the swapped tree against the updated lock
    /// entry.
    pub fn install(&self, source_dir: &Path) -> HermesResult<PluginLockEntry> {
        self.install_inner(source_dir, None)
    }

    /// Update the already-installed plugin `installed_name` from `source_dir`.
    ///
    /// Unlike [`Self::install`], this fails closed when the staged manifest has a different name
    /// or when `installed_name` has no lock entry. The expected name is checked before creating
    /// staging directories, and the lock entry is checked before replacing the live plugin.
    pub fn install_update(
        &self,
        installed_name: &str,
        source_dir: &Path,
    ) -> HermesResult<PluginLockEntry> {
        validate_slug(installed_name, "plugin")?;
        self.install_inner(source_dir, Some(installed_name))
    }

    fn install_inner(
        &self,
        source_dir: &Path,
        expected_name: Option<&str>,
    ) -> HermesResult<PluginLockEntry> {
        let mut manifest = load_manifest_from_dir(source_dir)?;
        manifest.sha256 = normalize_sha256_hex(&manifest.sha256)?;
        let source_verified = self
            .guard
            .verify_plugin_dir_inventory(source_dir, &manifest)?;
        if let Some(expected_name) = expected_name
            && manifest.name != expected_name
        {
            return Err(HermesError::Validation(format!(
                "plugin update expected manifest name '{expected_name}', found '{}'",
                manifest.name
            )));
        }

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
        let staged_inventory = verify_staged_plugin_bundle(
            &self.guard,
            &staging_dir,
            &staged_manifest,
            &source_verified.extra_files_sha256,
        )?;

        let _lock_guard = self.acquire_lock()?;
        let mut lock = PluginLockFile::load(&self.lock_path())?;
        if let Some(expected_name) = expected_name
            && !lock.plugins.contains_key(expected_name)
        {
            return Err(HermesError::NotFound(format!(
                "plugin '{expected_name}' is not installed"
            )));
        }
        let (enabled, installed_at) =
            replacement_state(&manifest, lock.plugins.get(&manifest.name))?;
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
            extra_files_sha256: staged_inventory,
            enabled,
            installed_at,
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
    /// Detects post-install tampering of the manifest, entrypoint, or any auxiliary bundle file,
    /// including file deletion or unexpected file injection.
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

        let verified = self
            .guard
            .verify_plugin_dir_inventory(&plugin_dir, &manifest)?;
        verify_locked_bundle_inventory(name, &verified.extra_files_sha256, locked)?;
        Ok(manifest)
    }

    /// Discover all valid installed plugins inside `<plugins_root>`.
    ///
    /// Skips `.install-staging-*` directories and cross-checks every plugin present in
    /// `plugins.lock.json` against its locked SHA-256 digest, entrypoint path, semantic
    /// version, capability list, and complete bundle-file inventory. Malformed or tampered
    /// plugins are logged and skipped rather than aborting discovery of unrelated plugins.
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
        let locked = lock.plugins.get(&manifest.name);
        if let Some(locked) = locked {
            verify_manifest_against_lock(&manifest, locked)?;
        }
        let verified = self
            .guard
            .verify_plugin_dir_inventory(&canonical_dir, &manifest)?;
        let enabled = if let Some(locked) = locked {
            verify_locked_bundle_inventory(&manifest.name, &verified.extra_files_sha256, locked)?;
            locked.enabled
        } else {
            false
        };
        Ok(Some(DiscoveredPlugin {
            manifest,
            dir: canonical_dir,
            entry_path: verified.entry_path,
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

fn verify_staged_plugin_bundle(
    guard: &PluginGuard,
    staging_dir: &Path,
    manifest: &PluginManifest,
    source_inventory: &BTreeMap<String, String>,
) -> HermesResult<BTreeMap<String, String>> {
    let staged_verified = guard.verify_plugin_dir_inventory(staging_dir, manifest)?;
    if staged_verified.extra_files_sha256 != *source_inventory {
        return Err(HermesError::Security(format!(
            "plugin '{}' bundle files changed during staged copy",
            manifest.name
        )));
    }
    Ok(staged_verified.extra_files_sha256)
}

fn replacement_state(
    manifest: &PluginManifest,
    previous: Option<&PluginLockEntry>,
) -> HermesResult<(bool, OffsetDateTime)> {
    let Some(previous) = previous else {
        return Ok((true, OffsetDateTime::now_utc()));
    };
    let new_version = SemVer::parse(&manifest.version)?;
    let previous_version = SemVer::parse(&previous.version)?;
    if new_version < previous_version {
        return Err(HermesError::Security(format!(
            "refusing to downgrade plugin '{}' from {} to {}",
            manifest.name, previous.version, manifest.version
        )));
    }
    let previous_capabilities: BTreeSet<PluginCapability> =
        previous.capabilities.iter().copied().collect();
    let capability_escalated = manifest
        .capabilities
        .iter()
        .any(|capability| !previous_capabilities.contains(capability));
    Ok((
        previous.enabled && !capability_escalated,
        previous.installed_at,
    ))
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
    let manifest_extra =
        normalize_plugin_extra_files(&manifest.extra_files_sha256, &manifest.name)?;
    let locked_extra = normalize_plugin_extra_files(&locked.extra_files_sha256, &manifest.name)?;
    for (path, digest) in &manifest_extra {
        let Some(locked_digest) = locked_extra.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest declares bundle file '{path}' absent from lockfile",
                manifest.name
            )));
        };
        if !Redactor::constant_time_eq(digest.as_bytes(), locked_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{}' manifest bundle file '{path}' SHA-256 diverges from lockfile",
                manifest.name
            )));
        }
    }
    Ok(())
}

fn verify_locked_bundle_inventory(
    plugin_name: &str,
    actual: &BTreeMap<String, String>,
    locked: &PluginLockEntry,
) -> HermesResult<()> {
    let expected = normalize_plugin_extra_files(&locked.extra_files_sha256, plugin_name)?;
    if actual.len() != expected.len() {
        return Err(HermesError::Security(format!(
            "plugin '{plugin_name}' bundle file inventory diverges from lockfile (locked {} files, found {})",
            expected.len(),
            actual.len()
        )));
    }
    for (path, expected_digest) in &expected {
        let Some(actual_digest) = actual.get(path) else {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle file '{path}' pinned in lockfile is missing or was replaced"
            )));
        };
        if !Redactor::constant_time_eq(actual_digest.as_bytes(), expected_digest.as_bytes()) {
            return Err(HermesError::Security(format!(
                "plugin '{plugin_name}' bundle file '{path}' SHA-256 diverges from lockfile"
            )));
        }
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
    copy_directory_confined_with_limits(src_dir, dst_dir, MAX_PLUGIN_ENTRIES, MAX_PLUGIN_WALK_DEPTH)
}

fn copy_directory_confined_with_limits(
    src_dir: &Path,
    dst_dir: &Path,
    max_entries: usize,
    max_depth: usize,
) -> HermesResult<()> {
    let src_policy = PathPolicy::new(src_dir)?;
    let dst_policy = PathPolicy::new(dst_dir)?;
    let mut entry_count: usize = 0;
    let mut file_count: usize = 0;
    let mut total_bytes: u64 = 0;

    for item_res in WalkDir::new(src_dir)
        .follow_links(false)
        .max_depth(max_depth.saturating_add(1))
    {
        let item = item_res.map_err(|err| {
            HermesError::Io(std::io::Error::other(format!(
                "failed walking plugin source '{}': {err}",
                src_dir.display()
            )))
        })?;
        if item.depth() > 0 {
            entry_count = entry_count.saturating_add(1);
            if entry_count > max_entries {
                return Err(HermesError::Security(format!(
                    "plugin source '{}' exceeds maximum entry count ({max_entries})",
                    src_dir.display()
                )));
            }
        }
        if item.depth() > max_depth {
            return Err(HermesError::Security(format!(
                "plugin source '{}' exceeds maximum directory depth ({max_depth})",
                src_dir.display()
            )));
        }
        let path = item.path();
        if item.path_is_symlink() {
            return Err(HermesError::Security(format!(
                "refusing to copy symlink '{}' during plugin install",
                path.display()
            )));
        }
        if item.depth() == 0 {
            continue;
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use hermes_core::HermesError;
    use hermes_security::Redactor;
    use tempfile::tempdir;
    use time::{Duration as TimeDuration, OffsetDateTime};

    use super::{
        MAX_PLUGIN_ENTRIES, MAX_PLUGIN_FILES, MAX_PLUGIN_WALK_DEPTH, PLUGIN_LOCK_SCHEMA_VERSION,
        PLUGIN_STAGING_PREFIX, PluginCapability, PluginGuard, PluginLockFile, PluginManager,
        PluginManifest, copy_directory_confined_with_limits, load_manifest_from_dir,
    };

    fn write_plugin_with_capabilities(
        dir: &Path,
        name: &str,
        version: &str,
        payload: &[u8],
        capabilities: Vec<PluginCapability>,
    ) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("entry.wasm"), payload).unwrap();
        let manifest = PluginManifest {
            name: name.to_owned(),
            version: version.to_owned(),
            description: "Test plugin".to_owned(),
            entry: "entry.wasm".to_owned(),
            sha256: Redactor::sha256_hex(payload),
            capabilities,
            extra_files_sha256: BTreeMap::new(),
        };
        std::fs::write(
            dir.join("plugin.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    fn write_valid_plugin(dir: &Path, name: &str, version: &str, payload: &[u8]) {
        write_plugin_with_capabilities(dir, name, version, payload, vec![PluginCapability::Tools]);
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
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: [a:\"]\nanchor: &x 1\nalias: *x\nz: [b:\"]\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: [a:\"]\n<<: *x\nz: [b:\"]\n"
            ),
            format!(
                "name: foo\nversion: 1.0.0\ndescription: ok\nentry: entry.wasm\nsha256: {sha}\nextra: {{?:&x}}\n"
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
            "# *not_an_alias &also_not\nname: \"foo\"\nversion: \"1.0.0\"\ndescription: \"uses & and * and <<: https://x?a=1&b=2 *.rs\"\nentry: \"entry.wasm\"\nsha256: \"{sha}\"\n"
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
    fn update_keeps_disabled_state_and_requires_explicit_enable() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        assert!(mgr.install(&v1).unwrap().enabled);
        assert!(!mgr.disable("demo").unwrap().enabled);
        let original_installed_at = OffsetDateTime::now_utc() - TimeDuration::days(7);
        let mut lock = PluginLockFile::load(&mgr.lock_path()).unwrap();
        lock.plugins.get_mut("demo").unwrap().installed_at = original_installed_at;
        lock.save_atomic(&mgr.lock_path()).unwrap();

        // A replacement never turns an inactive plugin back on or resets its install timestamp.
        let updated = mgr.install_update("demo", &v2).unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.version, "2.0.0");
        assert_eq!(updated.installed_at, original_installed_at);
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-bytes"
        );

        let verified = mgr.verify("demo").unwrap();
        assert_eq!(verified.version, "2.0.0");
        let discovered = mgr.discover().unwrap();
        assert_eq!(discovered.len(), 1);
        assert_eq!(discovered[0].manifest.version, "2.0.0");
        assert!(!discovered[0].enabled);

        // The explicit enable path re-verifies the updated tree against the new lock entry.
        let enabled = mgr.enable("demo").unwrap();
        assert!(enabled.enabled);
        assert_eq!(enabled.version, "2.0.0");
        assert!(mgr.discover().unwrap()[0].enabled);
    }

    #[test]
    fn update_of_enabled_plugin_stays_enabled() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let v2 = dir.path().join("v2");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&v2, "demo", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();
        assert!(mgr.install(&v2).unwrap().enabled);
    }

    #[test]
    fn install_update_rejects_uninstalled_plugin_without_mutating_state() {
        let dir = tempdir().unwrap();
        let installed = dir.path().join("installed");
        let source = dir.path().join("source");
        write_valid_plugin(&installed, "foo", "1.0.0", b"foo-bytes");
        write_valid_plugin(&source, "new-plugin", "1.0.0", b"new-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&installed).unwrap();
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();

        let err = mgr.install_update("new-plugin", &source).unwrap_err();
        assert!(matches!(err, HermesError::NotFound(_)));

        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert!(!mgr.root().join("new-plugin").exists());
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn install_update_rejects_renamed_manifest_without_mutating_installed_plugin() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let renamed = dir.path().join("renamed");
        write_valid_plugin(&v1, "foo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&renamed, "bar", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();
        assert!(!mgr.disable("foo").unwrap().enabled);
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();
        let entry_before = std::fs::read(mgr.root().join("foo/entry.wasm")).unwrap();
        let manifest_before = std::fs::read(mgr.root().join("foo/plugin.json")).unwrap();

        let err = mgr.install_update("foo", &renamed).unwrap_err();
        assert!(matches!(
            err,
            HermesError::Validation(message)
                if message.contains("expected manifest name 'foo'") && message.contains("'bar'")
        ));

        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert_eq!(
            std::fs::read(mgr.root().join("foo/entry.wasm")).unwrap(),
            entry_before
        );
        assert_eq!(
            std::fs::read(mgr.root().join("foo/plugin.json")).unwrap(),
            manifest_before
        );
        let lock = PluginLockFile::load(&mgr.lock_path()).unwrap();
        assert!(!lock.plugins["foo"].enabled);
        assert!(!lock.plugins.contains_key("bar"));
        assert!(!mgr.root().join("bar").exists());
        let staging_leftovers: Vec<_> = std::fs::read_dir(mgr.root())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(PLUGIN_STAGING_PREFIX)
            })
            .collect();
        assert!(staging_leftovers.is_empty(), "{staging_leftovers:?}");
    }

    #[test]
    fn install_with_renamed_manifest_never_replaces_the_installed_name() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let renamed = dir.path().join("renamed");
        write_valid_plugin(&v1, "demo", "1.0.0", b"v1-bytes");
        write_valid_plugin(&renamed, "other", "2.0.0", b"v2-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&v1).unwrap();

        // The destination is keyed by the staged manifest's own name, so a renamed update
        // lands as a new plugin and the installed `demo` tree and lock entry stay unchanged.
        let installed = mgr.install(&renamed).unwrap();
        assert_eq!(installed.name, "other");
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v1-bytes"
        );
        let listed = mgr.list().unwrap();
        let demo = listed.iter().find(|p| p.name == "demo").unwrap();
        assert_eq!(demo.version, "1.0.0");

        let discovered: Vec<_> = mgr
            .discover()
            .unwrap()
            .into_iter()
            .map(|p| (p.manifest.name, p.manifest.version))
            .collect();
        assert!(discovered.contains(&("demo".to_owned(), "1.0.0".to_owned())));
        assert!(discovered.contains(&("other".to_owned(), "2.0.0".to_owned())));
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

    #[test]
    fn verify_and_copy_enforce_empty_directory_entry_and_depth_caps() {
        let dir = tempdir().unwrap();
        let guard = PluginGuard::strict_default();
        let max_entries = 10;

        // 2 files (`entry.wasm`, `plugin.json`) + 8 empty subdirs == `max_entries`.
        let src = dir.path().join("empty-dirs");
        write_valid_plugin(&src, "empty-dirs", "1.0.0", b"v1");
        for i in 0..8 {
            std::fs::create_dir(src.join(format!("d{i}"))).unwrap();
        }
        let manifest = load_manifest_from_dir(&src).unwrap();
        guard
            .verify_plugin_dir_with_limits(&src, &manifest, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap();
        let dst_ok = dir.path().join("dst-ok");
        std::fs::create_dir_all(&dst_ok).unwrap();
        copy_directory_confined_with_limits(&src, &dst_ok, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap();
        assert_eq!(std::fs::read_dir(&dst_ok).unwrap().count(), max_entries);

        // One additional empty subdir exceeds `max_entries` (11 > 10).
        std::fs::create_dir(src.join("d8")).unwrap();
        let verify_err = guard
            .verify_plugin_dir_with_limits(&src, &manifest, max_entries, MAX_PLUGIN_WALK_DEPTH)
            .unwrap_err();
        assert!(
            matches!(&verify_err, HermesError::Security(msg) if msg.contains("entry count")),
            "unexpected verify error: {verify_err}"
        );

        // Many extra empty subdirs fail closed without creating more than `max_entries` entries.
        for i in 9..24 {
            std::fs::create_dir(src.join(format!("d{i}"))).unwrap();
        }
        let dst_err = dir.path().join("dst-err");
        std::fs::create_dir_all(&dst_err).unwrap();
        let copy_err =
            copy_directory_confined_with_limits(&src, &dst_err, max_entries, MAX_PLUGIN_WALK_DEPTH)
                .unwrap_err();
        assert!(
            matches!(&copy_err, HermesError::Security(msg) if msg.contains("entry count")),
            "unexpected copy error: {copy_err}"
        );
        let created = std::fs::read_dir(&dst_err).unwrap().count();
        assert!(
            created <= max_entries,
            "expected at most {max_entries} created entries, got {created}"
        );

        // Empty-directory depth cap is enforced by both verify and copy before creating deeper dirs.
        let deep_src = dir.path().join("deep-empty");
        write_valid_plugin(&deep_src, "deep-empty", "1.0.0", b"v1");
        let mut chain = deep_src.clone();
        for i in 0..3 {
            chain.push(format!("n{i}"));
        }
        std::fs::create_dir_all(&chain).unwrap();
        let deep_manifest = load_manifest_from_dir(&deep_src).unwrap();
        guard
            .verify_plugin_dir_with_limits(&deep_src, &deep_manifest, MAX_PLUGIN_ENTRIES, 3)
            .unwrap();
        let deep_dst_ok = dir.path().join("deep-dst-ok");
        std::fs::create_dir_all(&deep_dst_ok).unwrap();
        copy_directory_confined_with_limits(&deep_src, &deep_dst_ok, MAX_PLUGIN_ENTRIES, 3)
            .unwrap();

        std::fs::create_dir(chain.join("n3")).unwrap();
        let deep_verify_err = guard
            .verify_plugin_dir_with_limits(&deep_src, &deep_manifest, MAX_PLUGIN_ENTRIES, 3)
            .unwrap_err();
        assert!(
            matches!(&deep_verify_err, HermesError::Security(msg) if msg.contains("directory depth")),
            "unexpected deep verify error: {deep_verify_err}"
        );
        let deep_dst_err = dir.path().join("deep-dst-err");
        std::fs::create_dir_all(&deep_dst_err).unwrap();
        let deep_copy_err =
            copy_directory_confined_with_limits(&deep_src, &deep_dst_err, MAX_PLUGIN_ENTRIES, 3)
                .unwrap_err();
        assert!(
            matches!(&deep_copy_err, HermesError::Security(msg) if msg.contains("directory depth")),
            "unexpected deep copy error: {deep_copy_err}"
        );
        assert!(!deep_dst_err.join("n0/n1/n2/n3").exists());
    }

    #[test]
    fn install_rejects_semver_downgrades_and_allows_upgrades() {
        let dir = tempdir().unwrap();
        let current = dir.path().join("current");
        let downgrade = dir.path().join("downgrade");
        let upgrade = dir.path().join("upgrade");
        write_valid_plugin(&current, "demo", "2.0.0", b"v2-bytes");
        write_valid_plugin(&downgrade, "demo", "1.9.0", b"downgrade-bytes");
        write_valid_plugin(&upgrade, "demo", "2.1.0", b"v2-1-bytes");

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        mgr.install(&current).unwrap();
        let lock_before = std::fs::read(mgr.lock_path()).unwrap();

        let err = mgr.install_update("demo", &downgrade).unwrap_err();
        assert!(
            matches!(err, HermesError::Security(_)),
            "unexpected downgrade error: {err}"
        );
        assert_eq!(std::fs::read(mgr.lock_path()).unwrap(), lock_before);
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-bytes"
        );
        assert_eq!(mgr.verify("demo").unwrap().version, "2.0.0");

        // Direct install replacement must enforce the same downgrade guard.
        assert!(matches!(
            mgr.install(&downgrade).unwrap_err(),
            HermesError::Security(_)
        ));

        let upgraded = mgr.install_update("demo", &upgrade).unwrap();
        assert_eq!(upgraded.version, "2.1.0");
        assert_eq!(
            std::fs::read(mgr.root().join("demo/entry.wasm")).unwrap(),
            b"v2-1-bytes"
        );

        // A minor upgrade from 1.0.0 to 1.1.0 is allowed and keeps the plugin enabled.
        let v1 = dir.path().join("minor-v1");
        let v1_1 = dir.path().join("minor-v1-1");
        write_valid_plugin(&v1, "minor-plug", "1.0.0", b"minor-v1");
        write_valid_plugin(&v1_1, "minor-plug", "1.1.0", b"minor-v1-1");
        mgr.install(&v1).unwrap();
        let minor_upgrade = mgr.install_update("minor-plug", &v1_1).unwrap();
        assert_eq!(minor_upgrade.version, "1.1.0");
        assert!(minor_upgrade.enabled);
    }

    #[test]
    fn update_with_escalated_capabilities_requires_explicit_enable_reconsent() {
        let dir = tempdir().unwrap();
        let v1 = dir.path().join("v1");
        let same_caps = dir.path().join("same-caps");
        let escalated_caps = dir.path().join("escalated-caps");
        let reduced_caps = dir.path().join("reduced-caps");
        write_plugin_with_capabilities(
            &v1,
            "demo",
            "1.0.0",
            b"v1-bytes",
            vec![PluginCapability::Tools],
        );
        write_plugin_with_capabilities(
            &same_caps,
            "demo",
            "1.1.0",
            b"v1-1-bytes",
            vec![PluginCapability::Tools],
        );
        write_plugin_with_capabilities(
            &escalated_caps,
            "demo",
            "1.2.0",
            b"v1-2-bytes",
            vec![PluginCapability::Tools, PluginCapability::Hooks],
        );
        write_plugin_with_capabilities(
            &reduced_caps,
            "demo",
            "1.3.0",
            b"v1-3-bytes",
            vec![PluginCapability::Tools],
        );

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        assert!(mgr.install(&v1).unwrap().enabled);

        // Identical capabilities preserve the enabled state across an update.
        let same = mgr.install_update("demo", &same_caps).unwrap();
        assert!(same.enabled);
        assert!(mgr.discover().unwrap()[0].enabled);

        // Any newly added capability resets enabled so the user must re-consent explicitly.
        let escalated = mgr.install_update("demo", &escalated_caps).unwrap();
        assert!(!escalated.enabled);
        assert_eq!(
            escalated.capabilities,
            vec![PluginCapability::Tools, PluginCapability::Hooks]
        );
        assert!(!mgr.discover().unwrap()[0].enabled);
        assert!(mgr.verify("demo").is_ok());

        let reenabled = mgr.enable("demo").unwrap();
        assert!(reenabled.enabled);
        assert!(mgr.discover().unwrap()[0].enabled);

        // Reduced capabilities preserve the explicit enabled state.
        let reduced = mgr.install_update("demo", &reduced_caps).unwrap();
        assert!(reduced.enabled);
        assert_eq!(reduced.capabilities, vec![PluginCapability::Tools]);
    }

    #[test]
    fn installed_bundle_inventory_detects_tampering_deletion_and_extra_files() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "bundle-plug", "1.0.0", b"entry-v1");
        std::fs::create_dir_all(src.join("assets")).unwrap();
        std::fs::write(src.join("assets/data.txt"), b"trusted-data").unwrap();
        std::fs::write(src.join("helper.txt"), b"trusted-helper").unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        let installed = mgr.install(&src).unwrap();
        let expected_entry = Redactor::sha256_hex(b"entry-v1");
        let expected_data = Redactor::sha256_hex(b"trusted-data");
        let expected_helper = Redactor::sha256_hex(b"trusted-helper");
        assert_eq!(
            installed.extra_files_sha256.get("entry.wasm"),
            Some(&expected_entry)
        );
        assert_eq!(
            installed.extra_files_sha256.get("assets/data.txt"),
            Some(&expected_data)
        );
        assert_eq!(
            installed.extra_files_sha256.get("helper.txt"),
            Some(&expected_helper)
        );
        assert!(!installed.extra_files_sha256.contains_key("plugin.json"));
        assert_eq!(mgr.verify("bundle-plug").unwrap().version, "1.0.0");
        assert_eq!(mgr.discover().unwrap().len(), 1);
        mgr.disable("bundle-plug").unwrap();

        let installed_dir = mgr.root().join("bundle-plug");

        // Modifying an auxiliary file must be detected by verify, enable, and discover.
        std::fs::write(installed_dir.join("assets/data.txt"), b"tampered").unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Deleting a pinned auxiliary file fails closed as well.
        std::fs::remove_file(installed_dir.join("assets/data.txt")).unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Restoring the file passes verification until an unexpected extra file is injected.
        std::fs::write(installed_dir.join("assets/data.txt"), b"trusted-data").unwrap();
        assert!(mgr.verify("bundle-plug").is_ok());
        std::fs::write(installed_dir.join("assets/evil.bin"), b"injected").unwrap();
        assert!(matches!(
            mgr.verify("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            mgr.enable("bundle-plug").unwrap_err(),
            HermesError::Security(_)
        ));
        assert_eq!(mgr.discover().unwrap().len(), 0);

        // Removing the injected file restores integrity and explicit enable succeeds.
        std::fs::remove_file(installed_dir.join("assets/evil.bin")).unwrap();
        assert!(mgr.enable("bundle-plug").unwrap().enabled);
        assert_eq!(mgr.discover().unwrap().len(), 1);
    }

    #[test]
    fn manifest_declared_extra_files_are_verified_and_tampering_rejected() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("src");
        write_valid_plugin(&src, "declared-plug", "1.0.0", b"entry-v1");
        std::fs::create_dir_all(src.join("assets")).unwrap();
        std::fs::write(src.join("assets/data.txt"), b"trusted-data").unwrap();
        let mut manifest = load_manifest_from_dir(&src).unwrap();
        manifest.extra_files_sha256 = BTreeMap::from([(
            "assets/data.txt".to_owned(),
            Redactor::sha256_hex(b"trusted-data"),
        )]);
        std::fs::write(
            src.join("plugin.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let mgr = PluginManager::new(dir.path().join("plugins"), PluginGuard::strict_default());
        let installed = mgr.install(&src).unwrap();
        assert!(installed.enabled);
        assert_eq!(
            mgr.verify("declared-plug").unwrap().extra_files_sha256,
            manifest.extra_files_sha256
        );

        // A manifest that declares a digest for a missing file is refused during install.
        let bad = dir.path().join("bad");
        write_valid_plugin(&bad, "bad-plug", "1.0.0", b"entry-v1");
        let mut bad_manifest = load_manifest_from_dir(&bad).unwrap();
        bad_manifest.extra_files_sha256 = BTreeMap::from([(
            "assets/missing.txt".to_owned(),
            Redactor::sha256_hex(b"missing"),
        )]);
        std::fs::write(
            bad.join("plugin.json"),
            serde_json::to_vec_pretty(&bad_manifest).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            mgr.install(&bad).unwrap_err(),
            HermesError::Security(_)
        ));

        // Post-install tampering is rejected even when the manifest declaration is present.
        std::fs::write(
            mgr.root().join("declared-plug/assets/data.txt"),
            b"tampered",
        )
        .unwrap();
        assert!(matches!(
            mgr.verify("declared-plug").unwrap_err(),
            HermesError::Security(_)
        ));
    }

    #[test]
    fn lockfile_load_rejects_invalid_schema_version_and_inconsistent_keys() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("plugins.lock.json");

        for bad_version in [0_u32, 2_u32] {
            std::fs::write(
                &path,
                serde_json::to_vec(&serde_json::json!({
                    "schema_version": bad_version,
                    "plugins": {}
                }))
                .unwrap(),
            )
            .unwrap();
            let err = PluginLockFile::load(&path).unwrap_err();
            assert!(
                matches!(&err, HermesError::Security(message) if message.contains("schema version")),
                "unexpected error for schema_version {bad_version}: {err}"
            );
        }

        // Omitting schema_version remains backwards compatible with schema version 1.
        std::fs::write(&path, br#"{"plugins":{}}"#).unwrap();
        assert_eq!(
            PluginLockFile::load(&path).unwrap().schema_version,
            PLUGIN_LOCK_SCHEMA_VERSION
        );

        // A map key that diverges from entry.name is rejected.
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": 1,
                "plugins": {
                    "locked-name": {
                        "name": "different-name",
                        "version": "1.0.0",
                        "entry": "entry.wasm",
                        "sha256": "a".repeat(64),
                        "capabilities": ["tools"],
                        "enabled": true,
                        "installed_at": "2026-01-01T00:00:00Z"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            PluginLockFile::load(&path).unwrap_err(),
            HermesError::Security(_)
        ));

        // Invalid plugin slugs are rejected even when key and entry.name agree.
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "schema_version": 1,
                "plugins": {
                    "../escape": {
                        "name": "../escape",
                        "version": "1.0.0",
                        "entry": "entry.wasm",
                        "sha256": "a".repeat(64),
                        "capabilities": ["tools"],
                        "enabled": true,
                        "installed_at": "2026-01-01T00:00:00Z"
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(matches!(
            PluginLockFile::load(&path).unwrap_err(),
            HermesError::Security(_)
        ));
    }
}
