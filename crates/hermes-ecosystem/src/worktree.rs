//! Isolated Git worktree lifecycle management via strict argv-only `git worktree` commands.

use std::collections::{BTreeMap, VecDeque};
use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::support::{
    acquire_exclusive_lock, atomic_write_private, read_to_string_bounded, reject_symlink,
};

/// Registry filename stored inside the worktrees base directory.
pub const WORKTREE_REGISTRY_FILENAME: &str = ".hermes-worktrees.json";

/// Sibling advisory lockfile serializing `.hermes-worktrees.json` reads and writes.
const WORKTREE_REGISTRY_LOCK_FILENAME: &str = ".hermes-worktrees.lock";

/// Maximum accepted length for Git worktree names, branch names, and base refs.
pub const MAX_GIT_IDENTIFIER_LEN: usize = 128;

/// Default execution timeout for `git` worktree subprocesses in seconds.
pub const DEFAULT_GIT_TIMEOUT_SECS: u64 = 30;

/// Maximum bytes read from each `git` subprocess pipe (`stdout` and `stderr`, 2 MiB).
pub const MAX_GIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum redacted `stderr` characters included in returned `git` errors.
const MAX_GIT_STDERR_CHARS: usize = 8_192;

/// Maximum allowed size of `.hermes-worktrees.json` on disk (2 MiB).
const MAX_WORKTREE_REGISTRY_BYTES: usize = 2 * 1024 * 1024;

/// Grace period for draining child stdout/stderr reader tasks once `git` exits.
const GIT_PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

#[cfg(windows)]
const GIT_CONFIG_GLOBAL_NULL: &str = "NUL";
#[cfg(not(windows))]
const GIT_CONFIG_GLOBAL_NULL: &str = "/dev/null";

#[cfg(windows)]
const GIT_HOOKS_PATH_NULL_ARG: &str = "core.hooksPath=NUL";
#[cfg(not(windows))]
const GIT_HOOKS_PATH_NULL_ARG: &str = "core.hooksPath=/dev/null";

/// Minimal safe environment variable allowlist forwarded into `git` subprocesses.
const SAFE_GIT_ENV_KEYS: &[&str] = &["PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM"];

const MAX_GIT_METADATA_BYTES: usize = 64 * 1024;
const MAX_SYMLINK_HOPS: usize = 40;

#[derive(Debug)]
enum PathStep {
    Prefix(OsString),
    RootDir,
    ParentDir,
    Normal(OsString),
}

fn path_steps(path: &Path) -> Vec<PathStep> {
    path.components()
        .filter_map(|component| match component {
            Component::Prefix(prefix) => Some(PathStep::Prefix(prefix.as_os_str().to_os_string())),
            Component::RootDir => Some(PathStep::RootDir),
            Component::CurDir => None,
            Component::ParentDir => Some(PathStep::ParentDir),
            Component::Normal(segment) => Some(PathStep::Normal(segment.to_os_string())),
        })
        .collect()
}

fn is_filesystem_root(path: &Path) -> bool {
    matches!(
        path.components().next_back(),
        None | Some(Component::RootDir | Component::Prefix(_))
    )
}

fn resolved_path(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() {
        return None;
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    if let Ok(resolved) = std::fs::canonicalize(&absolute) {
        return Some(resolved);
    }

    let mut resolved = PathBuf::new();
    let mut pending: VecDeque<PathStep> = path_steps(&absolute).into();
    let mut missing_depth = 0_usize;
    let mut symlink_hops = 0_usize;

    while let Some(step) = pending.pop_front() {
        match step {
            PathStep::Prefix(prefix) => {
                resolved.push(prefix);
                missing_depth = 0;
            }
            PathStep::RootDir => {
                resolved.push(Component::RootDir.as_os_str());
                missing_depth = 0;
            }
            PathStep::ParentDir => {
                if missing_depth > 0 {
                    resolved.pop();
                    missing_depth -= 1;
                    if missing_depth == 0
                        && let Ok(canonical) = std::fs::canonicalize(&resolved)
                    {
                        resolved = canonical;
                    }
                } else if !is_filesystem_root(&resolved) {
                    resolved.pop();
                    if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                        resolved = canonical;
                    }
                }
            }
            PathStep::Normal(segment) => {
                resolved.push(segment);
                if missing_depth > 0 {
                    missing_depth = missing_depth.saturating_add(1);
                    continue;
                }
                if let Ok(canonical) = std::fs::canonicalize(&resolved) {
                    resolved = canonical;
                    continue;
                }
                if let Ok(metadata) = std::fs::symlink_metadata(&resolved)
                    && metadata.file_type().is_symlink()
                {
                    symlink_hops = symlink_hops.saturating_add(1);
                    if symlink_hops > MAX_SYMLINK_HOPS {
                        return None;
                    }
                    let target = std::fs::read_link(&resolved).ok()?;
                    if target.as_os_str().is_empty() {
                        return None;
                    }
                    if target.is_absolute() {
                        resolved.clear();
                    } else {
                        resolved.pop();
                    }
                    for next_step in path_steps(&target).into_iter().rev() {
                        pending.push_front(next_step);
                    }
                    continue;
                }
                missing_depth = 1;
            }
        }
    }

    (!resolved.as_os_str().is_empty()).then_some(resolved)
}

/// Find the nearest canonical checkout root containing `path`, without spawning Git.
///
/// Existing paths are canonicalized directly. For a missing path, its nearest existing ancestor is
/// canonicalized and the missing suffix is retained. A checkout is recognized by a `.git` directory
/// or regular file, including the marker used by a linked worktree.
pub fn git_toplevel(path: &Path) -> Option<PathBuf> {
    let mut current = resolved_path(path)?;
    if !current.is_dir() {
        current = current.parent()?.to_path_buf();
    }
    loop {
        if std::fs::symlink_metadata(current.join(".git"))
            .is_ok_and(|metadata| metadata.is_dir() || metadata.is_file())
        {
            return Some(current);
        }
        if !current.pop() {
            return None;
        }
    }
}

fn checkout_git_dir(root: &Path) -> Option<PathBuf> {
    let marker = root.join(".git");
    let metadata = std::fs::symlink_metadata(&marker).ok()?;
    if metadata.is_dir() {
        return std::fs::canonicalize(marker).ok();
    }
    if !metadata.is_file() {
        return None;
    }

    let pointer = read_to_string_bounded(&marker, MAX_GIT_METADATA_BYTES, "gitdir pointer").ok()?;
    let pointer = pointer.strip_prefix('\u{feff}').unwrap_or(&pointer).trim();
    let raw_git_dir = pointer.strip_prefix("gitdir:")?.trim();
    if raw_git_dir.is_empty() {
        return None;
    }
    let git_dir = Path::new(raw_git_dir);
    let git_dir = if git_dir.is_absolute() {
        git_dir.to_path_buf()
    } else {
        root.join(git_dir)
    };
    std::fs::canonicalize(git_dir).ok()
}

fn common_git_dir(root: &Path) -> Option<PathBuf> {
    let marker = root.join(".git");
    if !std::fs::symlink_metadata(&marker)
        .ok()?
        .file_type()
        .is_file()
    {
        return None;
    }
    let canonical_marker = std::fs::canonicalize(&marker).ok()?;
    let git_dir = checkout_git_dir(root)?;
    let raw_common = read_to_string_bounded(
        &git_dir.join("commondir"),
        MAX_GIT_METADATA_BYTES,
        "git common directory pointer",
    )
    .ok()?;
    let raw_common = raw_common
        .strip_prefix('\u{feff}')
        .unwrap_or(&raw_common)
        .trim();
    if raw_common.is_empty() {
        return None;
    }
    let common_dir = std::fs::canonicalize(git_dir.join(raw_common)).ok()?;

    // Verify `git_dir` is a direct `<common_dir>/worktrees/<name>` directory whose `gitdir`
    // file points back to `root/.git`, blocking forged `.git` pointers from spoofing ownership.
    let worktrees_dir = common_dir.join("worktrees");
    if git_dir.parent() != Some(worktrees_dir.as_path()) {
        return None;
    }
    let raw_back_ref = read_to_string_bounded(
        &git_dir.join("gitdir"),
        MAX_GIT_METADATA_BYTES,
        "git worktree back-reference",
    )
    .ok()?;
    let raw_back_ref = raw_back_ref
        .strip_prefix('\u{feff}')
        .unwrap_or(&raw_back_ref)
        .trim();
    if raw_back_ref.is_empty() {
        return None;
    }
    let back_ref = Path::new(raw_back_ref);
    let back_ref = if back_ref.is_absolute() {
        back_ref.to_path_buf()
    } else {
        git_dir.join(back_ref)
    };
    let canonical_back_ref = std::fs::canonicalize(back_ref).ok()?;
    (canonical_back_ref == canonical_marker).then_some(common_dir)
}

/// Resolve `root` to its main checkout using only bounded reads of local Git metadata.
///
/// For separate Git directories, a registered checkout whose own `.git` file points directly to
/// the canonical common directory takes precedence over inferring a checkout from storage paths.
/// Invalid, non-regular, non-UTF-8, or oversized metadata falls back to the canonical/original root.
pub fn resolve_main_checkout(root: &Path, registered_folders: &[PathBuf]) -> PathBuf {
    if root.as_os_str().is_empty() {
        return PathBuf::new();
    }
    let resolved_root = resolved_path(root).unwrap_or_else(|| root.to_path_buf());
    let Some(common_dir) = common_git_dir(&resolved_root) else {
        return resolved_root;
    };

    for folder in registered_folders {
        let Some(top) = git_toplevel(folder) else {
            continue;
        };
        let marker = top.join(".git");
        if !std::fs::symlink_metadata(&marker).is_ok_and(|metadata| metadata.is_file()) {
            continue;
        }
        if checkout_git_dir(&top).as_deref() == Some(common_dir.as_path()) {
            return top;
        }
    }

    if common_dir.file_name() == Some(std::ffi::OsStr::new(".git"))
        && let Some(parent) = common_dir.parent()
    {
        return parent.to_path_buf();
    }
    resolved_root
}

fn deepest_owner<'a, T>(target: &Path, folders: &[(PathBuf, &'a T)]) -> Option<&'a T> {
    let mut best: Option<(usize, &'a T)> = None;
    for (folder, owner) in folders {
        if !target.starts_with(folder) {
            continue;
        }
        let depth = folder.components().count();
        if best.is_none_or(|(best_depth, _)| depth > best_depth) {
            best = Some((depth, *owner));
        }
    }
    best.map(|(_, owner)| owner)
}

/// Return the registered folder value owning `target`, without spawning Git.
///
/// Both containment and ranking use canonical paths. The deepest matching folder wins, and exact
/// depth ties retain the earliest registration. Direct matches take precedence. Otherwise, a linked
/// worktree is translated through its common Git directory into the main checkout and matched again
/// with the same canonical-path rules.
pub fn resolve_folder_owner<'a, T>(target: &Path, folders: &'a [(PathBuf, T)]) -> Option<&'a T> {
    if target.as_os_str().is_empty() || folders.is_empty() {
        return None;
    }
    let resolved_target = resolved_path(target)?;
    let resolved_folders: Vec<(PathBuf, &T)> = folders
        .iter()
        .filter_map(|(folder, owner)| Some((resolved_path(folder)?, owner)))
        .collect();
    if let Some(owner) = deepest_owner(&resolved_target, &resolved_folders) {
        return Some(owner);
    }

    let top = git_toplevel(&resolved_target)?;
    let registered_folders: Vec<PathBuf> =
        folders.iter().map(|(folder, _)| folder.clone()).collect();
    let main_checkout = resolve_main_checkout(&top, &registered_folders);
    if main_checkout == top {
        return None;
    }
    let relative = resolved_target.strip_prefix(&top).ok()?;
    let translated = resolved_path(&main_checkout.join(relative))?;
    deepest_owner(&translated, &resolved_folders)
}

/// Metadata describing an active Git worktree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeInfo {
    /// Logical worktree identifier (or directory basename for unmanaged worktrees).
    pub name: String,
    /// Checked-out branch name (empty if detached or bare).
    pub branch: String,
    /// Filesystem path of the worktree checkout.
    pub path: PathBuf,
    /// Resolved `HEAD` commit hash, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_commit: Option<String>,
    /// UTC timestamp when Hermes created/registered this worktree.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Whether this entry represents the bare main repository.
    #[serde(default)]
    pub is_bare: bool,
    /// Whether `HEAD` is detached in this worktree.
    #[serde(default)]
    pub is_detached: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct WorktreeRegistry {
    #[serde(default)]
    entries: BTreeMap<String, WorktreeInfo>,
}

impl WorktreeRegistry {
    fn load(path: &Path) -> HermesResult<Self> {
        reject_symlink(path)?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = read_to_string_bounded(path, MAX_WORKTREE_REGISTRY_BYTES, "worktree registry")?;
        let parsed: Self = serde_json::from_str(&raw)?;
        Ok(parsed)
    }

    fn save_atomic(&self, path: &Path) -> HermesResult<()> {
        let bytes = serde_json::to_vec_pretty(self)?;
        atomic_write_private(path, &bytes)
    }
}

/// Strictly validate a Git branch name, ref, or worktree identifier.
///
/// Enforces:
/// - Non-empty and at most [`MAX_GIT_IDENTIFIER_LEN`] bytes
/// - Never starts with `-` (prevents Git CLI option injection)
/// - Never contains `..` or `//`
/// - Never starts or ends with `/`
/// - Only ASCII alphanumeric characters plus `-`, `_`, and `/`
pub fn validate_git_identifier(value: &str) -> HermesResult<()> {
    if value.is_empty() || value.len() > MAX_GIT_IDENTIFIER_LEN {
        return Err(HermesError::Validation(format!(
            "git identifier '{value}' must be 1..={MAX_GIT_IDENTIFIER_LEN} bytes"
        )));
    }
    if value.starts_with('-') {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not start with '-'"
        )));
    }
    if value.contains("..") {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' must not contain '..'"
        )));
    }
    if value.starts_with('/') || value.ends_with('/') || value.contains("//") {
        return Err(HermesError::Validation(format!(
            "git identifier '{value}' has malformed '/' separators"
        )));
    }
    if !value
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'/'))
    {
        return Err(HermesError::Security(format!(
            "git identifier '{value}' may only contain ASCII alphanumeric, '-', '_', or '/'"
        )));
    }
    Ok(())
}

/// Manager for isolated Git worktrees backed by argv-only `git` subprocesses and an atomic registry.
#[derive(Debug, Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
    worktrees_base: PathBuf,
}

impl WorktreeManager {
    /// Construct a manager operating on `repo_root` and placing isolated worktrees under `worktrees_base`.
    pub fn new(
        repo_root: impl Into<PathBuf>,
        worktrees_base: impl Into<PathBuf>,
    ) -> HermesResult<Self> {
        let repo_raw = repo_root.into();
        let repo_root = std::fs::canonicalize(&repo_raw).map_err(|err| {
            HermesError::Validation(format!(
                "git repository root '{}' cannot be resolved: {err}",
                repo_raw.display()
            ))
        })?;
        let base_raw = worktrees_base.into();
        ensure_private_dir(&base_raw)?;
        let worktrees_base = std::fs::canonicalize(&base_raw)?;
        Ok(Self {
            repo_root,
            worktrees_base,
        })
    }

    /// Canonical main Git repository root.
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Canonical base directory where isolated worktrees are created.
    pub fn worktrees_base(&self) -> &Path {
        &self.worktrees_base
    }

    /// Path to the active worktree JSON registry.
    pub fn registry_path(&self) -> PathBuf {
        self.worktrees_base.join(WORKTREE_REGISTRY_FILENAME)
    }

    fn registry_lock_path(&self) -> PathBuf {
        self.worktrees_base.join(WORKTREE_REGISTRY_LOCK_FILENAME)
    }

    async fn load_registry_locked(&self) -> HermesResult<WorktreeRegistry> {
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            WorktreeRegistry::load(&registry_path)
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }

    async fn update_registry_locked<F, R>(&self, mutate: F) -> HermesResult<R>
    where
        F: FnOnce(&mut WorktreeRegistry) -> (bool, R) + Send + 'static,
        R: Send + 'static,
    {
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            let mut registry = WorktreeRegistry::load(&registry_path)?;
            let (dirty, output) = mutate(&mut registry);
            if dirty {
                registry.save_atomic(&registry_path)?;
            }
            Ok(output)
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }

    /// Return all worktrees currently recorded in the Hermes registry.
    pub fn registered_worktrees(&self) -> HermesResult<Vec<WorktreeInfo>> {
        let _guard = acquire_exclusive_lock(&self.registry_lock_path(), "worktree registry lock")?;
        let registry = WorktreeRegistry::load(&self.registry_path())?;
        Ok(registry.entries.into_values().collect())
    }

    /// Create a new isolated Git worktree at `<worktrees_base>/<name>` on new branch `branch`,
    /// optionally starting from `base_ref` (defaults to repository `HEAD`).
    pub async fn create(
        &self,
        name: &str,
        branch: &str,
        base_ref: Option<&str>,
    ) -> HermesResult<WorktreeInfo> {
        validate_git_identifier(name)?;
        validate_git_identifier(branch)?;
        if let Some(base) = base_ref {
            validate_git_identifier(base)?;
        }

        let policy = PathPolicy::new(&self.worktrees_base)?;
        let target_path = policy.check_write(Path::new(name))?;
        if target_path.exists() {
            return Err(HermesError::Validation(format!(
                "worktree target '{}' already exists",
                target_path.display()
            )));
        }
        if let Some(parent) = target_path.parent()
            && parent != self.worktrees_base
        {
            ensure_private_dir(parent)?;
        }

        let target_str = target_path.to_str().ok_or_else(|| {
            HermesError::Validation("worktree target path must be valid UTF-8".to_owned())
        })?;

        let mut args: Vec<&str> = vec!["worktree", "add", "-b", branch, target_str];
        if let Some(base) = base_ref {
            args.push(base);
        }
        let _ = run_git(&self.repo_root, &args).await?;

        let canonical_target = std::fs::canonicalize(&target_path).unwrap_or(target_path);
        let head_commit = run_git(&canonical_target, &["rev-parse", "HEAD"])
            .await
            .ok()
            .map(|sha| sha.trim().to_owned())
            .filter(|sha| !sha.is_empty());

        let info = WorktreeInfo {
            name: name.to_owned(),
            branch: branch.to_owned(),
            path: canonical_target,
            head_commit,
            created_at: OffsetDateTime::now_utc(),
            is_bare: false,
            is_detached: false,
        };

        let name_owned = name.to_owned();
        let info_clone = info.clone();
        self.update_registry_locked(move |registry| {
            registry.entries.insert(name_owned, info_clone);
            (true, ())
        })
        .await?;
        Ok(info)
    }

    /// List all Git worktrees reported by `git worktree list --porcelain`, enriched with
    /// tracked Hermes registry metadata where available.
    pub async fn list(&self) -> HermesResult<Vec<WorktreeInfo>> {
        let stdout = run_git(&self.repo_root, &["worktree", "list", "--porcelain"]).await?;
        let registry = self.load_registry_locked().await?;
        let by_path: BTreeMap<PathBuf, &WorktreeInfo> = registry
            .entries
            .values()
            .map(|info| {
                let key = std::fs::canonicalize(&info.path).unwrap_or_else(|_| info.path.clone());
                (key, info)
            })
            .collect();

        Ok(parse_porcelain_worktrees(&stdout, &by_path))
    }

    /// Capture the unified diff (`git diff HEAD`) inside worktree `name`, optionally writing
    /// the patch atomically to `output_path`.
    pub async fn archive_diff(
        &self,
        name: &str,
        output_path: Option<&Path>,
    ) -> HermesResult<String> {
        validate_git_identifier(name)?;
        let wt_path = self.resolve_existing_worktree(name).await?;
        let diff = run_git(
            &wt_path,
            &["diff", "--no-ext-diff", "--no-textconv", "HEAD"],
        )
        .await?;
        if let Some(dest) = output_path {
            atomic_write_private(dest, diff.as_bytes())?;
        }
        Ok(diff)
    }

    /// Remove worktree `name` via `git worktree remove` and drop it from the active registry.
    pub async fn remove(&self, name: &str, force: bool) -> HermesResult<()> {
        validate_git_identifier(name)?;
        let wt_path = self.resolve_existing_worktree(name).await?;
        let wt_str = wt_path.to_str().ok_or_else(|| {
            HermesError::Validation("worktree path must be valid UTF-8".to_owned())
        })?;

        let args: Vec<&str> = if force {
            vec!["worktree", "remove", "--force", wt_str]
        } else {
            vec!["worktree", "remove", wt_str]
        };
        let _ = run_git(&self.repo_root, &args).await?;

        let name_owned = name.to_owned();
        self.update_registry_locked(move |registry| {
            let removed = registry.entries.remove(&name_owned).is_some();
            (removed, ())
        })
        .await?;
        Ok(())
    }

    /// Prune stale worktree administrative files via `git worktree prune --verbose` and
    /// reconcile the Hermes registry by dropping vanished worktree paths.
    pub async fn prune(&self) -> HermesResult<String> {
        let output = run_git(&self.repo_root, &["worktree", "prune", "--verbose"]).await?;
        self.update_registry_locked(|registry| {
            let before = registry.entries.len();
            registry.entries.retain(|_, info| info.path.exists());
            (registry.entries.len() != before, ())
        })
        .await?;
        Ok(output)
    }

    /// Alias for [`WorktreeManager::prune`] that cleans up stale Git worktrees and registry entries.
    pub async fn gc(&self) -> HermesResult<String> {
        self.prune().await
    }

    async fn resolve_existing_worktree(&self, name: &str) -> HermesResult<PathBuf> {
        let lock_path = self.registry_lock_path();
        let registry_path = self.registry_path();
        let base = self.worktrees_base.clone();
        let name_owned = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let _guard = acquire_exclusive_lock(&lock_path, "worktree registry lock")?;
            let registry = WorktreeRegistry::load(&registry_path)?;
            let policy = PathPolicy::new(&base)?;
            let candidate = if let Some(entry) = registry.entries.get(&name_owned) {
                if entry.path == base {
                    return Err(HermesError::Security(
                        "worktree registry entry must not point to worktrees base directory"
                            .to_owned(),
                    ));
                }
                policy.check_read(&entry.path)?
            } else {
                policy.check_read(Path::new(&name_owned))?
            };
            if candidate == base || candidate == policy.root() {
                return Err(HermesError::Security(
                    "worktree path must not resolve to worktrees base directory".to_owned(),
                ));
            }
            Ok(candidate)
        })
        .await
        .map_err(|err| HermesError::Tool(format!("worktree registry lock task failed: {err}")))?
    }
}

/// Construct the minimal allowlisted environment passed to `git` after `env_clear()`.
///
/// Explicitly retains only `PATH`, `HOME`, `USER`, `LANG`, `LC_ALL`, and `TERM` from
/// `inherited`, pins `GIT_TERMINAL_PROMPT=0` and `GIT_CONFIG_NOSYSTEM=1`, and strips
/// dynamic-linker hooks (`LD_PRELOAD`), Git execution hooks (`GIT_SSH_COMMAND`,
/// `GIT_EXTERNAL_DIFF`, `GIT_EXEC_PATH`), and arbitrary ambient secrets.
pub(crate) fn build_safe_git_env<I, K, V>(inherited: I) -> BTreeMap<String, String>
where
    I: IntoIterator<Item = (K, V)>,
    K: AsRef<str>,
    V: AsRef<str>,
{
    let mut env = BTreeMap::new();
    for (key, value) in inherited {
        let key_str = key.as_ref();
        if SAFE_GIT_ENV_KEYS.contains(&key_str) {
            env.insert(key_str.to_owned(), value.as_ref().to_owned());
        }
    }
    env.insert("GIT_TERMINAL_PROMPT".to_owned(), "0".to_owned());
    env.insert("GIT_CONFIG_NOSYSTEM".to_owned(), "1".to_owned());
    env.insert(
        "GIT_CONFIG_GLOBAL".to_owned(),
        GIT_CONFIG_GLOBAL_NULL.to_owned(),
    );
    env
}

/// Build an argv-only `git` [`Command`] with a cleared, allowlisted environment,
/// disabled repository hooks/fsmonitor/sshCommand, null stdin, piped stdout/stderr,
/// dedicated Unix process group, and `kill_on_drop(true)`.
pub(crate) fn build_git_command(cwd: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new("git");
    cmd.args([
        "-c",
        GIT_HOOKS_PATH_NULL_ARG,
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.sshCommand=false",
    ])
    .args(args)
    .current_dir(cwd)
    .env_clear()
    .envs(build_safe_git_env(std::env::vars()))
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    cmd
}

#[cfg(unix)]
fn valid_process_group_id(pgid: u32) -> Option<i32> {
    i32::try_from(pgid).ok().filter(|&p| p > 1)
}

#[cfg(unix)]
fn kill_process_group_sync(pgid: u32) {
    let Some(pgid) = valid_process_group_id(pgid) else {
        return;
    };
    let target = format!("-{pgid}");
    for bin in ["/bin/kill", "/usr/bin/kill"] {
        match std::process::Command::new(bin)
            .args(["-s", "KILL", "--", &target])
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
        {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) | Err(_) => return,
        }
    }
}

#[cfg(not(unix))]
const fn kill_process_group_sync(_pgid: u32) {}

#[cfg(unix)]
async fn kill_process_group_async(pgid: u32) {
    let Some(pgid) = valid_process_group_id(pgid) else {
        return;
    };
    let target = format!("-{pgid}");
    for bin in ["/bin/kill", "/usr/bin/kill"] {
        let mut cmd = Command::new(bin);
        cmd.args(["-s", "KILL", "--", &target])
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, cmd.status()).await {
            Ok(Err(err)) if err.kind() == std::io::ErrorKind::NotFound => {}
            Ok(Ok(_) | Err(_)) | Err(_) => return,
        }
    }
}

#[cfg(not(unix))]
async fn kill_process_group_async(_pgid: u32) {}

struct ProcessGroupGuard {
    pgid: Option<u32>,
    armed: bool,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid, armed: true }
    }

    async fn kill_now(&mut self) {
        if self.armed {
            if let Some(pgid) = self.pgid {
                kill_process_group_async(pgid).await;
            }
            self.armed = false;
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.armed
            && let Some(pgid) = self.pgid
        {
            kill_process_group_sync(pgid);
        }
    }
}

fn truncate_chars(input: &str, max_chars: usize) -> String {
    const SUFFIX: &str = "... (truncated)";
    let count = input.chars().count();
    if count <= max_chars {
        return input.to_owned();
    }
    if max_chars <= SUFFIX.len() {
        return input.chars().take(max_chars).collect();
    }
    let keep = max_chars - SUFFIX.len();
    let mut out: String = input.chars().take(keep).collect();
    out.push_str(SUFFIX);
    out
}

async fn read_pipe_bounded<R>(pipe: R, max_bytes: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut limited = pipe.take(limit);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf).await?;
    let exceeded = buf.len() > max_bytes;
    if exceeded {
        buf.truncate(max_bytes);
    }
    Ok((buf, exceeded))
}

async fn run_git(cwd: &Path, args: &[&str]) -> HermesResult<String> {
    run_git_with_limits(
        cwd,
        args,
        Duration::from_secs(DEFAULT_GIT_TIMEOUT_SECS),
        MAX_GIT_OUTPUT_BYTES,
    )
    .await
}

pub(crate) async fn run_git_with_limits(
    cwd: &Path,
    args: &[&str],
    timeout: Duration,
    max_output_bytes: usize,
) -> HermesResult<String> {
    let mut child = build_git_command(cwd, args)
        .spawn()
        .map_err(|err| HermesError::Tool(format!("failed executing git command: {err}")))?;
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stdout pipe".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stderr pipe".to_owned()))?;

    let mut stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, max_output_bytes));
    let mut stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, max_output_bytes));

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => {
            pg_guard.disarm();
            status
        }
        Ok(Err(err)) => {
            pg_guard.kill_now().await;
            let _ = child.kill().await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Tool(format!(
                "failed waiting for git command: {err}"
            )));
        }
        Err(_) => {
            // Signal the entire process group before reaping `child` so the PGID cannot be reused.
            pg_guard.kill_now().await;
            let _ = child.kill().await;
            let _ = tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, child.wait()).await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "git {} timed out after {:?}",
                args.join(" "),
                timeout
            )));
        }
    };

    let (stdout_bytes, stdout_exceeded) =
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, &mut stdout_task).await {
            Ok(Ok(Ok(res))) => res,
            Ok(Ok(Err(err))) => {
                stderr_task.abort();
                return Err(HermesError::Tool(format!(
                    "failed reading git stdout: {err}"
                )));
            }
            Ok(Err(err)) => {
                stderr_task.abort();
                return Err(HermesError::Tool(format!(
                    "git stdout reader task failed: {err}"
                )));
            }
            Err(_) => {
                stdout_task.abort();
                stderr_task.abort();
                return Err(HermesError::Timeout(
                    "timed out draining git stdout pipe".to_owned(),
                ));
            }
        };

    let (stderr_bytes, _stderr_exceeded) =
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, &mut stderr_task).await {
            Ok(Ok(Ok(res))) => res,
            Ok(Ok(Err(err))) => {
                return Err(HermesError::Tool(format!(
                    "failed reading git stderr: {err}"
                )));
            }
            Ok(Err(err)) => {
                return Err(HermesError::Tool(format!(
                    "git stderr reader task failed: {err}"
                )));
            }
            Err(_) => {
                stderr_task.abort();
                return Err(HermesError::Timeout(
                    "timed out draining git stderr pipe".to_owned(),
                ));
            }
        };

    if stdout_exceeded {
        return Err(HermesError::Tool(format!(
            "git {} stdout exceeded limit ({max_output_bytes} bytes)",
            args.join(" ")
        )));
    }

    if !status.success() {
        let stderr_raw = String::from_utf8_lossy(&stderr_bytes);
        let stderr_redacted = Redactor::redact_text(stderr_raw.trim(), None);
        let stderr_clean = truncate_chars(&stderr_redacted, MAX_GIT_STDERR_CHARS);
        return Err(HermesError::Tool(format!(
            "git {} failed (exit {:?}): {stderr_clean}",
            args.join(" "),
            status.code()
        )));
    }

    Ok(String::from_utf8_lossy(&stdout_bytes).into_owned())
}

fn parse_porcelain_worktrees(
    porcelain: &str,
    registry_by_path: &BTreeMap<PathBuf, &WorktreeInfo>,
) -> Vec<WorktreeInfo> {
    let mut results = Vec::new();
    let mut current_path: Option<PathBuf> = None;
    let mut current_head: Option<String> = None;
    let mut current_branch = String::new();
    let mut is_bare = false;
    let mut is_detached = false;

    let flush = |results: &mut Vec<WorktreeInfo>,
                 path_opt: &mut Option<PathBuf>,
                 head_opt: &mut Option<String>,
                 branch: &mut String,
                 bare: &mut bool,
                 detached: &mut bool| {
        if let Some(path) = path_opt.take() {
            let canonical = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            let tracked = registry_by_path.get(&canonical);
            let name = tracked.map_or_else(
                || {
                    canonical
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("worktree")
                        .to_owned()
                },
                |info| info.name.clone(),
            );
            let created_at = tracked.map_or_else(OffsetDateTime::now_utc, |info| info.created_at);
            results.push(WorktreeInfo {
                name,
                branch: std::mem::take(branch),
                path: canonical,
                head_commit: head_opt.take(),
                created_at,
                is_bare: *bare,
                is_detached: *detached,
            });
            *bare = false;
            *detached = false;
        }
    };

    for line in porcelain.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush(
                &mut results,
                &mut current_path,
                &mut current_head,
                &mut current_branch,
                &mut is_bare,
                &mut is_detached,
            );
            continue;
        }
        if let Some(path_str) = trimmed.strip_prefix("worktree ") {
            flush(
                &mut results,
                &mut current_path,
                &mut current_head,
                &mut current_branch,
                &mut is_bare,
                &mut is_detached,
            );
            current_path = Some(PathBuf::from(path_str));
        } else if let Some(sha) = trimmed.strip_prefix("HEAD ") {
            current_head = Some(sha.to_owned());
        } else if let Some(branch_ref) = trimmed.strip_prefix("branch ") {
            branch_ref
                .strip_prefix("refs/heads/")
                .unwrap_or(branch_ref)
                .clone_into(&mut current_branch);
        } else if trimmed == "bare" {
            is_bare = true;
        } else if trimmed == "detached" {
            is_detached = true;
        }
    }

    flush(
        &mut results,
        &mut current_path,
        &mut current_head,
        &mut current_branch,
        &mut is_bare,
        &mut is_detached,
    );

    results
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod ownership_tests {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use tempfile::{TempDir, tempdir};

    use super::{git_toplevel, resolve_folder_owner, resolve_main_checkout, resolved_path};

    fn write(path: &Path, contents: impl AsRef<[u8]>) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, contents).unwrap();
    }

    fn canonical(path: &Path) -> PathBuf {
        std::fs::canonicalize(path).unwrap()
    }

    fn git(cwd: &Path, args: &[&str]) {
        let output = Command::new("git")
            .args(args)
            .current_dir(cwd)
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn init_repo(parent: &Path, main: &Path, separate_git_dir: Option<&Path>) {
        std::fs::create_dir_all(main.join("pkg")).unwrap();
        if let Some(storage_parent) = separate_git_dir.and_then(Path::parent) {
            std::fs::create_dir_all(storage_parent).unwrap();
        }
        let main_arg = main.to_str().unwrap();
        let separate_arg = separate_git_dir.map(|path| path.to_str().unwrap());
        let mut init = vec!["init", "-q", "-b", "main"];
        if let Some(storage) = separate_arg {
            init.extend(["--separate-git-dir", storage]);
        }
        init.push(main_arg);
        git(parent, &init);
        git(
            main,
            &[
                "-c",
                "user.name=Hermes Test",
                "-c",
                "user.email=hermes-test@example.invalid",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                "initial",
            ],
        );
    }

    #[test]
    #[cfg(unix)]
    fn direct_ownership_uses_resolved_depth_and_deterministic_ties() {
        let temp = tempdir().unwrap();
        let parent = temp.path().join("parent");
        let child = parent.join("child");
        std::fs::create_dir_all(&child).unwrap();
        std::fs::create_dir(parent.join(".git")).unwrap();
        write(&child.join("file.txt"), "contents");
        let alias = temp.path().join("a-much-longer-alias-to-the-parent");
        std::os::unix::fs::symlink(&parent, &alias).unwrap();

        assert_eq!(
            git_toplevel(&child.join("file.txt")),
            Some(canonical(&parent))
        );
        assert_eq!(
            git_toplevel(&alias.join("child/missing/deep")),
            Some(canonical(&parent))
        );

        let folders = vec![
            (alias.clone(), "parent"),
            (child.clone(), "child"),
            (parent.clone(), "first tied parent"),
            (parent.clone(), "second tied parent"),
        ];
        assert_eq!(
            resolve_folder_owner(&alias.join("child/missing/deep"), &folders).copied(),
            Some("child")
        );
        assert_eq!(
            resolve_folder_owner(&parent.join("other"), &folders).copied(),
            Some("parent")
        );

        let tied = vec![(parent.clone(), "first"), (parent, "second")];
        assert_eq!(resolve_folder_owner(&child, &tied).copied(), Some("first"));
        assert_eq!(resolve_folder_owner(temp.path(), &folders), None);
        assert_eq!(resolve_folder_owner(Path::new(""), &folders), None);
    }

    #[test]
    #[cfg(unix)]
    fn external_linked_worktree_maps_to_main_checkout_but_a_clone_does_not() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("app");
        let feature = temp.path().join("app-feature");
        let fork = temp.path().join("app-fork");
        init_repo(temp.path(), &main, None);
        git(
            &main,
            &[
                "remote",
                "add",
                "origin",
                "https://example.invalid/team/app.git",
            ],
        );
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                feature.to_str().unwrap(),
            ],
        );
        git(
            temp.path(),
            &[
                "clone",
                "-q",
                main.to_str().unwrap(),
                fork.to_str().unwrap(),
            ],
        );
        let alias = temp.path().join("a-much-longer-path-to-app");
        std::os::unix::fs::symlink(&main, &alias).unwrap();
        let folders = vec![(alias, "app"), (main.join("pkg"), "pkg")];

        let top = git_toplevel(&feature).unwrap();
        assert_eq!(top, canonical(&feature));
        assert_eq!(
            resolve_main_checkout(&top, std::slice::from_ref(&main)),
            canonical(&main)
        );
        assert_eq!(
            resolve_folder_owner(&feature, &folders).copied(),
            Some("app")
        );
        assert_eq!(
            resolve_folder_owner(&feature.join("pkg/deep"), &folders).copied(),
            Some("pkg")
        );
        assert_eq!(resolve_folder_owner(&fork, &folders), None);
        assert_eq!(resolve_folder_owner(&fork.join("pkg"), &folders), None);

        let mut direct_folders = vec![(feature.clone(), "feature")];
        direct_folders.extend(folders.clone());
        assert_eq!(
            resolve_folder_owner(&feature.join("pkg"), &direct_folders).copied(),
            Some("feature")
        );

        git(&main, &["worktree", "remove", feature.to_str().unwrap()]);
        assert_eq!(resolve_folder_owner(&feature, &folders), None);
        assert_eq!(resolve_folder_owner(&main, &folders).copied(), Some("app"));
    }

    #[test]
    #[cfg(unix)]
    fn separate_git_dirs_prefer_the_registered_checkout_over_storage_inference() {
        for storage_name in ["metadata", "nested/.git"] {
            let temp = tempdir().unwrap();
            let main = temp.path().join("app");
            let feature = temp.path().join("feature");
            let storage = temp.path().join(storage_name);
            init_repo(temp.path(), &main, Some(&storage));
            git(
                &main,
                &[
                    "worktree",
                    "add",
                    "-q",
                    "--detach",
                    feature.to_str().unwrap(),
                ],
            );
            let alias = temp.path().join("a-much-longer-path-to-app");
            std::os::unix::fs::symlink(&main, &alias).unwrap();
            let storage_decoy = if storage_name.ends_with("/.git") {
                storage.parent().unwrap().to_path_buf()
            } else {
                storage.clone()
            };
            let folders = vec![
                (storage_decoy, "storage"),
                (alias, "app"),
                (main.join("pkg"), "pkg"),
            ];
            let registered: Vec<PathBuf> =
                folders.iter().map(|(folder, _)| folder.clone()).collect();
            let top = git_toplevel(&feature).unwrap();

            assert_eq!(resolve_main_checkout(&top, &registered), canonical(&main));
            assert_eq!(
                resolve_folder_owner(&feature, &folders).copied(),
                Some("app")
            );
            assert_eq!(
                resolve_folder_owner(&feature.join("pkg/deep"), &folders).copied(),
                Some("pkg")
            );

            let without_registration = resolve_main_checkout(&top, &[]);
            if storage_name.ends_with("/.git") {
                assert_eq!(
                    without_registration,
                    storage.parent().map(canonical).unwrap()
                );
            } else {
                assert_eq!(without_registration, canonical(&feature));
            }
        }
    }

    #[test]
    fn bom_and_relative_git_metadata_pointers_resolve_without_git() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let feature = temp.path().join("feature");
        let storage = temp.path().join("storage");
        let feature_git_dir = storage.join("worktrees/feature");
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(&feature).unwrap();
        std::fs::create_dir_all(&feature_git_dir).unwrap();
        write(&main.join(".git"), "\u{feff}gitdir: ../storage\n");
        write(
            &feature.join(".git"),
            "\u{feff}gitdir: ../storage/worktrees/feature\n",
        );
        write(&feature_git_dir.join("commondir"), "\u{feff}../..\n");
        write(
            &feature_git_dir.join("gitdir"),
            "\u{feff}../../../feature/.git\n",
        );

        let top = git_toplevel(&feature.join("docs/missing")).unwrap();
        assert_eq!(top, canonical(&feature));
        assert_eq!(
            resolve_main_checkout(&top, std::slice::from_ref(&main)),
            canonical(&main)
        );
        assert_eq!(
            resolve_folder_owner(&feature.join("docs/missing"), &[(main.clone(), "main")],)
                .copied(),
            Some("main")
        );
    }

    #[test]
    fn malformed_and_oversized_git_metadata_fails_safely() {
        let malformed_cases: Vec<(&str, Vec<u8>)> = vec![
            ("not-a-pointer", b"ref: refs/heads/main\n".to_vec()),
            ("empty-pointer", b"gitdir:  \n".to_vec()),
            ("not-utf8", vec![0xff, 0xfe, 0xfd]),
            ("nothing", Vec::new()),
        ];
        for (name, marker) in malformed_cases {
            let temp = tempdir().unwrap();
            let root = temp.path().join(name);
            let unrelated = temp.path().join("unrelated");
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir(&unrelated).unwrap();
            write(&root.join(".git"), marker);
            assert_eq!(git_toplevel(&root), Some(canonical(&root)));
            assert_eq!(
                resolve_main_checkout(&root, std::slice::from_ref(&root)),
                canonical(&root)
            );
            assert_eq!(
                resolve_folder_owner(&root, &[(unrelated, "unrelated")]),
                None
            );
        }

        let temp = tempdir().unwrap();
        let oversized = temp.path().join("oversized");
        let unrelated = temp.path().join("unrelated");
        std::fs::create_dir(&oversized).unwrap();
        std::fs::create_dir(&unrelated).unwrap();
        write(&oversized.join(".git"), vec![b'x'; 64 * 1024 + 1]);
        assert_eq!(
            resolve_main_checkout(&oversized, std::slice::from_ref(&oversized)),
            canonical(&oversized)
        );
        assert_eq!(
            resolve_folder_owner(&oversized, &[(unrelated, "unrelated")]),
            None
        );

        let common_dir_overflow = temp.path().join("common-overflow");
        let git_dir = temp.path().join("git-dir");
        std::fs::create_dir(&common_dir_overflow).unwrap();
        std::fs::create_dir(&git_dir).unwrap();
        write(&common_dir_overflow.join(".git"), "gitdir: ../git-dir\n");
        write(&git_dir.join("commondir"), vec![b'x'; 64 * 1024 + 1]);
        assert_eq!(
            resolve_main_checkout(&common_dir_overflow, &[]),
            canonical(&common_dir_overflow)
        );

        write(&git_dir.join("commondir"), "../missing\n");
        assert_eq!(
            resolve_main_checkout(&common_dir_overflow, &[]),
            canonical(&common_dir_overflow)
        );
    }

    #[test]
    fn temporary_directory_can_be_removed_while_paths_are_unresolvable() {
        let temp = TempDir::new().unwrap();
        let root = temp.path().join("root");
        std::fs::create_dir(&root).unwrap();
        write(&root.join(".git"), "gitdir: ../gone\n");
        let missing = temp.path().join("missing");
        assert_eq!(git_toplevel(&missing), None);
        assert_eq!(resolve_main_checkout(&missing, &[]), missing);
    }

    #[test]
    fn empty_paths_never_claim_current_directory_and_parent_clamps_at_root() {
        assert_eq!(resolved_path(Path::new("")), None);
        assert_eq!(git_toplevel(Path::new("")), None);
        assert_eq!(resolve_main_checkout(Path::new(""), &[]), PathBuf::new());

        let cwd = std::env::current_dir().unwrap();
        let blank_folders = vec![(PathBuf::from(""), "blank")];
        assert_eq!(resolve_folder_owner(&cwd, &blank_folders), None);
        assert_eq!(
            resolve_folder_owner(&cwd.join("nonexistent-child"), &blank_folders),
            None
        );

        let temp = tempdir().unwrap();
        let app = temp.path().join("app");
        let app2 = temp.path().join("app2");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::create_dir_all(&app2).unwrap();

        // Sibling prefix (`/repo/app2` vs `/repo/app`) must never match.
        let folders = vec![(app.clone(), "app")];
        assert_eq!(resolve_folder_owner(&app2, &folders), None);
        assert_eq!(resolve_folder_owner(&app2.join("file.rs"), &folders), None);

        // `..` traversing above filesystem root clamps cleanly at `/`.
        let root_clamped = resolved_path(&app.join("../../../../../../../../../../../../../.."));
        assert!(root_clamped.is_some());
        #[cfg(unix)]
        {
            assert_eq!(root_clamped, Some(PathBuf::from("/")));
            let canonical_app = canonical(&app);
            let stripped = canonical_app.strip_prefix("/").unwrap();
            let over_root = PathBuf::from("/../../../").join(stripped).join("new.rs");
            assert_eq!(
                resolved_path(&over_root),
                Some(canonical_app.join("new.rs"))
            );
            assert_eq!(
                resolve_folder_owner(&over_root, &folders).copied(),
                Some("app")
            );
        }
    }

    #[test]
    #[cfg(unix)]
    fn progressive_resolution_follows_missing_parent_symlinks_dangling_links_and_translated_links()
    {
        let temp = tempdir().unwrap();
        let app = temp.path().join("app");
        let other = temp.path().join("other");
        let outside = temp.path().join("outside");
        std::fs::create_dir_all(&app).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // `missing/../link/new.rs` must re-canonicalize through `link -> other`.
        std::os::unix::fs::symlink(&other, app.join("link")).unwrap();
        let folders = vec![(app.clone(), "app"), (other.clone(), "other")];
        let through_missing = app.join("missing/../link/new.rs");
        assert_eq!(
            resolved_path(&through_missing),
            Some(canonical(&other).join("new.rs"))
        );
        assert_eq!(
            resolve_folder_owner(&through_missing, &folders).copied(),
            Some("other")
        );

        // Dangling absolute and relative symlinks must NOT attribute ownership to `"app"`.
        let abs_missing = outside.join("nonexistent");
        std::os::unix::fs::symlink(&abs_missing, app.join("escape")).unwrap();
        std::os::unix::fs::symlink("../outside/nonexistent", app.join("rel_escape")).unwrap();
        for escaped in [
            app.join("escape"),
            app.join("escape/../x"),
            app.join("rel_escape"),
            app.join("rel_escape/../x"),
        ] {
            let resolved = resolved_path(&escaped).unwrap();
            assert!(
                resolved.starts_with(canonical(&outside)),
                "dangling symlink did not resolve outside app: {resolved:?}"
            );
            assert_eq!(
                resolve_folder_owner(&escaped, &[(app.clone(), "app")]),
                None
            );
        }

        // Symlink loop must fail closed (`None`) instead of looping or claiming `"app"`.
        std::os::unix::fs::symlink("loop_b", app.join("loop_a")).unwrap();
        std::os::unix::fs::symlink("loop_a", app.join("loop_b")).unwrap();
        assert_eq!(resolved_path(&app.join("loop_a")), None);
        assert_eq!(
            resolve_folder_owner(&app.join("loop_a"), &[(app.clone(), "app")]),
            None
        );

        // Translated `main_checkout/<symlink>/new.rs` resolves through the symlink in `main`.
        let repo_temp = tempdir().unwrap();
        let main = repo_temp.path().join("main");
        let feature = repo_temp.path().join("feature");
        let real_pkg = repo_temp.path().join("real_pkg");
        std::fs::create_dir_all(&real_pkg).unwrap();
        init_repo(repo_temp.path(), &main, None);
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                feature.to_str().unwrap(),
            ],
        );
        std::os::unix::fs::symlink(&real_pkg, main.join("linked_pkg")).unwrap();
        let wt_folders = vec![(main.clone(), "main"), (real_pkg.clone(), "real_pkg")];
        assert_eq!(
            resolve_folder_owner(&feature.join("linked_pkg/new.rs"), &wt_folders).copied(),
            Some("real_pkg")
        );
    }

    #[test]
    #[cfg(unix)]
    fn symlink_and_fifo_git_metadata_are_refused_without_blocking() {
        let temp = tempdir().unwrap();

        // Symlink `.git` pointing to a real gitdir file is refused.
        let main = temp.path().join("main");
        let real_git_dir = temp.path().join("real-git");
        let wt_git_dir = real_git_dir.join("worktrees/sym");
        std::fs::create_dir_all(&main).unwrap();
        std::fs::create_dir_all(&wt_git_dir).unwrap();
        write(&main.join(".git"), "gitdir: ../real-git\n");
        write(&wt_git_dir.join("commondir"), "../..\n");

        let real_pointer = temp.path().join("real-pointer");
        write(&real_pointer, "gitdir: ../real-git/worktrees/sym\n");
        let sym_wt = temp.path().join("sym-wt");
        std::fs::create_dir_all(&sym_wt).unwrap();
        std::os::unix::fs::symlink(&real_pointer, sym_wt.join(".git")).unwrap();
        assert_eq!(git_toplevel(&sym_wt), None);
        assert_eq!(
            resolve_main_checkout(&sym_wt, std::slice::from_ref(&main)),
            canonical(&sym_wt)
        );
        assert_eq!(
            resolve_folder_owner(&sym_wt, &[(main.clone(), "main")]),
            None
        );

        // Symlink `commondir` is refused.
        let sym_common_wt = temp.path().join("sym-common-wt");
        let sym_common_git = temp.path().join("sym-common-git");
        std::fs::create_dir_all(&sym_common_wt).unwrap();
        std::fs::create_dir_all(&sym_common_git).unwrap();
        write(&sym_common_wt.join(".git"), "gitdir: ../sym-common-git\n");
        let real_commondir = temp.path().join("real-commondir");
        write(&real_commondir, "../real-git\n");
        std::os::unix::fs::symlink(&real_commondir, sym_common_git.join("commondir")).unwrap();
        assert_eq!(
            resolve_main_checkout(&sym_common_wt, std::slice::from_ref(&main)),
            canonical(&sym_common_wt)
        );

        // FIFO `.git` is refused immediately without blocking.
        let fifo_wt = temp.path().join("fifo-wt");
        std::fs::create_dir_all(&fifo_wt).unwrap();
        let status = Command::new("mkfifo")
            .arg(fifo_wt.join(".git"))
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo .git failed");
        assert_eq!(git_toplevel(&fifo_wt), None);
        assert_eq!(
            resolve_main_checkout(&fifo_wt, std::slice::from_ref(&main)),
            canonical(&fifo_wt)
        );

        // FIFO `commondir` is refused immediately without blocking.
        let fifo_common_wt = temp.path().join("fifo-common-wt");
        let fifo_common_git = temp.path().join("fifo-common-git");
        std::fs::create_dir_all(&fifo_common_wt).unwrap();
        std::fs::create_dir_all(&fifo_common_git).unwrap();
        write(&fifo_common_wt.join(".git"), "gitdir: ../fifo-common-git\n");
        let status = Command::new("mkfifo")
            .arg(fifo_common_git.join("commondir"))
            .status()
            .unwrap();
        assert!(status.success(), "mkfifo commondir failed");
        assert_eq!(
            resolve_main_checkout(&fifo_common_wt, std::slice::from_ref(&main)),
            canonical(&fifo_common_wt)
        );
    }

    #[test]
    fn forged_gitdir_pointer_without_matching_backref_cannot_spoof_owner() {
        let temp = tempdir().unwrap();
        let main = temp.path().join("main");
        let real_wt = temp.path().join("real-wt");
        let forged = temp.path().join("forged");
        init_repo(temp.path(), &main, None);
        git(
            &main,
            &[
                "worktree",
                "add",
                "-q",
                "--detach",
                real_wt.to_str().unwrap(),
            ],
        );
        std::fs::create_dir_all(&forged).unwrap();
        // Copy the real worktree's `.git` pointer verbatim into an unrelated directory.
        let pointer = std::fs::read_to_string(real_wt.join(".git")).unwrap();
        write(&forged.join(".git"), pointer);

        let folders = vec![(main.clone(), "main")];
        assert_eq!(
            resolve_folder_owner(&real_wt, &folders).copied(),
            Some("main")
        );
        assert_eq!(resolve_main_checkout(&forged, &[main]), canonical(&forged));
        assert_eq!(resolve_folder_owner(&forged, &folders), None);
    }

    #[test]
    fn build_git_command_disables_global_config_hooks_fsmonitor_and_ssh() {
        let temp = tempdir().unwrap();
        let cmd = super::build_git_command(temp.path(), &["status"]);
        let env: std::collections::BTreeMap<_, _> = cmd
            .as_std()
            .get_envs()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.map(|val| val.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert_eq!(
            env.get("GIT_CONFIG_GLOBAL").and_then(Option::as_deref),
            Some(super::GIT_CONFIG_GLOBAL_NULL)
        );
        assert_eq!(
            env.get("GIT_CONFIG_NOSYSTEM").and_then(Option::as_deref),
            Some("1")
        );
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|w| w == ["-c", super::GIT_HOOKS_PATH_NULL_ARG])
        );
        assert!(args.windows(2).any(|w| w == ["-c", "core.fsmonitor=false"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["-c", "core.sshCommand=false"])
        );
        assert_eq!(args.last().map(String::as_str), Some("status"));
    }

    #[tokio::test]
    async fn resolve_existing_worktree_rejects_worktrees_base_directory() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        let base = temp.path().join("worktrees");
        init_repo(temp.path(), &repo, None);
        let mgr = super::WorktreeManager::new(&repo, &base).unwrap();
        let mut reg = super::WorktreeRegistry::default();
        reg.entries.insert(
            "poison".to_owned(),
            super::WorktreeInfo {
                name: "poison".to_owned(),
                branch: "poison".to_owned(),
                path: mgr.worktrees_base().to_path_buf(),
                head_commit: None,
                created_at: time::OffsetDateTime::now_utc(),
                is_bare: false,
                is_detached: false,
            },
        );
        reg.save_atomic(&mgr.registry_path()).unwrap();

        assert!(matches!(
            mgr.resolve_existing_worktree("poison").await,
            Err(hermes_core::HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn run_git_with_limits_truncates_large_stderr() {
        let temp = tempdir().unwrap();
        let repo = temp.path().join("repo");
        init_repo(temp.path(), &repo, None);
        let err = super::run_git_with_limits(
            &repo,
            &[
                "-c",
                "alias.loud=!head -c 65536 /dev/zero | tr '\\0' x >&2; exit 2",
                "loud",
            ],
            std::time::Duration::from_secs(10),
            super::MAX_GIT_OUTPUT_BYTES,
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("... (truncated)"), "{err}");
        assert!(err.chars().count() < super::MAX_GIT_STDERR_CHARS + 256);
    }
}
