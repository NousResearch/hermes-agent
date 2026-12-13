//! Isolated Git worktree lifecycle management via strict argv-only `git worktree` commands.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::support::{atomic_write_private, read_to_string_bounded, reject_symlink};

/// Registry filename stored inside the worktrees base directory.
pub const WORKTREE_REGISTRY_FILENAME: &str = ".hermes-worktrees.json";

/// Maximum accepted length for Git worktree names, branch names, and base refs.
pub const MAX_GIT_IDENTIFIER_LEN: usize = 128;

/// Default execution timeout for `git` worktree subprocesses in seconds.
pub const DEFAULT_GIT_TIMEOUT_SECS: u64 = 30;

/// Maximum bytes read from each `git` subprocess pipe (`stdout` and `stderr`, 2 MiB).
pub const MAX_GIT_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum allowed size of `.hermes-worktrees.json` on disk (2 MiB).
const MAX_WORKTREE_REGISTRY_BYTES: usize = 2 * 1024 * 1024;

/// Grace period for draining child stdout/stderr reader tasks once `git` exits.
const GIT_PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Minimal safe environment variable allowlist forwarded into `git` subprocesses.
const SAFE_GIT_ENV_KEYS: &[&str] = &["PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM"];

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
    pub created_at: DateTime<Utc>,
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

    /// Return all worktrees currently recorded in the Hermes registry.
    pub fn registered_worktrees(&self) -> HermesResult<Vec<WorktreeInfo>> {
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
            created_at: Utc::now(),
            is_bare: false,
            is_detached: false,
        };

        let mut registry = WorktreeRegistry::load(&self.registry_path())?;
        registry.entries.insert(name.to_owned(), info.clone());
        registry.save_atomic(&self.registry_path())?;
        Ok(info)
    }

    /// List all Git worktrees reported by `git worktree list --porcelain`, enriched with
    /// tracked Hermes registry metadata where available.
    pub async fn list(&self) -> HermesResult<Vec<WorktreeInfo>> {
        let stdout = run_git(&self.repo_root, &["worktree", "list", "--porcelain"]).await?;
        let registry = WorktreeRegistry::load(&self.registry_path())?;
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
        let wt_path = self.resolve_existing_worktree(name)?;
        let diff = run_git(&wt_path, &["diff", "HEAD"]).await?;
        if let Some(dest) = output_path {
            atomic_write_private(dest, diff.as_bytes())?;
        }
        Ok(diff)
    }

    /// Remove worktree `name` via `git worktree remove` and drop it from the active registry.
    pub async fn remove(&self, name: &str, force: bool) -> HermesResult<()> {
        validate_git_identifier(name)?;
        let wt_path = self.resolve_existing_worktree(name)?;
        let wt_str = wt_path.to_str().ok_or_else(|| {
            HermesError::Validation("worktree path must be valid UTF-8".to_owned())
        })?;

        let args: Vec<&str> = if force {
            vec!["worktree", "remove", "--force", wt_str]
        } else {
            vec!["worktree", "remove", wt_str]
        };
        let _ = run_git(&self.repo_root, &args).await?;

        let mut registry = WorktreeRegistry::load(&self.registry_path())?;
        registry.entries.remove(name);
        registry.save_atomic(&self.registry_path())?;
        Ok(())
    }

    /// Prune stale worktree administrative files via `git worktree prune --verbose` and
    /// reconcile the Hermes registry by dropping vanished worktree paths.
    pub async fn prune(&self) -> HermesResult<String> {
        let output = run_git(&self.repo_root, &["worktree", "prune", "--verbose"]).await?;
        let mut registry = WorktreeRegistry::load(&self.registry_path())?;
        let before = registry.entries.len();
        registry.entries.retain(|_, info| info.path.exists());
        if registry.entries.len() != before {
            registry.save_atomic(&self.registry_path())?;
        }
        Ok(output)
    }

    /// Alias for [`WorktreeManager::prune`] that cleans up stale Git worktrees and registry entries.
    pub async fn gc(&self) -> HermesResult<String> {
        self.prune().await
    }

    fn resolve_existing_worktree(&self, name: &str) -> HermesResult<PathBuf> {
        let registry = WorktreeRegistry::load(&self.registry_path())?;
        let policy = PathPolicy::new(&self.worktrees_base)?;
        if let Some(entry) = registry.entries.get(name) {
            return policy.check_read(&entry.path);
        }
        policy.check_read(Path::new(name))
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
    env
}

/// Build an argv-only `git` [`Command`] with a cleared, allowlisted environment,
/// null stdin, piped stdout/stderr, and `kill_on_drop(true)`.
pub(crate) fn build_git_command(cwd: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new("git");
    cmd.args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(build_safe_git_env(std::env::vars()))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    cmd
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

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stdout pipe".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stderr pipe".to_owned()))?;

    let stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, max_output_bytes));
    let stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, max_output_bytes));

    let status = match tokio::time::timeout(timeout, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(err)) => {
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Tool(format!(
                "failed waiting for git command: {err}"
            )));
        }
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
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
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, stdout_task).await {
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
                stderr_task.abort();
                return Err(HermesError::Timeout(
                    "timed out draining git stdout pipe".to_owned(),
                ));
            }
        };

    let (stderr_bytes, _stderr_exceeded) =
        match tokio::time::timeout(GIT_PIPE_DRAIN_TIMEOUT, stderr_task).await {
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
        let stderr_clean = Redactor::redact_text(stderr_raw.trim(), None);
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
            let created_at = tracked.map_or_else(Utc::now, |info| info.created_at);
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
