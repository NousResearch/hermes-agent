//! Shadow-git workspace checkpoints with isolated bare storage and bounded rollback.
//!
//! Each canonicalized workspace root receives an isolated bare shadow repository under
//! `<hermes_home>/checkpoints/store/<repo_hash>`. The workspace's own `.git` directory
//! and index are never modified or created, and credential material (dotenv files,
//! shell envrc files, SSH/AWS/Kube config, secret stores, and key material) as well as
//! `.gitignore`-d user artifacts are excluded from snapshots and left untouched by rollback.

#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::Redactor;
use hermes_terminal::kill_optional_process_group;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::Mutex;
use uuid::Uuid;

/// Default maximum number of checkpoints retained per `(workspace, session)`.
pub const DEFAULT_MAX_CHECKPOINTS: usize = 50;
/// Hard upper bound for `max_checkpoints` accepted by [`CheckpointManager::new`].
const MAX_CHECKPOINTS_LIMIT: usize = 500;
/// Maximum number of staged workspace files accepted in a single tree capture.
const MAX_WORKSPACE_FILES: usize = 10_000;
/// Default wall-clock timeout applied to every shadow-git subprocess.
const GIT_TIMEOUT: Duration = Duration::from_secs(15);
/// Grace period spent draining subprocess pipes or reaping a terminated child.
const PIPE_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);
/// Default maximum stdout or stderr bytes buffered per shadow-git subprocess (256 KiB).
const MAX_GIT_OUTPUT_BYTES: usize = 256 * 1024;
/// Maximum `git ls-files -z` output bytes for a full workspace listing (4 MiB).
const MAX_LS_FILES_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum characters retained in a redacted git stderr excerpt.
const MAX_STDERR_CHARS: usize = 512;
/// Maximum byte length allowed for a checkpoint identifier.
const MAX_CHECKPOINT_ID_LEN: usize = 64;
/// Maximum prefix bytes kept from a sanitized session identifier before the hash suffix.
const MAX_SESSION_PREFIX_LEN: usize = 48;
/// Length of the SHA-256 hex suffix appended to sanitized session identifiers.
const SESSION_HASH_LEN: usize = 16;
/// Length of the SHA-256 hex prefix identifying a workspace shadow repository.
const REPO_HASH_LEN: usize = 32;
/// Maximum characters retained in a stored checkpoint summary.
const MAX_SUMMARY_CHARS: usize = 256;
/// Reference namespace prefix storing session checkpoints inside a bare shadow repo.
const REF_PREFIX: &str = "refs/hermes/checkpoints";
/// Maximum serialized byte budget shared by checkpoint diff statistics and patch text.
const MAX_DIFF_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum byte budget for the checkpoint diff stat section.
const MAX_DIFF_STAT_BYTES: usize = 16 * 1024;
/// Maximum byte budget for the checkpoint patch section.
const MAX_DIFF_PATCH_BYTES: usize = MAX_DIFF_OUTPUT_BYTES - MAX_DIFF_STAT_BYTES;

/// Read-only patch output for one checkpoint and the current working tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointDiff {
    /// Concise per-file change statistics.
    pub stat: String,
    /// Unified diff patch text.
    pub diff: String,
    /// Whether either output section was truncated to its byte budget.
    pub truncated: bool,
}

/// Pathspecs excluding Git metadata and credential material at every workspace depth.
const STAGE_PATHSPECS: &[&str] = &[
    ".",
    ":(icase,exclude).env",
    ":(icase,glob,exclude).env.*",
    ":(icase,exclude).envrc",
    ":(icase,glob,exclude).env-*",
    ":(icase,glob,exclude)**/.env",
    ":(icase,glob,exclude)**/.env.*",
    ":(icase,glob,exclude)**/.envrc",
    ":(icase,glob,exclude)**/.env-*",
    ":(icase,exclude).git",
    ":(icase,glob,exclude).git/**",
    ":(icase,glob,exclude)**/.git",
    ":(icase,glob,exclude)**/.git/**",
    ":(icase,exclude).ssh",
    ":(icase,glob,exclude).ssh/**",
    ":(icase,glob,exclude)**/.ssh",
    ":(icase,glob,exclude)**/.ssh/**",
    ":(icase,exclude).aws",
    ":(icase,glob,exclude).aws/**",
    ":(icase,glob,exclude)**/.aws",
    ":(icase,glob,exclude)**/.aws/**",
    ":(icase,exclude).kube",
    ":(icase,glob,exclude).kube/**",
    ":(icase,glob,exclude)**/.kube",
    ":(icase,glob,exclude)**/.kube/**",
    ":(icase,exclude)secrets",
    ":(icase,glob,exclude)secrets/**",
    ":(icase,glob,exclude)**/secrets",
    ":(icase,glob,exclude)**/secrets/**",
    ":(icase,exclude).npmrc",
    ":(icase,glob,exclude)**/.npmrc",
    ":(icase,exclude).netrc",
    ":(icase,glob,exclude)**/.netrc",
    ":(icase,exclude)_netrc",
    ":(icase,glob,exclude)**/_netrc",
    ":(icase,exclude).pgpass",
    ":(icase,glob,exclude)**/.pgpass",
    ":(icase,exclude).pypirc",
    ":(icase,glob,exclude)**/.pypirc",
    ":(icase,exclude).git-credentials",
    ":(icase,glob,exclude)**/.git-credentials",
    ":(icase,exclude)auth.json",
    ":(icase,glob,exclude)**/auth.json",
    ":(icase,exclude)kubeconfig",
    ":(icase,glob,exclude)**/kubeconfig",
    ":(icase,glob,exclude)*.kubeconfig",
    ":(icase,glob,exclude)**/*.kubeconfig",
    ":(icase,glob,exclude)id_rsa*",
    ":(icase,glob,exclude)**/id_rsa*",
    ":(icase,glob,exclude)id_ed25519*",
    ":(icase,glob,exclude)**/id_ed25519*",
    ":(icase,glob,exclude)id_ecdsa*",
    ":(icase,glob,exclude)**/id_ecdsa*",
    ":(icase,glob,exclude)id_dsa*",
    ":(icase,glob,exclude)**/id_dsa*",
    ":(icase,glob,exclude)*.pem",
    ":(icase,glob,exclude)**/*.pem",
    ":(icase,glob,exclude)*.key",
    ":(icase,glob,exclude)**/*.key",
    ":(icase,glob,exclude)*.p12",
    ":(icase,glob,exclude)**/*.p12",
    ":(icase,glob,exclude)*.pfx",
    ":(icase,glob,exclude)**/*.pfx",
    ":(icase,glob,exclude)*.tfstate",
    ":(icase,glob,exclude)**/*.tfstate",
    ":(icase,glob,exclude)*.tfvars",
    ":(icase,glob,exclude)**/*.tfvars",
];

#[cfg(windows)]
const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=NUL";
#[cfg(not(windows))]
const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=/dev/null";

#[cfg(windows)]
const GIT_CONFIG_GLOBAL_NULL: &str = "NUL";
#[cfg(not(windows))]
const GIT_CONFIG_GLOBAL_NULL: &str = "/dev/null";

#[cfg(windows)]
const SAFE_GIT_PATH: &str = "";
#[cfg(not(windows))]
const SAFE_GIT_PATH: &str = "/usr/bin:/bin";

/// Metadata describing a single persisted workspace checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointInfo {
    /// Session-scoped checkpoint identifier (`<turn>-<seq>`).
    pub id: String,
    /// Owning session identifier.
    pub session_id: String,
    /// Turn number for which this checkpoint was captured.
    pub turn: u64,
    /// Full shadow-git commit object identifier.
    pub commit: String,
    /// Unix timestamp in seconds when the checkpoint was created.
    pub created_at_epoch_secs: i64,
    /// Canonicalized workspace root directory associated with this checkpoint.
    pub workspace: PathBuf,
    /// Sanitized single-line human-readable summary recorded with the checkpoint.
    pub summary: String,
}

/// Compact single-line payload stored in the shadow commit subject.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    id: String,
    session_id: String,
    turn: u64,
    created_at_epoch_secs: i64,
    summary: String,
}

/// Internal checkpoint record paired with its full shadow-git ref name.
#[derive(Debug, Clone)]
struct CheckpointEntry {
    refname: String,
    info: CheckpointInfo,
}

/// Parameters describing one isolated `git` subprocess invocation.
struct GitInvocation<'a> {
    binary: &'a Path,
    shadow_dir: &'a Path,
    workspace: Option<&'a Path>,
    cwd: &'a Path,
    index_file: Option<&'a Path>,
    args: Vec<OsString>,
}

/// Signals a spawned child's process group if the subprocess is cancelled or times out.
struct ProcessGroupGuard {
    pgid: Option<u32>,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    fn kill_now(&mut self) {
        kill_optional_process_group(self.pgid.take());
    }

    const fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

/// Removes a temporary `GIT_INDEX_FILE` and any stale `.lock` sibling on drop.
struct IndexFileGuard {
    path: PathBuf,
}

impl IndexFileGuard {
    fn new(shadow_dir: &Path) -> Self {
        Self {
            path: shadow_dir.join(format!("index-{}.tmp", Uuid::new_v4())),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for IndexFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
        let mut lock_path = self.path.as_os_str().to_os_string();
        lock_path.push(".lock");
        let _ = fs::remove_file(Path::new(&lock_path));
    }
}

/// Manages per-workspace bare shadow-git checkpoints scoped by session.
#[derive(Debug, Clone)]
pub struct CheckpointManager {
    hermes_home: PathBuf,
    max_checkpoints: usize,
    max_workspace_files: usize,
    lock: Arc<Mutex<()>>,
}

impl CheckpointManager {
    /// Construct a checkpoint manager rooted at `hermes_home`.
    ///
    /// `max_checkpoints` is clamped to `1..=500` (use [`DEFAULT_MAX_CHECKPOINTS`] for the
    /// default cap of `50`). Missing store directories are created lazily with `0700`
    /// permissions on the first [`Self::snapshot`].
    pub fn new(hermes_home: PathBuf, max_checkpoints: usize) -> HermesResult<Self> {
        reject_parent_dir(&hermes_home, "hermes home")?;
        let _ = reject_symlink_dir_if_exists(&hermes_home, "hermes home")?;
        let hermes_home = if hermes_home.is_absolute() {
            hermes_home
        } else {
            std::env::current_dir()
                .map_err(|error| sanitize_io_error("resolve current directory", error.kind()))?
                .join(hermes_home)
        };
        Ok(Self {
            hermes_home,
            max_checkpoints: max_checkpoints.clamp(1, MAX_CHECKPOINTS_LIMIT),
            max_workspace_files: MAX_WORKSPACE_FILES,
            lock: Arc::new(Mutex::new(())),
        })
    }

    /// Return the clamped per-session checkpoint retention limit.
    pub const fn max_checkpoints(&self) -> usize {
        self.max_checkpoints
    }

    /// Capture a shadow-git snapshot of `workspace` for `(session_id, turn)`.
    ///
    /// Returns `Ok(None)` when a checkpoint already exists for `(session_id, turn)`
    /// (at most one snapshot per turn) or when the staged workspace tree matches the
    /// session's most recent checkpoint. Enforces the workspace file count ceiling and
    /// prunes oldest checkpoints beyond `max_checkpoints`.
    pub async fn snapshot(
        &self,
        workspace: &Path,
        session_id: &str,
        turn: u64,
        summary: &str,
    ) -> HermesResult<Option<CheckpointInfo>> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let git = resolve_git_binary()?;
        let shadow_dir = self.ensure_shadow_repo(&git, &workspace_canon).await?;

        let existing = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        if existing.iter().any(|entry| entry.info.turn == turn) {
            return Ok(None);
        }

        let tree_oid = stage_workspace_tree(
            &git,
            &shadow_dir,
            &workspace_canon,
            self.max_workspace_files,
        )
        .await?;
        if let Some(latest) = existing.first() {
            let tree_spec = format!("{}^{{tree}}", latest.info.commit);
            let prev_tree = run_git(
                &GitInvocation {
                    binary: &git,
                    shadow_dir: &shadow_dir,
                    workspace: Some(&workspace_canon),
                    cwd: &workspace_canon,
                    index_file: None,
                    args: os_args(&["rev-parse", "--verify", &tree_spec]),
                },
                "rev-parse",
            )
            .await?;
            if String::from_utf8_lossy(&prev_tree).trim() == tree_oid {
                return Ok(None);
            }
        }

        let id = format!("{turn}-1");
        let created_at_epoch_secs = OffsetDateTime::now_utc().unix_timestamp();
        let clean_summary = sanitize_inline(summary, MAX_SUMMARY_CHARS);
        let meta = CheckpointMeta {
            id: id.clone(),
            session_id: session_id.to_owned(),
            turn,
            created_at_epoch_secs,
            summary: clean_summary.clone(),
        };
        let meta_json = serde_json::to_string(&meta)?;

        let mut commit_args = os_args(&["commit-tree", &tree_oid]);
        if let Some(latest) = existing.first() {
            commit_args.push(OsString::from("-p"));
            commit_args.push(OsString::from(latest.info.commit.as_str()));
        }
        commit_args.push(OsString::from("-m"));
        commit_args.push(OsString::from(meta_json.as_str()));

        let commit_out = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: commit_args,
            },
            "commit-tree",
        )
        .await?;
        let commit = String::from_utf8_lossy(&commit_out).trim().to_owned();
        if !is_valid_oid(&commit) {
            return Err(HermesError::Tool(
                "git commit-tree returned an invalid object identifier".to_owned(),
            ));
        }

        let full_ref = format!("{REF_PREFIX}/{sanitized_session}/{id}");
        let _ = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["update-ref", "--", &full_ref, &commit]),
            },
            "update-ref",
        )
        .await?;

        let _ = prune_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
            self.max_checkpoints,
        )
        .await?;

        Ok(Some(CheckpointInfo {
            id,
            session_id: session_id.to_owned(),
            turn,
            commit,
            created_at_epoch_secs,
            workspace: workspace_canon,
            summary: clean_summary,
        }))
    }

    /// List checkpoints for `(workspace, session_id)` ordered newest first.
    ///
    /// This method is strictly read-only and returns an empty vector when no shadow
    /// repository has been created for `workspace` yet.
    pub async fn list(
        &self,
        workspace: &Path,
        session_id: &str,
    ) -> HermesResult<Vec<CheckpointInfo>> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(Vec::new());
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        Ok(entries.into_iter().map(|entry| entry.info).collect())
    }

    /// Render the diff from one session-owned checkpoint to the working tree.
    ///
    /// The method never changes workspace files, refs, the workspace's own Git state, or
    /// checkpoint metadata. Current contents are captured through a self-cleaning temporary
    /// index, and Git compares tree objects without a shell using the snapshot path exclusions.
    pub async fn diff(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointDiff> {
        validate_diff_session_id(session_id)?;
        validate_checkpoint_id(checkpoint_id)?;
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Err(HermesError::NotFound(
                "checkpoint not found for session".to_owned(),
            ));
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        let commit = entries
            .iter()
            .find(|entry| entry.info.id == checkpoint_id)
            .map(|entry| entry.info.commit.clone())
            .ok_or_else(|| HermesError::NotFound("checkpoint not found for session".to_owned()))?;
        render_checkpoint_diff(
            &git,
            &shadow_dir,
            &workspace_canon,
            &commit,
            self.max_workspace_files,
        )
        .await
    }

    /// Render cumulative changes since the session's earliest retained checkpoint.
    ///
    /// Returns `Ok(None)` when no checkpoint exists. The output is bounded and
    /// excludes dotenv files exactly like [`Self::diff`].
    pub async fn session_diff(
        &self,
        workspace: &Path,
        session_id: &str,
    ) -> HermesResult<Option<CheckpointDiff>> {
        validate_diff_session_id(session_id)?;
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(None);
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        let Some(earliest) = entries.last() else {
            return Ok(None);
        };
        render_checkpoint_diff(
            &git,
            &shadow_dir,
            &workspace_canon,
            &earliest.info.commit,
            self.max_workspace_files,
        )
        .await
        .map(Some)
    }

    /// Restore `workspace` to a prior checkpoint belonging to `session_id`.
    ///
    /// `checkpoint_id` is strictly validated (1..=64 ASCII alphanumeric, `-`, or `_`
    /// characters, not starting with `-`) and must exist inside `session_id`'s ref
    /// namespace; cross-session identifiers and arbitrary git refspecs are rejected.
    ///
    /// Tracked files are restored via `git checkout --force <commit> --` with the
    /// same credential-excluding pathspecs used for capture (skipped when the target
    /// checkpoint tree is empty). Files added after the checkpoint are removed only
    /// when reported by `git diff --no-renames --name-only --diff-filter=A -z` against
    /// the current non-ignored working tree, and protected credential paths are never
    /// removed. Destructive `git clean -fdx` is never invoked, leaving `.git`, credential
    /// files, and ignored artifacts untouched.
    ///
    /// # Caller Invariant (`0b3996702cf`)
    ///
    /// Callers must **never** invoke `rollback` on a read-only RPC reader path, and
    /// must preserve kept turns prior to the rolled-back turn in session storage.
    pub async fn rollback(
        &self,
        workspace: &Path,
        session_id: &str,
        checkpoint_id: &str,
    ) -> HermesResult<CheckpointInfo> {
        validate_checkpoint_id(checkpoint_id)?;
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Err(HermesError::NotFound(format!(
                "checkpoint '{checkpoint_id}' not found for session"
            )));
        };
        let git = resolve_git_binary()?;
        let entries = list_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
        )
        .await?;
        let target = entries
            .into_iter()
            .find(|entry| entry.info.id == checkpoint_id)
            .ok_or_else(|| {
                HermesError::NotFound(format!(
                    "checkpoint '{checkpoint_id}' not found for session"
                ))
            })?;
        if !is_valid_oid(&target.info.commit) {
            return Err(HermesError::Tool(
                "stored checkpoint references an invalid object identifier".to_owned(),
            ));
        }

        let current_tree = stage_workspace_tree(
            &git,
            &shadow_dir,
            &workspace_canon,
            self.max_workspace_files,
        )
        .await?;
        let added_out = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&[
                    "diff",
                    "--no-renames",
                    "--name-only",
                    "--diff-filter=A",
                    "-z",
                    &target.info.commit,
                    &current_tree,
                ]),
            },
            "diff",
        )
        .await?;
        let added_paths = parse_nul_paths(&added_out)?;

        let tree_entries = run_git(
            &GitInvocation {
                binary: &git,
                shadow_dir: &shadow_dir,
                workspace: Some(&workspace_canon),
                cwd: &workspace_canon,
                index_file: None,
                args: os_args(&["ls-tree", "--name-only", "-z", &target.info.commit]),
            },
            "ls-tree",
        )
        .await?;
        if !tree_entries.is_empty() {
            let index_guard = IndexFileGuard::new(&shadow_dir);
            let mut checkout_args = os_args(&["checkout", "--force", &target.info.commit, "--"]);
            checkout_args.extend(STAGE_PATHSPECS.iter().copied().map(OsString::from));
            let _ = run_git(
                &GitInvocation {
                    binary: &git,
                    shadow_dir: &shadow_dir,
                    workspace: Some(&workspace_canon),
                    cwd: &workspace_canon,
                    index_file: Some(index_guard.path()),
                    args: checkout_args,
                },
                "checkout",
            )
            .await?;
        }

        for rel_path in &added_paths {
            remove_workspace_file_safely(&workspace_canon, rel_path)?;
        }

        Ok(target.info)
    }

    /// Delete the oldest checkpoints for `(workspace, session_id)` exceeding
    /// `max_checkpoints`, returning the number of removed references.
    pub async fn prune(&self, workspace: &Path, session_id: &str) -> HermesResult<usize> {
        let sanitized_session = sanitize_session_id(session_id)?;
        let _guard = self.lock.lock().await;
        let workspace_canon = validate_workspace(workspace)?;
        let Some(shadow_dir) = self.existing_shadow_dir(&workspace_canon)? else {
            return Ok(0);
        };
        let git = resolve_git_binary()?;
        prune_locked(
            &git,
            &shadow_dir,
            &workspace_canon,
            session_id,
            &sanitized_session,
            self.max_checkpoints,
        )
        .await
    }

    fn checkpoints_root(&self) -> PathBuf {
        self.hermes_home.join("checkpoints")
    }

    fn store_root(&self) -> PathBuf {
        self.checkpoints_root().join("store")
    }

    fn shadow_dir_path(&self, workspace_canon: &Path) -> PathBuf {
        self.store_root().join(workspace_repo_hash(workspace_canon))
    }

    fn existing_shadow_dir(&self, workspace_canon: &Path) -> HermesResult<Option<PathBuf>> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        let shadow_dir = self.shadow_dir_path(workspace_canon);

        if !reject_symlink_dir_if_exists(&self.hermes_home, "hermes home")?
            || !reject_symlink_dir_if_exists(&checkpoints_root, "checkpoints")?
            || !reject_symlink_dir_if_exists(&store_root, "checkpoint store")?
            || !reject_symlink_dir_if_exists(&shadow_dir, "shadow repository")?
        {
            return Ok(None);
        }
        let head = shadow_dir.join("HEAD");
        match fs::symlink_metadata(&head) {
            Ok(meta) if meta.file_type().is_symlink() => Err(HermesError::Security(
                "refusing symlink shadow repository HEAD".to_owned(),
            )),
            Ok(meta) if meta.is_file() => Ok(Some(shadow_dir)),
            Ok(_) => Err(HermesError::Validation(
                "shadow repository HEAD is not a regular file".to_owned(),
            )),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
            Err(error) => Err(sanitize_io_error(
                "inspect shadow repository HEAD",
                error.kind(),
            )),
        }
    }

    async fn ensure_shadow_repo(
        &self,
        git: &Path,
        workspace_canon: &Path,
    ) -> HermesResult<PathBuf> {
        let checkpoints_root = self.checkpoints_root();
        let store_root = self.store_root();
        let shadow_dir = self.shadow_dir_path(workspace_canon);

        ensure_private_dir(&checkpoints_root)?;
        ensure_private_dir(&store_root)?;
        ensure_private_dir(&shadow_dir)?;

        let head = shadow_dir.join("HEAD");
        match fs::symlink_metadata(&head) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(
                    "refusing symlink shadow repository HEAD".to_owned(),
                ));
            }
            Ok(meta) if meta.is_file() => return Ok(shadow_dir),
            Ok(_) => {
                return Err(HermesError::Validation(
                    "shadow repository HEAD is not a regular file".to_owned(),
                ));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                return Err(sanitize_io_error(
                    "inspect shadow repository HEAD",
                    error.kind(),
                ));
            }
        }

        // `git init --bare` rejects `--work-tree` when paired with bare initialization,
        // so pass only `--git-dir` here and supply `--work-tree` on every subsequent call.
        let _ = run_git(
            &GitInvocation {
                binary: git,
                shadow_dir: &shadow_dir,
                workspace: None,
                cwd: &shadow_dir,
                index_file: None,
                args: os_args(&["init", "--bare", "--quiet", "--template="]),
            },
            "init",
        )
        .await?;

        Ok(shadow_dir)
    }
}

async fn render_checkpoint_diff(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    commit: &str,
    max_workspace_files: usize,
) -> HermesResult<CheckpointDiff> {
    if !is_valid_oid(commit) {
        return Err(HermesError::Tool(
            "stored checkpoint references an invalid object identifier".to_owned(),
        ));
    }
    let current_tree =
        stage_workspace_tree(git, shadow_dir, workspace_canon, max_workspace_files).await?;
    let invocation = |stat: bool| {
        let mut args = os_args(&["diff", "--no-ext-diff", "--no-textconv"]);
        if stat {
            args.push(OsString::from("--stat"));
        }
        args.push(OsString::from(commit));
        args.push(OsString::from(current_tree.as_str()));
        args.push(OsString::from("--"));
        args.extend(STAGE_PATHSPECS.iter().copied().map(OsString::from));
        GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args,
        }
    };
    let (stat_bytes, stat_capped) =
        run_git_capped(&invocation(true), "diff --stat", MAX_GIT_OUTPUT_BYTES).await?;
    let (diff_bytes, diff_capped) =
        run_git_capped(&invocation(false), "diff", MAX_GIT_OUTPUT_BYTES).await?;
    let (stat, stat_text_capped) = redacted_bounded_utf8(&stat_bytes, MAX_DIFF_STAT_BYTES);
    let (diff, diff_text_capped) = redacted_bounded_utf8(&diff_bytes, MAX_DIFF_PATCH_BYTES);
    Ok(CheckpointDiff {
        stat,
        diff,
        truncated: stat_capped || diff_capped || stat_text_capped || diff_text_capped,
    })
}

/// Redact credential shapes before truncating so a boundary-straddling secret
/// can never survive as a partial value in the rendered diff.
fn redacted_bounded_utf8(bytes: &[u8], maximum: usize) -> (String, bool) {
    let raw = String::from_utf8_lossy(bytes);
    let redacted = Redactor::redact_text(&raw, None);
    let boundary = redacted.floor_char_boundary(redacted.len().min(maximum));
    (redacted[..boundary].to_owned(), boundary < redacted.len())
}

/// Format a concise user-facing command hint for restoring `info`.
pub fn undo_hint(info: &CheckpointInfo) -> String {
    format!(
        "/undo to restore checkpoint {} (turn {})",
        info.id, info.turn
    )
}

async fn stage_workspace_tree(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    max_workspace_files: usize,
) -> HermesResult<String> {
    let index_guard = IndexFileGuard::new(shadow_dir);
    let mut add_args = os_args(&["add", "-A", "--"]);
    add_args.extend(STAGE_PATHSPECS.iter().copied().map(OsString::from));

    let _ = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_guard.path()),
            args: add_args,
        },
        "add",
    )
    .await?;

    let (listed, ls_files_exceeded) = run_git_capped(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_guard.path()),
            args: os_args(&["ls-files", "-z"]),
        },
        "ls-files",
        MAX_LS_FILES_OUTPUT_BYTES,
    )
    .await?;
    if ls_files_exceeded {
        return Err(HermesError::Tool(format!(
            "git ls-files stdout exceeded limit ({MAX_LS_FILES_OUTPUT_BYTES} bytes)"
        )));
    }
    let file_count = listed
        .split(|&byte| byte == 0)
        .filter(|entry| !entry.is_empty())
        .count();
    if file_count > max_workspace_files {
        return Err(HermesError::Validation(format!(
            "workspace contains {file_count} staged files, exceeding checkpoint limit ({max_workspace_files})"
        )));
    }

    let tree_out = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: Some(index_guard.path()),
            args: os_args(&["write-tree"]),
        },
        "write-tree",
    )
    .await?;
    let tree_oid = String::from_utf8_lossy(&tree_out).trim().to_owned();
    if !is_valid_oid(&tree_oid) {
        return Err(HermesError::Tool(
            "git write-tree returned an invalid object identifier".to_owned(),
        ));
    }
    Ok(tree_oid)
}

async fn list_locked(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    session_id: &str,
    sanitized_session: &str,
) -> HermesResult<Vec<CheckpointEntry>> {
    let prefix = format!("{REF_PREFIX}/{sanitized_session}");
    let out = run_git(
        &GitInvocation {
            binary: git,
            shadow_dir,
            workspace: Some(workspace_canon),
            cwd: workspace_canon,
            index_file: None,
            args: os_args(&[
                "for-each-ref",
                "--format=%(refname)%00%(objectname)%00%(contents:subject)",
                &prefix,
            ]),
        },
        "for-each-ref",
    )
    .await?;
    Ok(parse_ref_listing(
        &out,
        &prefix,
        session_id,
        workspace_canon,
    ))
}

async fn prune_locked(
    git: &Path,
    shadow_dir: &Path,
    workspace_canon: &Path,
    session_id: &str,
    sanitized_session: &str,
    max_checkpoints: usize,
) -> HermesResult<usize> {
    let entries = list_locked(
        git,
        shadow_dir,
        workspace_canon,
        session_id,
        sanitized_session,
    )
    .await?;
    if entries.len() <= max_checkpoints {
        return Ok(0);
    }
    let mut removed = 0usize;
    for entry in &entries[max_checkpoints..] {
        let _ = run_git(
            &GitInvocation {
                binary: git,
                shadow_dir,
                workspace: Some(workspace_canon),
                cwd: workspace_canon,
                index_file: None,
                args: os_args(&["update-ref", "-d", &entry.refname]),
            },
            "update-ref",
        )
        .await?;
        removed += 1;
    }
    Ok(removed)
}

fn parse_ref_listing(
    stdout: &[u8],
    expected_prefix: &str,
    session_id: &str,
    workspace: &Path,
) -> Vec<CheckpointEntry> {
    let text = String::from_utf8_lossy(stdout);
    let prefix_slash = format!("{expected_prefix}/");
    let mut entries = Vec::new();

    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.splitn(3, '\0');
        let (Some(refname), Some(commit), Some(subject)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Some(ref_id) = refname.strip_prefix(&prefix_slash) else {
            continue;
        };
        if ref_id.contains('/') || validate_checkpoint_id(ref_id).is_err() || !is_valid_oid(commit)
        {
            continue;
        }
        let Ok(meta) = serde_json::from_str::<CheckpointMeta>(subject) else {
            continue;
        };
        if meta.session_id != session_id || meta.id != ref_id {
            continue;
        }
        entries.push(CheckpointEntry {
            refname: refname.to_owned(),
            info: CheckpointInfo {
                id: meta.id,
                session_id: meta.session_id,
                turn: meta.turn,
                commit: commit.to_owned(),
                created_at_epoch_secs: meta.created_at_epoch_secs,
                workspace: workspace.to_path_buf(),
                summary: meta.summary,
            },
        });
    }

    entries.sort_by(|left, right| {
        right
            .info
            .turn
            .cmp(&left.info.turn)
            .then_with(|| {
                right
                    .info
                    .created_at_epoch_secs
                    .cmp(&left.info.created_at_epoch_secs)
            })
            .then_with(|| right.info.id.cmp(&left.info.id))
    });
    entries
}

fn build_git_command(inv: &GitInvocation<'_>) -> Command {
    let mut git_dir_arg = OsString::from("--git-dir=");
    git_dir_arg.push(inv.shadow_dir.as_os_str());

    let mut cmd = Command::new(inv.binary);
    cmd.args([
        "-c",
        GIT_HOOKS_PATH_NULL,
        "-c",
        "protocol.file.allow=never",
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.sshCommand=false",
    ])
    .arg(git_dir_arg);

    if let Some(workspace) = inv.workspace {
        let mut work_tree_arg = OsString::from("--work-tree=");
        work_tree_arg.push(workspace.as_os_str());
        cmd.arg(work_tree_arg);
    }

    cmd.args(&inv.args)
        .current_dir(inv.cwd)
        .env_clear()
        .env("PATH", SAFE_GIT_PATH)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", GIT_CONFIG_GLOBAL_NULL)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "hermes")
        .env("GIT_AUTHOR_EMAIL", "hermes@local")
        .env("GIT_COMMITTER_NAME", "hermes")
        .env("GIT_COMMITTER_EMAIL", "hermes@local")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    if let Some(index_file) = inv.index_file {
        cmd.env("GIT_INDEX_FILE", index_file);
    }
    #[cfg(unix)]
    cmd.process_group(0);

    cmd
}

async fn read_pipe_bounded<R>(mut pipe: R, max_bytes: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut buf = Vec::with_capacity(max_bytes.min(8192));
    let mut chunk = [0_u8; 8192];
    let mut exceeded = false;
    loop {
        let read = pipe.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        let retained = max_bytes.saturating_sub(buf.len()).min(read);
        buf.extend_from_slice(&chunk[..retained]);
        exceeded |= read > retained;
    }
    Ok((buf, exceeded))
}

async fn drain_pipe_task(
    mut task: tokio::task::JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
    stream_name: &str,
) -> HermesResult<(Vec<u8>, bool)> {
    match tokio::time::timeout(PIPE_DRAIN_TIMEOUT, &mut task).await {
        Ok(Ok(Ok(result))) => Ok(result),
        Ok(Ok(Err(error))) => Err(HermesError::Tool(format!(
            "failed reading git {stream_name}: {}",
            error.kind()
        ))),
        Ok(Err(error)) => Err(HermesError::Tool(format!(
            "git {stream_name} reader task failed: {error}"
        ))),
        Err(_) => {
            task.abort();
            Err(HermesError::Timeout(format!(
                "timed out draining git {stream_name} pipe"
            )))
        }
    }
}

async fn run_git(inv: &GitInvocation<'_>, label: &str) -> HermesResult<Vec<u8>> {
    let (bytes, exceeded) = run_git_capped(inv, label, MAX_GIT_OUTPUT_BYTES).await?;
    if exceeded {
        return Err(HermesError::Tool(format!(
            "git {label} stdout exceeded limit ({MAX_GIT_OUTPUT_BYTES} bytes)"
        )));
    }
    Ok(bytes)
}

async fn run_git_capped(
    inv: &GitInvocation<'_>,
    label: &str,
    maximum: usize,
) -> HermesResult<(Vec<u8>, bool)> {
    let mut child = build_git_command(inv).spawn().map_err(|error| {
        HermesError::Tool(format!("failed executing git {label}: {}", error.kind()))
    })?;
    let mut pg_guard = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stdout pipe".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| HermesError::Tool("git subprocess produced no stderr pipe".to_owned()))?;

    let stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, maximum));
    let stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, MAX_GIT_OUTPUT_BYTES));

    let status = match tokio::time::timeout(GIT_TIMEOUT, child.wait()).await {
        Ok(Ok(status)) => {
            pg_guard.disarm();
            status
        }
        Ok(Err(error)) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Tool(format!(
                "failed waiting for git {label}: {}",
                error.kind()
            )));
        }
        Err(_) => {
            pg_guard.kill_now();
            let _ = child.kill().await;
            let _ = tokio::time::timeout(PIPE_DRAIN_TIMEOUT, child.wait()).await;
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "git {label} timed out after {}s",
                GIT_TIMEOUT.as_secs()
            )));
        }
    };

    let (stdout_res, stderr_res) = tokio::join!(
        drain_pipe_task(stdout_task, "stdout"),
        drain_pipe_task(stderr_task, "stderr"),
    );
    let (stdout_bytes, stdout_exceeded) = stdout_res?;
    let (stderr_bytes, _stderr_exceeded) = stderr_res?;

    if !status.success() {
        let raw = String::from_utf8_lossy(&stderr_bytes);
        let redacted = Redactor::redact_text(raw.trim(), None);
        let clean = sanitize_inline(&redacted, MAX_STDERR_CHARS);
        return Err(HermesError::Tool(format!(
            "git {label} exited with status {status}: {clean}"
        )));
    }
    Ok((stdout_bytes, stdout_exceeded))
}

#[cfg(unix)]
fn is_safe_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    fs::metadata(path).is_ok_and(|meta| {
        let mode = meta.permissions().mode();
        meta.is_file() && (mode & 0o111 != 0) && (mode & 0o002 == 0)
    })
}

#[cfg(unix)]
fn is_safe_search_dir(dir: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;

    dir.is_absolute()
        && fs::metadata(dir)
            .is_ok_and(|meta| meta.is_dir() && (meta.permissions().mode() & 0o002 == 0))
}

fn resolve_git_binary() -> HermesResult<PathBuf> {
    #[cfg(unix)]
    {
        const FIXED_PATHS: &[&str] = &[
            "/usr/bin/git",
            "/bin/git",
            "/usr/local/bin/git",
            "/opt/homebrew/bin/git",
        ];
        for candidate in FIXED_PATHS {
            let path = Path::new(candidate);
            if is_safe_executable_file(path) {
                return Ok(path.to_path_buf());
            }
        }
        if let Some(path_env) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_env) {
                if !is_safe_search_dir(&dir) {
                    continue;
                }
                let candidate = dir.join("git");
                if is_safe_executable_file(&candidate) {
                    return Ok(candidate);
                }
            }
        }
        Err(HermesError::NotFound(
            "git executable not found in trusted paths".to_owned(),
        ))
    }
    #[cfg(not(unix))]
    {
        if let Some(path_env) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&path_env) {
                if !dir.is_absolute() {
                    continue;
                }
                let candidate = dir.join("git.exe");
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        Err(HermesError::NotFound(
            "git executable not found in PATH".to_owned(),
        ))
    }
}

fn os_args(items: &[&str]) -> Vec<OsString> {
    items.iter().copied().map(OsString::from).collect()
}

fn sanitize_io_error(action: &str, kind: ErrorKind) -> HermesError {
    HermesError::Io(std::io::Error::new(kind, format!("{action}: {kind}")))
}

fn reject_parent_dir(path: &Path, label: &str) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(format!(
            "{label} path must not be empty"
        )));
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(HermesError::Security(format!(
            "refusing parent-directory traversal in {label} path"
        )));
    }
    Ok(())
}

fn reject_symlink_dir_if_exists(path: &Path, label: &str) -> HermesResult<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(HermesError::Security(format!(
            "refusing symlink {label} directory"
        ))),
        Ok(meta) if !meta.is_dir() => Err(HermesError::Validation(format!(
            "{label} path is not a directory"
        ))),
        Ok(_) => Ok(true),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
        Err(error) => Err(sanitize_io_error(
            &format!("inspect {label} directory"),
            error.kind(),
        )),
    }
}

fn validate_workspace(workspace: &Path) -> HermesResult<PathBuf> {
    if workspace.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "workspace path must not be empty".to_owned(),
        ));
    }
    if !reject_symlink_dir_if_exists(workspace, "workspace")? {
        return Err(HermesError::NotFound(
            "workspace directory does not exist".to_owned(),
        ));
    }
    fs::canonicalize(workspace)
        .map_err(|error| sanitize_io_error("canonicalize workspace", error.kind()))
}

fn workspace_repo_hash(workspace_canon: &Path) -> String {
    #[cfg(unix)]
    let digest = {
        use std::os::unix::ffi::OsStrExt;
        Redactor::sha256_hex(workspace_canon.as_os_str().as_bytes())
    };
    #[cfg(not(unix))]
    let digest = Redactor::sha256_hex(workspace_canon.to_string_lossy().as_bytes());
    digest.get(..REPO_HASH_LEN).unwrap_or(&digest).to_owned()
}

fn validate_diff_session_id(session_id: &str) -> HermesResult<()> {
    if session_id.is_empty()
        || session_id.len() > 128
        || session_id.eq_ignore_ascii_case("current")
        || !session_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(HermesError::Validation(
            "session id must be 1..=128 ASCII alphanumeric, '-', '_', or '.' characters".to_owned(),
        ));
    }
    Ok(())
}

fn sanitize_session_id(session_id: &str) -> HermesResult<String> {
    if session_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "session id must not be empty".to_owned(),
        ));
    }
    let mut prefix = String::with_capacity(session_id.len().clamp(1, MAX_SESSION_PREFIX_LEN));
    for ch in session_id.chars() {
        if prefix.len() >= MAX_SESSION_PREFIX_LEN {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
            prefix.push(ch);
        } else {
            prefix.push('_');
        }
    }
    if prefix.is_empty() || prefix.starts_with('-') {
        prefix.insert(0, 's');
    }
    let digest = Redactor::sha256_hex(session_id.as_bytes());
    let suffix = digest.get(..SESSION_HASH_LEN).unwrap_or(&digest);
    Ok(format!("{prefix}-{suffix}"))
}

fn validate_checkpoint_id(checkpoint_id: &str) -> HermesResult<()> {
    if checkpoint_id.is_empty()
        || checkpoint_id.len() > MAX_CHECKPOINT_ID_LEN
        || checkpoint_id.starts_with('-')
        || !checkpoint_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(
            "checkpoint id must be 1..=64 ASCII alphanumeric, '-', or '_' characters".to_owned(),
        ));
    }
    Ok(())
}

fn is_valid_oid(value: &str) -> bool {
    (40..=64).contains(&value.len()) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn sanitize_inline(input: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut count = 0usize;
    for ch in input.trim().chars() {
        if count >= max_chars {
            break;
        }
        if matches!(ch, '\r' | '\n' | '\t') {
            out.push(' ');
            count += 1;
        } else if !ch.is_control() {
            out.push(ch);
            count += 1;
        }
    }
    out.trim().to_owned()
}

#[cfg_attr(unix, allow(clippy::unnecessary_wraps))]
fn parse_nul_paths(bytes: &[u8]) -> HermesResult<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in bytes.split(|&byte| byte == 0) {
        if entry.is_empty() {
            continue;
        }
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            PathBuf::from(OsStr::from_bytes(entry))
        };
        #[cfg(not(unix))]
        let path = {
            let text = std::str::from_utf8(entry).map_err(|_| {
                HermesError::Validation("git reported a non-UTF-8 workspace path".to_owned())
            })?;
            PathBuf::from(text)
        };
        paths.push(path);
    }
    Ok(paths)
}

fn protected_credential_component(name: &str) -> bool {
    const DIRECTORIES: &[&str] = &[".git", ".ssh", ".aws", ".kube", "secrets"];
    const FILES: &[&str] = &[
        ".npmrc",
        ".netrc",
        "_netrc",
        ".pgpass",
        ".pypirc",
        ".git-credentials",
        "auth.json",
        "kubeconfig",
    ];
    const PREFIXES: &[&str] = &["id_rsa", "id_ed25519", "id_ecdsa", "id_dsa"];
    const SUFFIXES: &[&str] = &[
        ".kubeconfig",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".tfstate",
        ".tfvars",
    ];

    let folded = name.to_ascii_lowercase();
    DIRECTORIES.contains(&folded.as_str())
        || FILES.contains(&folded.as_str())
        || folded == ".env"
        || folded.starts_with(".env.")
        || folded == ".envrc"
        || folded.starts_with(".env-")
        || PREFIXES.iter().any(|prefix| folded.starts_with(prefix))
        || SUFFIXES.iter().any(|suffix| folded.ends_with(suffix))
}

/// Return whether any component of `rel` names credential material that must
/// never be staged, diffed, restored, or deleted by checkpoint operations.
fn is_protected_credential_path(rel: &Path) -> bool {
    rel.components().any(|component| match component {
        Component::Normal(part) => part.to_str().is_none_or(protected_credential_component),
        Component::Prefix(_) | Component::RootDir | Component::CurDir | Component::ParentDir => {
            true
        }
    })
}

fn is_unsafe_or_protected_rel_path(rel: &Path) -> bool {
    let mut saw_normal = false;
    for component in rel.components() {
        match component {
            Component::Normal(_) => saw_normal = true,
            Component::Prefix(_)
            | Component::RootDir
            | Component::CurDir
            | Component::ParentDir => return true,
        }
    }
    !saw_normal || is_protected_credential_path(rel)
}

fn remove_workspace_file_safely(workspace: &Path, rel: &Path) -> HermesResult<()> {
    if is_unsafe_or_protected_rel_path(rel) {
        return Ok(());
    }
    let components: Vec<&OsStr> = rel
        .components()
        .filter_map(|component| match component {
            Component::Normal(part) => Some(part),
            _ => None,
        })
        .collect();
    let Some((leaf, parents)) = components.split_last() else {
        return Ok(());
    };

    let mut cursor = workspace.to_path_buf();
    for parent in parents {
        cursor.push(parent);
        match fs::symlink_metadata(&cursor) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(HermesError::Security(
                    "refusing to delete through symlinked workspace directory".to_owned(),
                ));
            }
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(()),
            Err(error) => {
                return Err(sanitize_io_error(
                    "inspect workspace ancestor",
                    error.kind(),
                ));
            }
        }
    }

    cursor.push(leaf);
    match fs::symlink_metadata(&cursor) {
        Ok(meta) if meta.is_dir() => Ok(()),
        Ok(_) => match fs::remove_file(&cursor) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
            Err(error) => Err(sanitize_io_error(
                "remove post-checkpoint file",
                error.kind(),
            )),
        },
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(sanitize_io_error(
            "inspect post-checkpoint file",
            error.kind(),
        )),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn run_test_git(git: &Path, workspace: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new(git)
            .args([
                "-c",
                "user.name=tester",
                "-c",
                "user.email=tester@local",
                "-c",
                GIT_HOOKS_PATH_NULL,
            ])
            .args(args)
            .current_dir(workspace)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", GIT_CONFIG_GLOBAL_NULL)
            .env("GIT_TERMINAL_PROMPT", "0")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    }

    #[tokio::test]
    async fn snapshot_list_dedup_and_preserves_workspace_git() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        fs::write(workspace.join(".env"), "API_KEY=initial\n").unwrap();

        let _ = run_test_git(&git, &workspace, &["init", "--quiet"]);
        let _ = run_test_git(&git, &workspace, &["add", "a.txt"]);
        let _ = run_test_git(&git, &workspace, &["commit", "--quiet", "-m", "init"]);
        let head_before = run_test_git(&git, &workspace, &["rev-parse", "HEAD"]);

        let manager = CheckpointManager::new(home.clone(), DEFAULT_MAX_CHECKPOINTS).unwrap();
        assert_eq!(manager.max_checkpoints(), DEFAULT_MAX_CHECKPOINTS);
        assert_eq!(manager.list(&workspace, "sess-1").await.unwrap().len(), 0);
        assert!(!home.exists());

        let first = manager
            .snapshot(&workspace, "sess-1", 1, "initial\nsnapshot")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(first.id, "1-1");
        assert_eq!(first.turn, 1);
        assert_eq!(first.session_id, "sess-1");
        assert_eq!(first.summary, "initial snapshot");
        assert_eq!(
            undo_hint(&first),
            "/undo to restore checkpoint 1-1 (turn 1)"
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let store_mode = fs::metadata(home.join("checkpoints").join("store"))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(store_mode & 0o777, 0o700);
        }

        // Same turn is deduplicated even after a file change.
        fs::write(workspace.join("a.txt"), "v2\n").unwrap();
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 1, "duplicate turn")
                .await
                .unwrap()
                .is_none()
        );

        let second = manager
            .snapshot(&workspace, "sess-1", 2, "updated")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.id, "2-1");

        // Unchanged tree and `.env`-only edits do not create a new checkpoint.
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 3, "no change")
                .await
                .unwrap()
                .is_none()
        );
        fs::write(workspace.join(".env"), "API_KEY=rotated\n").unwrap();
        assert!(
            manager
                .snapshot(&workspace, "sess-1", 4, "env only")
                .await
                .unwrap()
                .is_none()
        );

        let listed = manager.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, second.id);
        assert_eq!(listed[1].id, first.id);
        assert_eq!(manager.list(&workspace, "sess-2").await.unwrap().len(), 0);

        let head_after = run_test_git(&git, &workspace, &["rev-parse", "HEAD"]);
        assert_eq!(head_before, head_after);
    }

    #[tokio::test]
    async fn rollback_restores_files_and_preserves_git_env_and_ignored() {
        let Ok(git) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let workspace = temp.path().join("workspace");
        let nested = workspace.join("nested");
        fs::create_dir_all(workspace.join("sub")).unwrap();
        fs::create_dir_all(&nested).unwrap();
        fs::write(workspace.join(".gitignore"), "*.log\n").unwrap();
        fs::write(workspace.join("a.txt"), "v1").unwrap();
        fs::write(workspace.join("sub").join("keep.txt"), "keep").unwrap();
        fs::write(workspace.join(".env"), "TOKEN=one").unwrap();
        fs::write(workspace.join(".ENV.production"), "CASE_TOKEN=one").unwrap();
        fs::write(nested.join("keep.txt"), "nested-keep").unwrap();
        fs::write(workspace.join("before.log"), "keep-before").unwrap();

        let _ = run_test_git(&git, &workspace, &["init", "--quiet"]);
        let git_head_before = fs::read_to_string(workspace.join(".git").join("HEAD")).unwrap();
        let _ = run_test_git(&git, &nested, &["init", "--quiet"]);
        let _ = run_test_git(&git, &nested, &["add", "keep.txt"]);
        let _ = run_test_git(&git, &nested, &["commit", "--quiet", "-m", "init"]);
        let nested_commit_before = run_test_git(&git, &nested, &["rev-parse", "HEAD"]);

        let manager = CheckpointManager::new(home, 10).unwrap();
        let cp1 = manager
            .snapshot(&workspace, "sess-1", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::write(workspace.join("a.txt"), "v2").unwrap();
        fs::write(workspace.join(".env"), "TOKEN=two").unwrap();
        fs::write(workspace.join(".ENV.production"), "CASE_TOKEN=two").unwrap();
        fs::remove_file(workspace.join("sub").join("keep.txt")).unwrap();
        fs::write(workspace.join("added.txt"), "temp").unwrap();
        fs::write(workspace.join("sub").join("added2.txt"), "temp2").unwrap();
        fs::write(workspace.join("after.log"), "keep-after").unwrap();

        // Cross-session and invalid refspec/traversal checkpoint IDs are rejected.
        assert!(
            manager
                .rollback(&workspace, "sess-2", &cp1.id)
                .await
                .is_err()
        );
        for bad_id in [
            "",
            "../1-1",
            "1-1/../../HEAD",
            "HEAD~1",
            "1-1^{tree}",
            "-flag",
            "bad id",
        ] {
            assert!(
                manager
                    .rollback(&workspace, "sess-1", bad_id)
                    .await
                    .is_err(),
                "expected rejection for checkpoint id {bad_id:?}"
            );
        }

        let restored = manager
            .rollback(&workspace, "sess-1", &cp1.id)
            .await
            .unwrap();
        assert_eq!(restored.id, cp1.id);
        assert_eq!(fs::read_to_string(workspace.join("a.txt")).unwrap(), "v1");
        assert_eq!(
            fs::read_to_string(workspace.join("sub").join("keep.txt")).unwrap(),
            "keep"
        );
        assert!(!workspace.join("added.txt").exists());
        assert!(!workspace.join("sub").join("added2.txt").exists());
        assert_eq!(
            fs::read_to_string(workspace.join(".env")).unwrap(),
            "TOKEN=two"
        );
        assert_eq!(
            fs::read_to_string(workspace.join(".ENV.production")).unwrap(),
            "CASE_TOKEN=two"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("before.log")).unwrap(),
            "keep-before"
        );
        assert_eq!(
            fs::read_to_string(workspace.join("after.log")).unwrap(),
            "keep-after"
        );
        assert_eq!(
            fs::read_to_string(workspace.join(".git").join("HEAD")).unwrap(),
            git_head_before
        );
        assert_eq!(
            run_test_git(&git, &nested, &["rev-parse", "HEAD"]),
            nested_commit_before
        );
        assert_eq!(
            fs::read_to_string(nested.join("keep.txt")).unwrap(),
            "nested-keep"
        );
    }

    #[tokio::test]
    async fn rollback_from_empty_checkpoint_removes_added_file() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 5).unwrap();
        let workspace = temp.path().join("empty-ws");
        fs::create_dir_all(&workspace).unwrap();

        let cp = manager
            .snapshot(&workspace, "sess-empty", 1, "empty")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("stray.txt"), "remove me").unwrap();

        let _ = manager
            .rollback(&workspace, "sess-empty", &cp.id)
            .await
            .unwrap();
        assert!(!workspace.join("stray.txt").exists());
    }

    #[tokio::test]
    async fn prune_enforces_max_checkpoints_and_clamps_bounds() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(
            CheckpointManager::new(temp.path().join("h-low"), 0)
                .unwrap()
                .max_checkpoints(),
            1
        );
        assert_eq!(
            CheckpointManager::new(temp.path().join("h-high"), 9_999)
                .unwrap()
                .max_checkpoints(),
            MAX_CHECKPOINTS_LIMIT
        );

        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let home = temp.path().join("home");
        let workspace = temp.path().join("ws");
        fs::create_dir_all(&workspace).unwrap();

        let manager = CheckpointManager::new(home.clone(), 2).unwrap();
        for turn in 1..=3_u64 {
            fs::write(workspace.join("file.txt"), format!("turn-{turn}")).unwrap();
            let _ = manager
                .snapshot(&workspace, "sess-1", turn, "step")
                .await
                .unwrap()
                .unwrap();
        }
        let after_auto = manager.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(after_auto.len(), 2);
        assert_eq!(after_auto[0].id, "3-1");
        assert_eq!(after_auto[1].id, "2-1");

        let tighter = CheckpointManager::new(home, 1).unwrap();
        let removed = tighter.prune(&workspace, "sess-1").await.unwrap();
        assert_eq!(removed, 1);
        let remaining = tighter.list(&workspace, "sess-1").await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "3-1");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_symlink_home_and_workspace() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let real_home = temp.path().join("real-home");
        let link_home = temp.path().join("link-home");
        let real_ws = temp.path().join("real-ws");
        let link_ws = temp.path().join("link-ws");
        fs::create_dir_all(&real_home).unwrap();
        fs::create_dir_all(&real_ws).unwrap();
        symlink(&real_home, &link_home).unwrap();
        symlink(&real_ws, &link_ws).unwrap();

        assert!(CheckpointManager::new(link_home, 5).is_err());
        let manager = CheckpointManager::new(real_home, 5).unwrap();
        assert!(manager.snapshot(&link_ws, "sess-1", 1, "x").await.is_err());
    }

    #[tokio::test]
    async fn diff_is_session_scoped_bounded_and_excludes_dotenv() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("nested")).unwrap();
        fs::write(workspace.join("a.txt"), "before\n").unwrap();
        fs::write(workspace.join(".env"), "ROOT_SECRET=never-render\n").unwrap();
        fs::write(
            workspace.join("nested").join(".env.local"),
            "NESTED_SECRET=never-render\n",
        )
        .unwrap();
        let checkpoint = manager
            .snapshot(&workspace, "sess-1", 1, "base")
            .await
            .unwrap()
            .unwrap();

        fs::write(workspace.join("a.txt"), "after\n").unwrap();
        fs::write(workspace.join("added.txt"), "new-file-contents\n").unwrap();
        fs::write(workspace.join(".env"), "ROOT_SECRET=rotated\n").unwrap();
        fs::write(workspace.join(".ENV.local"), "CASE_SECRET=never-render\n").unwrap();
        let rendered = manager
            .diff(&workspace, "sess-1", &checkpoint.id)
            .await
            .unwrap();
        assert!(rendered.diff.contains("after"));
        assert!(rendered.diff.contains("new-file-contents"));
        assert!(rendered.stat.contains("added.txt"));
        assert!(!rendered.diff.contains("never-render"));
        assert!(!rendered.stat.contains(".env"));
        assert!(!rendered.stat.contains(".ENV"));
        assert!(!rendered.truncated);
        let cumulative = manager
            .session_diff(&workspace, "sess-1")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(cumulative, rendered);
        assert!(
            manager
                .session_diff(&workspace, "sess-2")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            manager
                .diff(&workspace, "sess-2", &checkpoint.id)
                .await
                .is_err()
        );
        assert!(
            manager
                .diff(&workspace, "../sess-1", &checkpoint.id)
                .await
                .is_err()
        );
        assert!(manager.diff(&workspace, "sess-1", "HEAD~1").await.is_err());

        fs::write(
            workspace.join("a.txt"),
            format!("{}\n", "x".repeat(100_000)),
        )
        .unwrap();
        let truncated = manager
            .diff(&workspace, "sess-1", &checkpoint.id)
            .await
            .unwrap();
        assert!(truncated.truncated);
        assert!(truncated.stat.len() + truncated.diff.len() <= MAX_DIFF_OUTPUT_BYTES);
    }

    fn write_fixture(workspace: &Path, relative: &str, contents: &str) {
        let path = workspace.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }

    #[tokio::test]
    async fn checkpoint_diffs_exclude_credential_files_at_every_depth() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(workspace.join("nested").join(".ssh")).unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        let credentials = [
            ".npmrc",
            "kubeconfig",
            ".envrc",
            "id_rsa",
            "nested/.npmrc",
            "nested/kubeconfig",
            "nested/.envrc",
            "nested/.ssh/id_rsa",
        ];
        for relative in credentials {
            write_fixture(&workspace, relative, "credential-before\n");
        }
        let checkpoint = manager
            .snapshot(&workspace, "sess-credentials", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "after\n").unwrap();
        for relative in credentials {
            write_fixture(&workspace, relative, "credential-after\n");
        }
        let rendered = manager
            .diff(&workspace, "sess-credentials", &checkpoint.id)
            .await
            .unwrap();
        let cumulative = manager
            .session_diff(&workspace, "sess-credentials")
            .await
            .unwrap()
            .unwrap();
        assert!(rendered.diff.contains("after"));
        for output in [&rendered, &cumulative] {
            assert!(!output.diff.contains("credential-after"));
            assert!(!output.diff.contains("credential-before"));
            for relative in credentials {
                let name = Path::new(relative)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                assert!(
                    !output.stat.contains(&name),
                    "diff stat listed credential {relative}: {}",
                    output.stat
                );
            }
        }
    }

    #[tokio::test]
    async fn rollback_never_overwrites_or_deletes_credential_files() {
        let Ok(_) = resolve_git_binary() else {
            return;
        };
        let temp = tempfile::tempdir().unwrap();
        let manager = CheckpointManager::new(temp.path().join("home"), 10).unwrap();
        let workspace = temp.path().join("workspace");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("tracked.txt"), "before\n").unwrap();
        let existing = [".npmrc", "kubeconfig", ".envrc", "id_rsa"];
        for relative in existing {
            write_fixture(&workspace, relative, "credential-v1\n");
        }
        let checkpoint = manager
            .snapshot(&workspace, "sess-credentials", 1, "base")
            .await
            .unwrap()
            .unwrap();
        fs::write(workspace.join("tracked.txt"), "after\n").unwrap();
        for relative in existing {
            write_fixture(&workspace, relative, "credential-v2\n");
        }
        let added = [
            ".env-extra",
            "secrets/kubeconfig",
            "nested/.envrc",
            "nested/.ssh/id_rsa",
        ];
        for relative in added {
            write_fixture(&workspace, relative, "post-checkpoint\n");
        }
        let _ = manager
            .rollback(&workspace, "sess-credentials", &checkpoint.id)
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(workspace.join("tracked.txt")).unwrap(),
            "before\n"
        );
        for relative in existing {
            assert_eq!(
                fs::read_to_string(workspace.join(relative)).unwrap(),
                "credential-v2\n",
                "rollback overwrote {relative}"
            );
        }
        for relative in added {
            assert_eq!(
                fs::read_to_string(workspace.join(relative)).unwrap(),
                "post-checkpoint\n",
                "rollback deleted {relative}"
            );
        }
    }

    #[test]
    fn diff_redaction_precedes_byte_truncation() {
        let secret = format!("sk-{}", "a".repeat(80));
        let raw = format!("prefix {secret} suffix");
        let (bounded, truncated) = redacted_bounded_utf8(raw.as_bytes(), 20);
        assert!(truncated);
        assert!(!bounded.contains("sk-"));
        assert!(!bounded.contains("aaaaaaaa"));
    }
}
