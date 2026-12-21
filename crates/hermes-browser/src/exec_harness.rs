//! Confined, approval-gated argv execution primitives for browser workflows.
//!
//! [`PathPolicy`] protects harness file access but does not sandbox the spawned
//! program. Descriptor-pinned working directories, kernel-sealed approved-script
//! materialization, and process-group containment are supported only on Linux;
//! other platforms fail closed. Process-group teardown stops normal background
//! descendants, but same-UID `setsid` or job-control (`set -m`) escapes require
//! cgroup v2 or PID-namespace sandboxing.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::future::Future;
use std::io::Read as _;
#[cfg(target_os = "linux")]
use std::io::{Seek as _, SeekFrom, Write as _};
#[cfg(target_os = "linux")]
use std::os::fd::OwnedFd;
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{PathPolicy, is_dangerous_env_key, validate_env_entry};
use hermes_tools::{ApprovalGrantHandle, PreparedApproval, Tool, ToolContext, ToolResult};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio::task::{AbortHandle, JoinHandle};

use crate::VaultPreviewRedactor;

/// Maximum accepted size of one script read through [`PathPolicy`].
pub const MAX_EXEC_SCRIPT_BYTES: usize = 256 * 1024;
/// Maximum retained bytes across standard output and standard error.
pub const MAX_EXEC_OUTPUT_BYTES: usize = 64 * 1024;
/// Longest caller-selectable execution deadline.
pub const MAX_EXEC_TIMEOUT: Duration = Duration::from_secs(300);
/// Default lifetime of one outstanding execution approval.
pub const DEFAULT_GRANT_TTL: Duration = Duration::from_secs(60);
/// Maximum number of simultaneously outstanding execution approvals.
pub const MAX_OUTSTANDING_GRANTS: usize = 64;
/// Maximum combined UTF-8 bytes in environment keys and values.
pub const MAX_EXEC_ENV_BYTES: usize = 32 * 1024;
/// Maximum UTF-8 bytes in one environment key.
pub const MAX_EXEC_ENV_KEY_BYTES: usize = 256;
/// Maximum UTF-8 bytes in one environment value.
pub const MAX_EXEC_ENV_VALUE_BYTES: usize = 4096;

const DEFAULT_EXEC_TIMEOUT: Duration = Duration::from_secs(30);
const PIPE_CHUNK_BYTES: usize = 8192;
const PIPE_DRAIN_GRACE: Duration = Duration::from_secs(1);
const CHILD_REAP_GRACE: Duration = Duration::from_secs(2);
const MAX_EXEC_ARGUMENT_BYTES: usize = 64 * 1024;
const MAX_EXEC_ENVIRONMENT_ENTRIES: usize = 64;

/// Derive the single stable sidecar name used for launch and teardown.
///
/// Raw names contain at most 57 safe ASCII bytes. Other valid inputs produce
/// `h` followed by 63 lowercase hexadecimal digest characters. The resulting
/// 64-byte hashed form is disjoint by length from every raw form.
pub fn derive_sidecar_name(name: &str) -> HermesResult<String> {
    if name.is_empty() || name.trim().is_empty() {
        return Err(HermesError::Validation(
            "sidecar name must not be empty or whitespace-only".to_owned(),
        ));
    }
    if name.len() > 128 {
        return Err(HermesError::Validation(
            "sidecar name exceeds 128 UTF-8 bytes".to_owned(),
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "sidecar name contains a control character".to_owned(),
        ));
    }
    if name.contains(['/', '\\']) {
        return Err(HermesError::Validation(
            "sidecar name contains a path separator".to_owned(),
        ));
    }
    if matches!(name, "." | "..") {
        return Err(HermesError::Validation(
            "sidecar name must not be a relative path component".to_owned(),
        ));
    }
    if name.len() <= 57
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Ok(name.to_owned());
    }

    let mut digest = hex::encode(Sha256::digest(name.as_bytes()));
    digest.truncate(63);
    Ok(format!("h{digest}"))
}

/// A script opened and hashed beneath the pinned workspace root.
pub struct ResolvedExecScript {
    path: PathBuf,
    bytes: Vec<u8>,
    sha256: String,
    _source_file: std::fs::File,
}

impl ResolvedExecScript {
    /// Return the resolved in-workspace path of the opened regular file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the complete script bytes, bounded by [`MAX_EXEC_SCRIPT_BYTES`].
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Return the lowercase SHA-256 digest of [`Self::bytes`].
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Return the exact approved byte count.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        self.bytes.len()
    }
}

impl std::fmt::Debug for ResolvedExecScript {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolvedExecScript")
            .field("path", &self.path)
            .field("sha256", &self.sha256)
            .field("byte_len", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// Open, bind, hash, and retain the verified script descriptor.
pub fn resolve_and_read_script(
    policy: &PathPolicy,
    path: &Path,
) -> HermesResult<ResolvedExecScript> {
    let (mut file, resolved) = policy.open_read_resolved(path)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take((MAX_EXEC_SCRIPT_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_EXEC_SCRIPT_BYTES {
        return Err(HermesError::Validation(format!(
            "script exceeds {MAX_EXEC_SCRIPT_BYTES} bytes"
        )));
    }
    let sha256 = hex::encode(Sha256::digest(&bytes));
    Ok(ResolvedExecScript {
        path: resolved,
        bytes,
        sha256,
        _source_file: file,
    })
}

/// Anonymous executable copy of the exact byte buffer approved by the operator.
#[derive(Clone, Debug)]
pub struct MaterializedApprovedScript {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    descriptor: Arc<OwnedFd>,
}

impl MaterializedApprovedScript {
    /// Return the descriptor path used only for process creation.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(target_os = "linux")]
    fn clear_cloexec_for_spawn(&self) -> std::io::Result<()> {
        rustix::io::fcntl_setfd(self.descriptor.as_ref(), rustix::io::FdFlags::empty())
            .map_err(std::io::Error::from)
    }
}

impl PartialEq for MaterializedApprovedScript {
    fn eq(&self, other: &Self) -> bool {
        self.path == other.path
    }
}

impl Eq for MaterializedApprovedScript {}

#[cfg(target_os = "linux")]
fn seal_and_verify_memfd(
    mut file: std::fs::File,
    expected_bytes: &[u8],
    expected_sha256: &str,
) -> HermesResult<Arc<OwnedFd>> {
    use rustix::fs::{SealFlags, fcntl_add_seals};

    fcntl_add_seals(
        &file,
        SealFlags::WRITE | SealFlags::GROW | SealFlags::SHRINK | SealFlags::SEAL,
    )
    .map_err(std::io::Error::from)?;
    file.seek(SeekFrom::Start(0))?;
    let mut materialized_bytes = Vec::with_capacity(expected_bytes.len());
    file.read_to_end(&mut materialized_bytes)?;
    if materialized_bytes.as_slice() == expected_bytes
        && hex::encode(Sha256::digest(&materialized_bytes)) == expected_sha256
    {
        file.seek(SeekFrom::Start(0))?;
        Ok(Arc::new(OwnedFd::from(file)))
    } else {
        Err(HermesError::Security(
            "approved script bytes do not match the bound digest".to_owned(),
        ))
    }
}

/// Materialize verified bytes in a kernel-sealed anonymous executable.
#[cfg(target_os = "linux")]
pub fn materialize_approved_script(
    script: &ResolvedExecScript,
) -> HermesResult<MaterializedApprovedScript> {
    use std::os::fd::AsRawFd as _;

    use rustix::fs::{MemfdFlags, memfd_create};

    let descriptor = memfd_create(
        c"hermes-browser-exec",
        MemfdFlags::ALLOW_SEALING | MemfdFlags::CLOEXEC,
    )
    .map_err(std::io::Error::from)?;
    let mut file = std::fs::File::from(descriptor);
    file.write_all(script.bytes())?;
    let descriptor = seal_and_verify_memfd(file, script.bytes(), script.sha256())?;
    let path = PathBuf::from(format!("/proc/self/fd/{}", descriptor.as_raw_fd()));
    Ok(MaterializedApprovedScript { path, descriptor })
}

/// Refuse platforms without descriptor-pinned Linux execution guarantees.
#[cfg(not(target_os = "linux"))]
pub fn materialize_approved_script(
    _script: &ResolvedExecScript,
) -> HermesResult<MaterializedApprovedScript> {
    Err(HermesError::Security(
        "approved script execution is supported only on Linux".to_owned(),
    ))
}

/// A validated working directory whose descriptor remains open for its lifetime.
#[derive(Debug)]
pub struct PinnedWorkingDir {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    directory: OwnedFd,
}

impl PinnedWorkingDir {
    /// Return the resolved workspace-confined directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the live `/proc/self/fd` path for the pinned child directory.
    #[cfg(target_os = "linux")]
    pub fn command_path(&self) -> HermesResult<PathBuf> {
        use std::os::fd::AsRawFd as _;

        let path = PathBuf::from(format!("/proc/self/fd/{}", self.directory.as_raw_fd()));
        std::fs::read_link(&path)?;
        Ok(path)
    }

    /// Refuse path-based working directories on unsupported platforms.
    #[cfg(not(target_os = "linux"))]
    pub fn command_path(&self) -> HermesResult<PathBuf> {
        Err(HermesError::Security(
            "descriptor-pinned working directories are supported only on Linux".to_owned(),
        ))
    }
}

/// Open and validate a working directory beneath the pinned workspace root.
#[cfg(target_os = "linux")]
pub fn pin_working_dir(policy: &PathPolicy, path: &Path) -> HermesResult<PinnedWorkingDir> {
    let (directory, resolved) = policy.open_dir(path)?;
    Ok(PinnedWorkingDir {
        path: resolved,
        directory,
    })
}

/// Refuse platforms without descriptor-relative directory confinement.
#[cfg(not(target_os = "linux"))]
pub fn pin_working_dir(_policy: &PathPolicy, _path: &Path) -> HermesResult<PinnedWorkingDir> {
    Err(HermesError::Security(
        "descriptor-pinned working directories are supported only on Linux".to_owned(),
    ))
}

/// Atomically write an artifact beneath the pinned workspace root.
pub fn write_harness_artifact(
    policy: &PathPolicy,
    path: &Path,
    bytes: &[u8],
) -> HermesResult<PathBuf> {
    policy
        .write_atomic_with_status(path, bytes, true)
        .map(|outcome| outcome.path)
}

/// Shared positive target-to-owner attribution for concurrent browser scopes.
#[derive(Debug, Default)]
pub struct TabOwnershipRegistry {
    owners: Mutex<BTreeMap<String, String>>,
}

impl TabOwnershipRegistry {
    fn claim(&self, owner: &str, target_id: &str) -> HermesResult<()> {
        let mut owners = self.owners.lock().map_err(|_| {
            HermesError::Security("tab ownership registry is unavailable".to_owned())
        })?;
        if owners
            .get(target_id)
            .is_some_and(|existing| existing != owner)
        {
            return Err(HermesError::Conflict(
                "browser target already belongs to another owner".to_owned(),
            ));
        }
        owners.insert(target_id.to_owned(), owner.to_owned());
        Ok(())
    }

    fn release(&self, owner: &str, target_id: &str) -> HermesResult<bool> {
        let mut owners = self.owners.lock().map_err(|_| {
            HermesError::Security("tab ownership registry is unavailable".to_owned())
        })?;
        if owners.get(target_id).map(String::as_str) != Some(owner) {
            return Ok(false);
        }
        owners.remove(target_id);
        Ok(true)
    }
}

/// Positive per-owner creation evidence and independent current-target state.
///
/// The type is deliberately not deserializable: [`ExecTabOwnership`] values
/// exist only through [`ExecTabOwnership::with_registry`], so they can never be
/// re-created into a detached, unregistered state that bypasses the shared
/// [`TabOwnershipRegistry`] ownership checks. Serialization skips the live
/// registry handle and emits only the auditable `owner`/`created`/`current`
/// fields.
#[derive(Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecTabOwnership {
    owner: String,
    created: BTreeSet<String>,
    current: Option<String>,
    #[serde(skip)]
    registry: Arc<TabOwnershipRegistry>,
}

impl ExecTabOwnership {
    /// Construct ownership state sharing a registry with concurrent owners.
    pub fn with_registry(
        owner: impl Into<String>,
        registry: Arc<TabOwnershipRegistry>,
    ) -> HermesResult<Self> {
        let owner = owner.into();
        if owner.trim().is_empty() {
            return Err(HermesError::Validation(
                "tab owner must not be empty".to_owned(),
            ));
        }
        Ok(Self {
            owner,
            created: BTreeSet::new(),
            current: None,
            registry,
        })
    }

    /// Return the stable owner identity.
    #[must_use]
    pub fn owner(&self) -> &str {
        &self.owner
    }

    /// Return targets with positive creation evidence for this owner.
    #[must_use]
    pub const fn created(&self) -> &BTreeSet<String> {
        &self.created
    }

    /// Return the current target without implying ownership.
    #[must_use]
    pub fn current(&self) -> Option<&str> {
        self.current.as_deref()
    }

    /// Record the target ID returned by a successful creation response.
    pub fn record_created(&mut self, target_id: impl Into<String>) -> HermesResult<()> {
        let target_id = target_id.into();
        if target_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "created browser target ID must not be empty".to_owned(),
            ));
        }
        self.registry.claim(&self.owner, &target_id)?;
        self.created.insert(target_id);
        Ok(())
    }

    /// Change the current target without changing ownership.
    pub fn set_current(&mut self, target_id: impl Into<String>) {
        self.current = Some(target_id.into());
    }

    /// Clear and return the current target without changing ownership.
    pub fn take_current(&mut self) -> Option<String> {
        self.current.take()
    }

    /// Forget a manually closed target so teardown cannot close it again.
    pub fn remove_created(&mut self, target_id: &str) -> bool {
        let removed = self.created.remove(target_id);
        removed
            && self
                .registry
                .release(&self.owner, target_id)
                .is_ok_and(|released| released)
    }

    /// Atomically detach and return only targets still attributed to this owner.
    pub fn drain_owned_for_teardown(&mut self) -> Vec<String> {
        std::mem::take(&mut self.created)
            .into_iter()
            .filter(|target_id| {
                self.registry
                    .release(&self.owner, target_id)
                    .is_ok_and(|released| released)
            })
            .collect()
    }
}

impl Drop for ExecTabOwnership {
    fn drop(&mut self) {
        let _ = self.drain_owned_for_teardown();
    }
}

/// The exact invocation identity covered by one execution approval.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecApprovalRequest {
    /// Session for which approval was granted.
    pub session_id: String,
    /// Canonical workspace root used to open and hash the script.
    pub canonical_workspace_root: PathBuf,
    /// Lowercase SHA-256 digest of the exact approved script.
    pub script_sha256: String,
    /// Canonical digest of the script, argv, cwd, environment, deadline, and cap.
    pub invocation_sha256: String,
    /// Unique upstream call identifier.
    pub call_id: String,
}

impl ExecApprovalRequest {
    /// Construct a bound approval request.
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        canonical_workspace_root: impl Into<PathBuf>,
        script_sha256: impl Into<String>,
        invocation_sha256: impl Into<String>,
        call_id: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            canonical_workspace_root: canonical_workspace_root.into(),
            script_sha256: script_sha256.into(),
            invocation_sha256: invocation_sha256.into(),
            call_id: call_id.into(),
        }
    }
}

/// Proof that one bound request was issued and has not yet been consumed.
#[derive(Debug)]
pub struct ExecApprovalGrant {
    request: ExecApprovalRequest,
    script: Option<Arc<ResolvedExecScript>>,
    store: ExecGrantStore,
    revoke_on_drop: bool,
}

impl ExecApprovalGrant {
    /// Return the invocation identity carried by this grant.
    #[must_use]
    pub const fn request(&self) -> &ExecApprovalRequest {
        &self.request
    }

    /// Return the immutable approved script snapshot when this is an exec grant.
    #[must_use]
    pub fn script(&self) -> Option<&ResolvedExecScript> {
        self.script.as_deref()
    }
}

impl Drop for ExecApprovalGrant {
    fn drop(&mut self) {
        if self.revoke_on_drop {
            self.store.revoke(&self.request);
        }
    }
}

#[derive(Debug)]
struct GrantEntry {
    issued_at: Instant,
    script: Option<Arc<ResolvedExecScript>>,
}

#[derive(Debug)]
struct GrantStoreInner {
    grants: BTreeMap<ExecApprovalRequest, GrantEntry>,
    closed: BTreeMap<ExecApprovalRequest, Instant>,
    ttl: Duration,
}

impl Default for GrantStoreInner {
    fn default() -> Self {
        Self {
            grants: BTreeMap::new(),
            closed: BTreeMap::new(),
            ttl: DEFAULT_GRANT_TTL,
        }
    }
}

/// Thread-safe store with expiry, capacity bounds, and atomic single-use consume.
#[derive(Debug, Clone, Default)]
pub struct ExecGrantStore {
    inner: Arc<Mutex<GrantStoreInner>>,
}

impl ExecGrantStore {
    /// Issue one grant for a validated, canonical invocation identity.
    pub fn issue(&self, request: ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.issue_inner(request, None)
    }

    fn issue_with_script(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
    ) -> HermesResult<ExecApprovalGrant> {
        if request.script_sha256 != script.sha256() {
            return Err(HermesError::Security(
                "approved script snapshot does not match the grant digest".to_owned(),
            ));
        }
        self.issue_inner(request, Some(script))
    }

    fn issue_inner(
        &self,
        request: ExecApprovalRequest,
        script: Option<Arc<ResolvedExecScript>>,
    ) -> HermesResult<ExecApprovalGrant> {
        validate_approval_request(&request)?;
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        if inner.closed.contains_key(&request) || inner.grants.contains_key(&request) {
            return Err(HermesError::Conflict(
                "the approval invocation is already issued or closed".to_owned(),
            ));
        }
        if inner.grants.len() >= MAX_OUTSTANDING_GRANTS {
            return Err(HermesError::Conflict(format!(
                "execution approval grant limit of {MAX_OUTSTANDING_GRANTS} has been reached"
            )));
        }
        let grant_script = script.clone();
        inner.grants.insert(
            request.clone(),
            GrantEntry {
                issued_at: now,
                script,
            },
        );
        Ok(ExecApprovalGrant {
            request,
            script: grant_script,
            store: self.clone(),
            revoke_on_drop: true,
        })
    }

    /// Atomically consume the grant matching every bound field.
    ///
    /// A missing, expired, mismatched, or previously consumed grant is denied,
    /// and a consumed invocation is recorded as closed so it can never be
    /// re-issued or consumed again.
    pub fn consume(&self, request: &ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        let entry = inner.grants.remove(request).ok_or_else(|| {
            HermesError::Security("no unconsumed approval grant matches this invocation".to_owned())
        })?;
        record_closed(&mut inner, request, now);
        Ok(ExecApprovalGrant {
            request: request.clone(),
            script: entry.script,
            store: self.clone(),
            revoke_on_drop: false,
        })
    }

    /// Consume the unique script grant bound to authoritative call identifiers.
    ///
    /// The consumed invocation is recorded as closed so a closed grant cannot
    /// be re-issued and reused after its single consumption.
    pub fn consume_script(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
    ) -> HermesResult<ExecApprovalGrant> {
        if session_id.trim().is_empty() || call_id.trim().is_empty() {
            return Err(HermesError::Validation(
                "approval session and call identifiers must not be empty".to_owned(),
            ));
        }
        if Some(canonical_workspace_root)
            != std::fs::canonicalize(canonical_workspace_root)
                .ok()
                .as_deref()
        {
            return Err(HermesError::Security(
                "approval workspace root is not canonical".to_owned(),
            ));
        }
        let mut inner = self.lock()?;
        let now = Instant::now();
        prune_grants(&mut inner, now);
        let matches: Vec<_> = inner
            .grants
            .keys()
            .filter(|request| {
                request.session_id == session_id
                    && request.canonical_workspace_root == canonical_workspace_root
                    && request.call_id == call_id
            })
            .cloned()
            .collect();
        let [request] = matches.as_slice() else {
            return Err(HermesError::Security(
                "no unique unconsumed script grant matches this call".to_owned(),
            ));
        };
        let entry = inner.grants.remove(request).ok_or_else(|| {
            HermesError::Security("approved script grant disappeared before use".to_owned())
        })?;
        record_closed(&mut inner, request, now);
        if entry.script.is_none() {
            return Err(HermesError::Security(
                "approval grant has no approved script snapshot".to_owned(),
            ));
        }
        Ok(ExecApprovalGrant {
            request: request.clone(),
            script: entry.script,
            store: self.clone(),
            revoke_on_drop: false,
        })
    }

    fn revoke(&self, request: &ExecApprovalRequest) {
        if let Ok(mut inner) = self.inner.lock() {
            let now = Instant::now();
            prune_grants(&mut inner, now);
            record_closed(&mut inner, request, now);
        }
    }

    fn lock(&self) -> HermesResult<MutexGuard<'_, GrantStoreInner>> {
        self.inner.lock().map_err(|_| {
            HermesError::Security("execution approval store is unavailable".to_owned())
        })
    }
}

fn prune_grants(inner: &mut GrantStoreInner, now: Instant) {
    let ttl = inner.ttl;
    inner
        .grants
        .retain(|_, entry| now.saturating_duration_since(entry.issued_at) < ttl);
    inner
        .closed
        .retain(|_, closed_at| now.saturating_duration_since(*closed_at) < ttl);
}

/// Record `request` as closed: it can no longer be issued until the store TTL
/// prunes the entry, bounding the retained closed set exactly like `revoke`.
///
/// Used by both revocation and consumption so a closed or consumed grant can
/// never be re-issued and reused.
fn record_closed(inner: &mut GrantStoreInner, request: &ExecApprovalRequest, now: Instant) {
    inner.grants.remove(request);
    if inner.closed.len() >= MAX_OUTSTANDING_GRANTS
        && let Some(oldest) = inner
            .closed
            .iter()
            .min_by_key(|(_, closed_at)| *closed_at)
            .map(|(request, _)| request.clone())
    {
        inner.closed.remove(&oldest);
    }
    inner.closed.insert(request.clone(), now);
}

/// Fail-closed approval gate shared by approval producers and script execution.
#[derive(Debug, Clone, Default)]
pub struct ExecApprovalGate {
    store: ExecGrantStore,
}

impl ExecApprovalGate {
    /// Wrap a grant store.
    #[must_use]
    pub const fn new(store: ExecGrantStore) -> Self {
        Self { store }
    }

    /// Return the shared store used by this gate.
    #[must_use]
    pub const fn store(&self) -> &ExecGrantStore {
        &self.store
    }

    /// Issue a grant through this gate's shared store.
    pub fn issue(&self, request: ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.store.issue(request)
    }

    fn issue_with_script(
        &self,
        request: ExecApprovalRequest,
        script: Arc<ResolvedExecScript>,
    ) -> HermesResult<ExecApprovalGrant> {
        self.store.issue_with_script(request, script)
    }

    /// Consume a grant immediately, denying when no exact match exists.
    pub fn consume(&self, request: &ExecApprovalRequest) -> HermesResult<ExecApprovalGrant> {
        self.store.consume(request)
    }

    /// Consume a script grant using authoritative invocation identifiers.
    pub fn consume_script(
        &self,
        session_id: &str,
        canonical_workspace_root: &Path,
        call_id: &str,
    ) -> HermesResult<ExecApprovalGrant> {
        self.store
            .consume_script(session_id, canonical_workspace_root, call_id)
    }

    /// Await an approval result and consume its grant exactly once.
    ///
    /// Deadline expiry, cancellation, source errors, mismatches, missing grants,
    /// and destruction of this future all close the invocation to late issuance.
    pub async fn wait_and_consume<F>(
        &self,
        request: &ExecApprovalRequest,
        approval: F,
        wait: Duration,
        cancel: &watch::Receiver<bool>,
    ) -> HermesResult<ExecApprovalGrant>
    where
        F: Future<Output = HermesResult<ExecApprovalGrant>>,
    {
        let request = request.clone();
        let mut wait_guard = ApprovalWaitGuard::new(self.store.clone(), request.clone());
        let mut cancel = cancel.clone();
        let operation = async {
            if *cancel.borrow() {
                return Err(HermesError::Cancelled(
                    "execution approval was cancelled".to_owned(),
                ));
            }
            tokio::select! {
                biased;
                changed = cancel.changed() => {
                    let detail = if changed.is_ok() {
                        "execution approval was cancelled"
                    } else {
                        "execution approval cancellation channel closed"
                    };
                    Err(HermesError::Cancelled(detail.to_owned()))
                }
                result = approval => {
                    let grant = result?;
                    if grant.request() != &request {
                        return Err(HermesError::Security(
                            "approval grant does not match the requested invocation".to_owned(),
                        ));
                    }
                    self.store.consume(&request)
                }
            }
        };
        match tokio::time::timeout(wait, operation).await {
            Ok(Ok(grant)) => {
                wait_guard.disarm();
                Ok(grant)
            }
            Ok(Err(error)) => {
                self.store.revoke(&request);
                Err(error)
            }
            Err(_) => {
                self.store.revoke(&request);
                Err(HermesError::Timeout(
                    "execution approval wait exceeded its deadline".to_owned(),
                ))
            }
        }
    }
}

struct ApprovalWaitGuard {
    store: ExecGrantStore,
    request: ExecApprovalRequest,
    armed: bool,
}

impl ApprovalWaitGuard {
    const fn new(store: ExecGrantStore, request: ExecApprovalRequest) -> Self {
        Self {
            store,
            request,
            armed: true,
        }
    }

    const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ApprovalWaitGuard {
    fn drop(&mut self) {
        if self.armed {
            self.store.revoke(&self.request);
        }
    }
}

fn validate_approval_request(request: &ExecApprovalRequest) -> HermesResult<()> {
    if request.session_id.trim().is_empty() || request.call_id.trim().is_empty() {
        return Err(HermesError::Validation(
            "approval session and call identifiers must not be empty".to_owned(),
        ));
    }
    if !is_sha256_digest(&request.script_sha256) {
        return Err(HermesError::Validation(
            "approval script digest must be 64 lowercase hexadecimal characters".to_owned(),
        ));
    }
    if !is_sha256_digest(&request.invocation_sha256) {
        return Err(HermesError::Validation(
            "approval invocation digest must be 64 lowercase hexadecimal characters".to_owned(),
        ));
    }
    if !request.canonical_workspace_root.is_absolute() {
        return Err(HermesError::Validation(
            "approval workspace root must be absolute".to_owned(),
        ));
    }
    let canonical = std::fs::canonicalize(&request.canonical_workspace_root).map_err(|error| {
        HermesError::Security(format!(
            "approval workspace root cannot be canonicalized: {error}"
        ))
    })?;
    if canonical != request.canonical_workspace_root {
        return Err(HermesError::Security(
            "approval workspace root is not canonical".to_owned(),
        ));
    }
    Ok(())
}

fn is_sha256_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

struct PreparedExecInvocation {
    working_dir: PinnedWorkingDir,
    cwd: PathBuf,
    script_args: Vec<String>,
    environment: Vec<(OsString, OsString)>,
    timeout_secs: u64,
    max_output_bytes: usize,
    invocation_sha256: String,
}

fn prepare_exec_invocation(
    args: &Value,
    ctx: &ToolContext,
    script_sha256: &str,
) -> HermesResult<PreparedExecInvocation> {
    let cwd = optional_exec_string(args, "cwd")?.unwrap_or(".");
    let working_dir = pin_working_dir(&ctx.path_policy, Path::new(cwd))?;
    let _command_path = working_dir.command_path()?;
    let cwd = working_dir.path().to_path_buf();
    let script_args = exec_script_args(args)?;
    let environment = exec_environment(args)?;
    let timeout_secs = exec_timeout_secs(args)?;
    let max_output_bytes = exec_output_cap(args)?;
    let invocation_sha256 = canonical_invocation_sha256(
        script_sha256,
        &script_args,
        &cwd,
        &environment,
        timeout_secs,
        max_output_bytes,
    );
    Ok(PreparedExecInvocation {
        working_dir,
        cwd,
        script_args,
        environment,
        timeout_secs,
        max_output_bytes,
        invocation_sha256,
    })
}

fn hash_invocation_field(hasher: &mut Sha256, bytes: &[u8]) {
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(byte_len.to_be_bytes());
    hasher.update(bytes);
}

fn canonical_invocation_sha256(
    script_sha256: &str,
    script_args: &[String],
    canonical_cwd: &Path,
    sorted_environment: &[(OsString, OsString)],
    timeout_secs: u64,
    max_output_bytes: usize,
) -> String {
    let mut hasher = Sha256::new();
    hash_invocation_field(&mut hasher, b"hermes-browser-exec-invocation-v1");
    hash_invocation_field(&mut hasher, script_sha256.as_bytes());
    let argument_count = u64::try_from(script_args.len()).unwrap_or(u64::MAX);
    hasher.update(argument_count.to_be_bytes());
    for argument in script_args {
        hash_invocation_field(&mut hasher, argument.as_bytes());
    }
    hash_invocation_field(&mut hasher, canonical_cwd.as_os_str().as_encoded_bytes());
    let environment_count = u64::try_from(sorted_environment.len()).unwrap_or(u64::MAX);
    hasher.update(environment_count.to_be_bytes());
    for (key, value) in sorted_environment {
        hash_invocation_field(&mut hasher, key.as_encoded_bytes());
        hash_invocation_field(&mut hasher, value.as_encoded_bytes());
    }
    hasher.update(timeout_secs.to_be_bytes());
    let output_cap = u64::try_from(max_output_bytes).unwrap_or(u64::MAX);
    hasher.update(output_cap.to_be_bytes());
    hex::encode(hasher.finalize())
}

/// One direct argv invocation with a clean environment and bounded pipes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptInvocation {
    /// Executable followed by literal arguments; no command string is interpreted.
    pub argv: Vec<OsString>,
    /// Validated working directory retained across process creation.
    pub cwd: PathBuf,
    /// Maximum time spent waiting for the direct child.
    pub timeout: Duration,
    /// Complete child environment after [`Command::env_clear`].
    pub env_allowlist: Vec<(OsString, OsString)>,
    /// Combined standard output and standard error retention limit.
    pub max_output_bytes: usize,
    approved_script: Option<MaterializedApprovedScript>,
}

impl ScriptInvocation {
    /// Construct an invocation with default deadline, empty environment, and cap.
    #[must_use]
    pub fn new(argv: Vec<OsString>, cwd: PathBuf) -> Self {
        Self {
            argv,
            cwd,
            timeout: DEFAULT_EXEC_TIMEOUT,
            env_allowlist: Vec::new(),
            max_output_bytes: MAX_EXEC_OUTPUT_BYTES,
            approved_script: None,
        }
    }

    fn with_approved_script(mut self, approved_script: MaterializedApprovedScript) -> Self {
        self.approved_script = Some(approved_script);
        self
    }
}

/// Captured direct-child result with raw output bounded before UTF-8 decoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptOutput {
    /// Portable exit code, absent after signal termination or an incomplete reap.
    pub exit_code: Option<i32>,
    /// Retained standard output bytes.
    pub stdout: Vec<u8>,
    /// Retained standard error bytes.
    pub stderr: Vec<u8>,
    /// Whether output was omitted or complete pipe drainage timed out.
    pub truncated: bool,
    /// Whether the execution deadline elapsed.
    pub timed_out: bool,
}

impl ScriptOutput {
    /// Construct a completed output value.
    #[must_use]
    pub const fn completed(exit_code: Option<i32>, stdout: Vec<u8>, stderr: Vec<u8>) -> Self {
        Self {
            exit_code,
            stdout,
            stderr,
            truncated: false,
            timed_out: false,
        }
    }

    /// Enforce a deterministic combined cap, retaining standard output first.
    #[must_use]
    pub fn bounded(mut self, max_output_bytes: usize) -> Self {
        let original_len = self.stdout.len().saturating_add(self.stderr.len());
        if self.stdout.len() > max_output_bytes {
            self.stdout.truncate(max_output_bytes);
            self.stderr.clear();
        } else {
            let remaining = max_output_bytes.saturating_sub(self.stdout.len());
            self.stderr.truncate(remaining);
        }
        self.truncated = self.truncated || original_len > max_output_bytes;
        self
    }
}

/// Object-safe asynchronous script execution boundary.
#[async_trait]
pub trait ScriptRunner: Send + Sync {
    /// Invoke one argv exactly once.
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput>;
}

/// Keep `CLOEXEC` set throughout materialization, sealing, and verification.
/// Clear it only under this lock immediately before spawning to minimize the
/// inheritance window. Unrelated `Command::spawn` calls outside this harness
/// are not serialized here, but can only inherit an already-sealed,
/// kernel-immutable descriptor, never an unsealed one.
#[cfg(target_os = "linux")]
static SCRIPT_SPAWN_LOCK: Mutex<()> = Mutex::new(());

/// Linux process-group runner with concurrent bounded pipe drains.
///
/// The child starts in a dedicated process group. Normal exit, timeout,
/// cancellation, and spawn errors release all owned resources, with best-effort
/// descendant containment as described at the module level.
#[derive(Debug, Clone, Copy, Default)]
pub struct TokioScriptRunner;

impl TokioScriptRunner {
    /// Construct a process-group-contained runner.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl ScriptRunner for TokioScriptRunner {
    async fn run(&self, mut invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        if !cfg!(target_os = "linux") {
            return Err(HermesError::Security(
                "process-group-contained approved execution is supported only on Linux".to_owned(),
            ));
        }
        validate_invocation(&invocation)?;
        let (program, arguments) = invocation.argv.split_first().ok_or_else(|| {
            HermesError::Validation("script invocation argv must not be empty".to_owned())
        })?;
        let mut command = Command::new(program);
        command
            .args(arguments)
            .current_dir(&invocation.cwd)
            .env_clear()
            .envs(
                invocation
                    .env_allowlist
                    .iter()
                    .map(|(key, value)| (key, value)),
            )
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);
        #[cfg(target_os = "linux")]
        let spawn_guard = SCRIPT_SPAWN_LOCK.lock().map_err(|_| {
            HermesError::Security("approved script spawn boundary is unavailable".to_owned())
        })?;
        #[cfg(target_os = "linux")]
        if let Some(approved) = invocation.approved_script.as_ref() {
            approved.clear_cloexec_for_spawn().map_err(|error| {
                HermesError::Tool(format!(
                    "failed to prepare approved script descriptor: {error}"
                ))
            })?;
        }
        let spawned = command.spawn();
        #[cfg(target_os = "linux")]
        {
            drop(invocation.approved_script.take());
            drop(spawn_guard);
        }
        let mut child = spawned.map_err(|error| {
            HermesError::Tool(format!("failed to start approved script: {error}"))
        })?;
        let mut process_group = ProcessGroupGuard::new(child.id());
        let stdout = child.stdout.take().ok_or_else(|| {
            HermesError::Tool("approved script standard output pipe was unavailable".to_owned())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            HermesError::Tool("approved script standard error pipe was unavailable".to_owned())
        })?;
        let capture = Arc::new(AsyncMutex::new(OutputCapture::new(
            invocation.max_output_bytes,
        )));
        let mut stdout_task =
            tokio::spawn(drain_pipe(stdout, PipeKind::Stdout, Arc::clone(&capture)));
        let mut stderr_task =
            tokio::spawn(drain_pipe(stderr, PipeKind::Stderr, Arc::clone(&capture)));
        let mut reader_cleanup = ReaderCleanup::new(&stdout_task, &stderr_task);

        let (status, timed_out) = match tokio::time::timeout(invocation.timeout, child.wait()).await
        {
            Ok(Ok(status)) => {
                process_group.kill_group();
                (Some(status), false)
            }
            Ok(Err(error)) => {
                terminate_and_reap(&mut child, &mut process_group).await;
                return Err(error.into());
            }
            Err(_) => {
                let status = terminate_and_reap(&mut child, &mut process_group).await;
                (status, true)
            }
        };

        drain_readers(&mut stdout_task, &mut stderr_task, &capture).await?;
        reader_cleanup.disarm();
        let output = capture.lock().await.finish(status, timed_out);
        Ok(output)
    }
}

#[derive(Debug)]
struct ProcessGroupGuard {
    pgid: Option<u32>,
}

impl ProcessGroupGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    fn kill_group(&mut self) {
        if let Some(pgid) = self.pgid {
            kill_exec_process_group(pgid);
            self.pgid = None;
        }
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill_group();
    }
}

#[cfg(unix)]
fn kill_exec_process_group(group_id: u32) {
    use rustix::process::{Pid, Signal, kill_process_group};

    if group_id <= 1 {
        return;
    }
    let Some(pid) = i32::try_from(group_id).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != rustix::io::Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal approved script process group");
    }
}

#[cfg(not(unix))]
fn kill_exec_process_group(_group_id: u32) {}

#[derive(Debug, Clone, Copy)]
enum PipeKind {
    Stdout,
    Stderr,
}

fn validate_invocation(invocation: &ScriptInvocation) -> HermesResult<()> {
    let Some(program) = invocation.argv.first() else {
        return Err(HermesError::Validation(
            "script invocation argv must not be empty".to_owned(),
        ));
    };
    if program.is_empty() || invocation.argv.len() > 1024 {
        return Err(HermesError::Validation(
            "script invocation has an empty program or too many arguments".to_owned(),
        ));
    }
    let argument_bytes = invocation.argv.iter().try_fold(0_usize, |total, argument| {
        let total = total.saturating_add(argument.len());
        (total <= MAX_EXEC_ARGUMENT_BYTES).then_some(total)
    });
    if argument_bytes.is_none() {
        return Err(HermesError::Validation(format!(
            "script argv exceeds {MAX_EXEC_ARGUMENT_BYTES} bytes"
        )));
    }
    if !invocation.cwd.is_absolute() {
        return Err(HermesError::Validation(
            "script working directory must be absolute".to_owned(),
        ));
    }
    if invocation.timeout.is_zero() || invocation.timeout > MAX_EXEC_TIMEOUT {
        return Err(HermesError::Validation(format!(
            "script timeout must be nonzero and at most {} seconds",
            MAX_EXEC_TIMEOUT.as_secs()
        )));
    }
    if invocation.max_output_bytes == 0 || invocation.max_output_bytes > MAX_EXEC_OUTPUT_BYTES {
        return Err(HermesError::Validation(format!(
            "script output cap must be between 1 and {MAX_EXEC_OUTPUT_BYTES} bytes"
        )));
    }
    if invocation.env_allowlist.len() > MAX_EXEC_ENVIRONMENT_ENTRIES {
        return Err(HermesError::Validation(format!(
            "script environment exceeds {MAX_EXEC_ENVIRONMENT_ENTRIES} entries"
        )));
    }
    let mut seen = BTreeSet::new();
    let mut environment_bytes = 0_usize;
    for (key, value) in &invocation.env_allowlist {
        let key_text = key.to_str().ok_or_else(|| {
            HermesError::Validation("script environment keys must be UTF-8".to_owned())
        })?;
        let value_text = value.to_str().ok_or_else(|| {
            HermesError::Validation("script environment values must be UTF-8".to_owned())
        })?;
        if key_text.len() > MAX_EXEC_ENV_KEY_BYTES || value_text.len() > MAX_EXEC_ENV_VALUE_BYTES {
            return Err(HermesError::Validation(format!(
                "script environment entries are limited to {MAX_EXEC_ENV_KEY_BYTES} key bytes and {MAX_EXEC_ENV_VALUE_BYTES} value bytes"
            )));
        }
        environment_bytes = environment_bytes
            .saturating_add(key_text.len())
            .saturating_add(value_text.len());
        if environment_bytes > MAX_EXEC_ENV_BYTES {
            return Err(HermesError::Validation(format!(
                "script environment exceeds {MAX_EXEC_ENV_BYTES} total bytes"
            )));
        }
        validate_env_entry(key_text, value_text).map_err(HermesError::Security)?;
        if is_dangerous_env_key(key_text) {
            return Err(HermesError::Security(format!(
                "script environment variable '{key_text}' is forbidden"
            )));
        }
        if !seen.insert(key) {
            return Err(HermesError::Validation(format!(
                "script environment variable '{key_text}' is duplicated"
            )));
        }
    }
    Ok(())
}

#[derive(Debug)]
struct OutputCapture {
    limit: usize,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    truncated: bool,
}

impl OutputCapture {
    const fn new(limit: usize) -> Self {
        Self {
            limit,
            stdout: Vec::new(),
            stderr: Vec::new(),
            truncated: false,
        }
    }

    fn push(&mut self, kind: PipeKind, bytes: &[u8]) -> bool {
        let retained = self.stdout.len().saturating_add(self.stderr.len());
        let remaining = self.limit.saturating_sub(retained);
        let count = remaining.min(bytes.len());
        match kind {
            PipeKind::Stdout => self.stdout.extend_from_slice(&bytes[..count]),
            PipeKind::Stderr => self.stderr.extend_from_slice(&bytes[..count]),
        }
        if count != bytes.len() {
            self.truncated = true;
        }
        retained.saturating_add(count) < self.limit
    }

    fn finish(&mut self, status: Option<ExitStatus>, timed_out: bool) -> ScriptOutput {
        ScriptOutput {
            exit_code: status.and_then(|status| status.code()),
            stdout: std::mem::take(&mut self.stdout),
            stderr: std::mem::take(&mut self.stderr),
            truncated: self.truncated,
            timed_out,
        }
    }
}

async fn drain_pipe<R>(
    mut pipe: R,
    kind: PipeKind,
    capture: Arc<AsyncMutex<OutputCapture>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin,
{
    let mut chunk = [0_u8; PIPE_CHUNK_BYTES];
    let mut saturated = false;
    let mut skipped = false;
    loop {
        let count = pipe.read(&mut chunk).await?;
        if count == 0 {
            if skipped {
                capture.lock().await.truncated = true;
            }
            return Ok(());
        }
        if saturated {
            skipped = true;
        } else {
            saturated = !capture.lock().await.push(kind, &chunk[..count]);
        }
    }
}

struct ReaderCleanup {
    abort: [AbortHandle; 2],
    armed: bool,
}

impl ReaderCleanup {
    fn new(
        stdout: &JoinHandle<std::io::Result<()>>,
        stderr: &JoinHandle<std::io::Result<()>>,
    ) -> Self {
        Self {
            abort: [stdout.abort_handle(), stderr.abort_handle()],
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ReaderCleanup {
    fn drop(&mut self) {
        if self.armed {
            for handle in &self.abort {
                handle.abort();
            }
        }
    }
}

async fn terminate_and_reap(
    child: &mut Child,
    process_group: &mut ProcessGroupGuard,
) -> Option<ExitStatus> {
    process_group.kill_group();
    if child.id().is_some() {
        let _ = child.start_kill();
    }
    match tokio::time::timeout(CHILD_REAP_GRACE, child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(_)) | Err(_) => None,
    }
}

async fn drain_readers(
    stdout: &mut JoinHandle<std::io::Result<()>>,
    stderr: &mut JoinHandle<std::io::Result<()>>,
    capture: &AsyncMutex<OutputCapture>,
) -> HermesResult<()> {
    if let Ok((stdout_result, stderr_result)) = tokio::time::timeout(PIPE_DRAIN_GRACE, async {
        tokio::join!(&mut *stdout, &mut *stderr)
    })
    .await
    {
        stdout_result
            .map_err(|error| HermesError::Tool(format!("output reader failed: {error}")))??;
        stderr_result
            .map_err(|error| HermesError::Tool(format!("error reader failed: {error}")))??;
    } else {
        stdout.abort();
        stderr.abort();
        capture.lock().await.truncated = true;
    }
    Ok(())
}

/// Approval-gated browser script tool.
pub struct BrowserExecTool {
    runner: Arc<dyn ScriptRunner>,
    approvals: Arc<ExecApprovalGate>,
}

impl BrowserExecTool {
    /// Construct the tool with explicit execution and approval boundaries.
    #[must_use]
    pub fn new(runner: Arc<dyn ScriptRunner>, approvals: impl Into<Arc<ExecApprovalGate>>) -> Self {
        Self {
            runner,
            approvals: approvals.into(),
        }
    }

    /// Construct the tool with the process-group-contained Tokio runner.
    #[must_use]
    pub fn with_tokio_runner(approvals: impl Into<Arc<ExecApprovalGate>>) -> Self {
        Self::new(Arc::new(TokioScriptRunner::new()), approvals)
    }

    /// Return the shared approval gate used to issue bound grants.
    #[must_use]
    pub const fn approvals(&self) -> &Arc<ExecApprovalGate> {
        &self.approvals
    }
}

struct BrowserExecApproval {
    approvals: Arc<ExecApprovalGate>,
    request: ExecApprovalRequest,
    script: Arc<ResolvedExecScript>,
    issued: Mutex<Option<ExecApprovalGrant>>,
}

impl ApprovalGrantHandle for BrowserExecApproval {
    fn issue(&self) -> HermesResult<()> {
        let mut issued = self.issued.lock().map_err(|_| {
            HermesError::Security("prepared execution approval is unavailable".to_owned())
        })?;
        if issued.is_some() {
            return Err(HermesError::Conflict(
                "the prepared execution grant was already issued".to_owned(),
            ));
        }
        let grant = self
            .approvals
            .issue_with_script(self.request.clone(), Arc::clone(&self.script))?;
        *issued = Some(grant);
        Ok(())
    }
}

#[allow(clippy::unnecessary_literal_bound)]
#[async_trait]
impl Tool for BrowserExecTool {
    fn name(&self) -> &str {
        "browser_exec"
    }

    fn description(&self) -> &str {
        "Rust direct-script harness: run one approved workspace `script` (not Python `code=...`) with bounded output and no shell interpretation."
    }

    fn toolset(&self) -> &str {
        "browser"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "script": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Workspace-confined executable script."
                },
                "script_args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 1023,
                    "description": "Literal argv entries following the script."
                },
                "cwd": {"type": "string", "description": "Workspace-confined working directory."},
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EXEC_TIMEOUT.as_secs(),
                    "default": DEFAULT_EXEC_TIMEOUT.as_secs()
                },
                "env": {
                    "type": "object",
                    "propertyNames": {"type": "string", "maxLength": MAX_EXEC_ENV_KEY_BYTES},
                    "additionalProperties": {
                        "type": "string",
                        "maxLength": MAX_EXEC_ENV_VALUE_BYTES
                    },
                    "maxProperties": MAX_EXEC_ENVIRONMENT_ENTRIES,
                    "description": "Complete explicit child environment after clearing inherited values."
                },
                "max_output_bytes": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EXEC_OUTPUT_BYTES,
                    "default": MAX_EXEC_OUTPUT_BYTES
                }
            },
            "required": ["script"],
            "additionalProperties": false
        })
    }

    fn prepare_approval(
        &self,
        args: &Value,
        ctx: &ToolContext,
    ) -> HermesResult<Option<PreparedApproval>> {
        validate_exec_args(args)?;
        let call_id = authoritative_call_id(ctx)?;
        let script_path = required_exec_string(args, "script")?;
        let script = Arc::new(resolve_and_read_script(
            &ctx.path_policy,
            Path::new(script_path),
        )?);
        let prepared_invocation = prepare_exec_invocation(args, ctx, script.sha256())?;
        let env_keys: Vec<_> = prepared_invocation
            .environment
            .iter()
            .map(|(key, _)| key.to_string_lossy().into_owned())
            .collect();
        let request = ExecApprovalRequest::new(
            ctx.session_id.as_str(),
            ctx.path_policy.root(),
            script.sha256(),
            &prepared_invocation.invocation_sha256,
            call_id,
        );
        let summary_fields = Map::from_iter([
            ("call_id".to_owned(), json!(call_id)),
            ("script_path".to_owned(), json!(script.path())),
            ("script_sha256".to_owned(), json!(script.sha256())),
            ("script_size_bytes".to_owned(), json!(script.size_bytes())),
            ("cwd".to_owned(), json!(prepared_invocation.cwd)),
            (
                "script_args".to_owned(),
                json!(prepared_invocation.script_args),
            ),
            ("env_keys".to_owned(), json!(env_keys)),
            (
                "timeout_secs".to_owned(),
                json!(prepared_invocation.timeout_secs),
            ),
            (
                "max_output_bytes".to_owned(),
                json!(prepared_invocation.max_output_bytes),
            ),
            (
                "invocation_sha256".to_owned(),
                json!(prepared_invocation.invocation_sha256),
            ),
        ]);
        Ok(Some(PreparedApproval {
            summary_fields,
            grant: Box::new(BrowserExecApproval {
                approvals: Arc::clone(&self.approvals),
                request,
                script,
                issued: Mutex::new(None),
            }),
        }))
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        validate_exec_args(&args)?;
        let call_id = authoritative_call_id(ctx)?;
        let grant = self.approvals.consume_script(
            ctx.session_id.as_str(),
            ctx.path_policy.root(),
            call_id,
        )?;
        let script = grant.script().ok_or_else(|| {
            HermesError::Security("approved execution grant has no script snapshot".to_owned())
        })?;
        let script_sha256 = script.sha256().to_owned();
        if hex::encode(Sha256::digest(script.bytes())) != grant.request().script_sha256 {
            return Err(HermesError::Security(
                "approved script snapshot no longer matches the grant".to_owned(),
            ));
        }
        let prepared_invocation = prepare_exec_invocation(&args, ctx, &script_sha256)?;
        if prepared_invocation.invocation_sha256 != grant.request().invocation_sha256 {
            return Err(HermesError::Security(
                "browser_exec invocation does not match its approved argument digest".to_owned(),
            ));
        }
        let materialized = materialize_approved_script(script)?;
        let command_cwd = prepared_invocation.working_dir.command_path()?;
        if !command_cwd.starts_with("/proc/self/fd") {
            return Err(HermesError::Security(
                "approved execution working directory is not descriptor-pinned".to_owned(),
            ));
        }
        let mut command = Vec::with_capacity(1 + prepared_invocation.script_args.len());
        command.push(materialized.path().as_os_str().to_owned());
        command.extend(
            prepared_invocation
                .script_args
                .into_iter()
                .map(OsString::from),
        );
        let mut invocation = ScriptInvocation::new(command, command_cwd);
        invocation.timeout = Duration::from_secs(prepared_invocation.timeout_secs);
        invocation.max_output_bytes = prepared_invocation.max_output_bytes;
        invocation.env_allowlist = prepared_invocation.environment;
        invocation = invocation.with_approved_script(materialized);
        let output_cap = invocation.max_output_bytes;
        let output = self.runner.run(invocation).await?.bounded(output_cap);

        let metadata = VaultPreviewRedactor::new().redact_json_with_scope(
            &json!({
                "call_id": call_id,
                "script_sha256": script_sha256,
                "exit_code": output.exit_code,
                "stdout": String::from_utf8_lossy(&output.stdout),
                "stderr": String::from_utf8_lossy(&output.stderr),
                "stdout_bytes": output.stdout.len(),
                "stderr_bytes": output.stderr.len(),
                "combined_output_bytes": output.stdout.len().saturating_add(output.stderr.len()),
                "truncated": output.truncated,
                "timed_out": output.timed_out,
            }),
            &ctx.secrets,
        );
        let is_error = output.timed_out || output.exit_code != Some(0);
        Ok(ToolResult {
            output: metadata.to_string(),
            is_error,
            metadata,
        })
    }
}

fn authoritative_call_id(ctx: &ToolContext) -> HermesResult<&str> {
    ctx.call_id
        .as_deref()
        .filter(|call_id| !call_id.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Security(
                "browser_exec requires a nonblank authoritative upstream call ID".to_owned(),
            )
        })
}

fn validate_exec_args(args: &Value) -> HermesResult<()> {
    const ALLOWED: &[&str] = &[
        "script",
        "script_args",
        "cwd",
        "timeout_secs",
        "env",
        "max_output_bytes",
    ];
    let fields = exec_object(args)?;
    if fields.contains_key("code") {
        return Err(HermesError::Validation(
            "unknown browser_exec argument 'code' (Rust harness accepts 'script' paths, not inline Python code)".to_owned(),
        ));
    }
    if let Some(field) = fields
        .keys()
        .find(|field| !ALLOWED.contains(&field.as_str()))
    {
        return Err(HermesError::Validation(format!(
            "unknown browser_exec argument '{field}'"
        )));
    }
    required_exec_string(args, "script")?;
    if fields.contains_key("script_args") {
        exec_script_args(args)?;
    }
    if fields.contains_key("timeout_secs") {
        exec_timeout_secs(args)?;
    }
    if fields.contains_key("max_output_bytes") {
        exec_output_cap(args)?;
    }
    if fields.contains_key("env") {
        exec_environment(args)?;
    }
    if let Some(cwd) = optional_exec_string(args, "cwd")?
        && cwd.chars().any(char::is_control)
    {
        return Err(HermesError::Validation(
            "browser_exec cwd contains a control character".to_owned(),
        ));
    }
    Ok(())
}

fn exec_object(args: &Value) -> HermesResult<&Map<String, Value>> {
    args.as_object().ok_or_else(|| {
        HermesError::Validation("browser_exec arguments must be a JSON object".to_owned())
    })
}

fn required_exec_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            HermesError::Validation(format!("browser_exec '{key}' must be a nonempty string"))
        })
}

fn optional_exec_string<'a>(args: &'a Value, key: &str) -> HermesResult<Option<&'a str>> {
    match args.get(key) {
        None => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value)),
        Some(_) => Err(HermesError::Validation(format!(
            "browser_exec '{key}' must be a nonempty string"
        ))),
    }
}

fn exec_script_args(args: &Value) -> HermesResult<Vec<String>> {
    let Some(value) = args.get("script_args") else {
        return Ok(Vec::new());
    };
    let values = value.as_array().ok_or_else(|| {
        HermesError::Validation("browser_exec 'script_args' must be an array".to_owned())
    })?;
    if values.len() > 1023 {
        return Err(HermesError::Validation(
            "browser_exec has too many script arguments".to_owned(),
        ));
    }
    let mut result = Vec::with_capacity(values.len());
    let mut total_bytes = 0_usize;
    for value in values {
        let argument = value.as_str().ok_or_else(|| {
            HermesError::Validation("browser_exec script arguments must all be strings".to_owned())
        })?;
        if argument.contains('\0') {
            return Err(HermesError::Validation(
                "browser_exec script arguments must not contain NUL".to_owned(),
            ));
        }
        total_bytes = total_bytes.saturating_add(argument.len());
        if total_bytes > MAX_EXEC_ARGUMENT_BYTES {
            return Err(HermesError::Validation(format!(
                "browser_exec script arguments exceed {MAX_EXEC_ARGUMENT_BYTES} bytes"
            )));
        }
        result.push(argument.to_owned());
    }
    Ok(result)
}

fn exec_timeout_secs(args: &Value) -> HermesResult<u64> {
    match args.get("timeout_secs") {
        None => Ok(DEFAULT_EXEC_TIMEOUT.as_secs()),
        Some(Value::Number(value)) => {
            let seconds = value
                .as_u64()
                .filter(|seconds| *seconds > 0 && *seconds <= MAX_EXEC_TIMEOUT.as_secs());
            seconds.ok_or_else(|| {
                HermesError::Validation(format!(
                    "browser_exec timeout must be between 1 and {} seconds",
                    MAX_EXEC_TIMEOUT.as_secs()
                ))
            })
        }
        Some(_) => Err(HermesError::Validation(
            "browser_exec timeout must be an integer".to_owned(),
        )),
    }
}

fn exec_output_cap(args: &Value) -> HermesResult<usize> {
    match args.get("max_output_bytes") {
        None => Ok(MAX_EXEC_OUTPUT_BYTES),
        Some(Value::Number(value)) => {
            let cap = value
                .as_u64()
                .and_then(|value| usize::try_from(value).ok())
                .filter(|cap| *cap > 0 && *cap <= MAX_EXEC_OUTPUT_BYTES);
            cap.ok_or_else(|| {
                HermesError::Validation(format!(
                    "browser_exec output cap must be between 1 and {MAX_EXEC_OUTPUT_BYTES} bytes"
                ))
            })
        }
        Some(_) => Err(HermesError::Validation(
            "browser_exec output cap must be an integer".to_owned(),
        )),
    }
}

fn exec_environment(args: &Value) -> HermesResult<Vec<(OsString, OsString)>> {
    let Some(value) = args.get("env") else {
        return Ok(Vec::new());
    };
    let values = value.as_object().ok_or_else(|| {
        HermesError::Validation("browser_exec 'env' must be an object".to_owned())
    })?;
    if values.len() > MAX_EXEC_ENVIRONMENT_ENTRIES {
        return Err(HermesError::Validation(format!(
            "browser_exec environment exceeds {MAX_EXEC_ENVIRONMENT_ENTRIES} entries"
        )));
    }
    let mut environment = BTreeMap::new();
    for (key, value) in values {
        let value = value.as_str().ok_or_else(|| {
            HermesError::Validation(
                "browser_exec environment values must all be strings".to_owned(),
            )
        })?;
        environment.insert(OsString::from(key), OsString::from(value));
    }
    let mut probe = ScriptInvocation::new(vec![OsString::from("probe")], PathBuf::from("/"));
    probe.env_allowlist = environment.into_iter().collect();
    validate_invocation(&probe)?;
    Ok(probe.env_allowlist)
}

/// Deterministic test runner which records invocations and never retries.
#[cfg(test)]
#[derive(Debug)]
pub struct MockScriptRunner {
    result: Mutex<MockScriptResult>,
    calls: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
#[derive(Debug, Clone)]
enum MockScriptResult {
    Output(ScriptOutput),
    Cancelled,
}

#[cfg(test)]
impl MockScriptRunner {
    /// Return a clone of `output`, bounded by each invocation.
    pub fn new(output: ScriptOutput) -> Self {
        Self {
            result: Mutex::new(MockScriptResult::Output(output)),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Return a cancellation error without spawning or retrying.
    pub fn cancelled() -> Self {
        Self {
            result: Mutex::new(MockScriptResult::Cancelled),
            calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Return the number of invocation attempts.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

#[cfg(test)]
#[async_trait]
impl ScriptRunner for MockScriptRunner {
    async fn run(&self, invocation: ScriptInvocation) -> HermesResult<ScriptOutput> {
        validate_invocation(&invocation)?;
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let result = self.result.lock().map_err(|_| {
            HermesError::Tool("deterministic runner state is unavailable".to_owned())
        })?;
        match result.clone() {
            MockScriptResult::Output(output) => Ok(output.bounded(invocation.max_output_bytes)),
            MockScriptResult::Cancelled => Err(HermesError::Cancelled(
                "deterministic script invocation cancelled".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn request(root: &Path, call_id: &str) -> ExecApprovalRequest {
        ExecApprovalRequest::new(
            "session",
            std::fs::canonicalize(root).unwrap(),
            "00".repeat(32),
            "11".repeat(32),
            call_id,
        )
    }

    #[test]
    fn mock_output_uses_the_combined_cap_once() {
        let runner = MockScriptRunner::new(ScriptOutput::completed(
            Some(0),
            vec![b'o'; MAX_EXEC_OUTPUT_BYTES],
            vec![b'e'; 128],
        ));
        let invocation = ScriptInvocation::new(vec![OsString::from("program")], PathBuf::from("/"));
        let output = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap()
            .block_on(runner.run(invocation))
            .unwrap();
        assert_eq!(output.stdout.len(), MAX_EXEC_OUTPUT_BYTES);
        assert_eq!(output.stderr, [] as [u8; 0]);
        assert!(output.truncated);
        assert_eq!(runner.calls(), 1);
    }

    #[test]
    fn output_capture_push_reports_saturation_and_preserves_truncation() {
        let mut capture = OutputCapture::new(8);
        assert!(capture.push(PipeKind::Stdout, b"12345"));
        assert!(!capture.truncated);
        assert!(!capture.push(PipeKind::Stdout, b"678"));
        assert!(!capture.truncated);
        assert_eq!(capture.stdout, b"12345678".to_vec());
        assert!(!capture.push(PipeKind::Stderr, b"9"));
        assert!(capture.truncated);
        assert_eq!(capture.stderr, Vec::<u8>::new());

        let mut capture = OutputCapture::new(4);
        assert!(!capture.push(PipeKind::Stdout, b"abcdef"));
        assert!(capture.truncated);
        assert_eq!(capture.stdout, b"abcd".to_vec());
    }

    #[test]
    fn grant_drop_revokes_and_ttl_expires() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let dropped = request(directory.path(), "dropped");
        let grant = store.issue(dropped.clone()).unwrap();
        drop(grant);
        assert!(store.consume(&dropped).is_err());
        assert!(store.issue(dropped).is_err());

        let store = ExecGrantStore::default();
        let expiring = request(directory.path(), "expiring");
        let _grant = store.issue(expiring.clone()).unwrap();
        {
            let mut inner = store.inner.lock().unwrap();
            let entry = inner.grants.get_mut(&expiring).unwrap();
            entry.issued_at = Instant::now()
                .checked_sub(DEFAULT_GRANT_TTL.saturating_add(Duration::from_secs(1)))
                .unwrap();
        }
        assert!(matches!(
            store.consume(&expiring),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn grant_capacity_is_bounded() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let mut grants = Vec::new();
        for index in 0..MAX_OUTSTANDING_GRANTS {
            grants.push(
                store
                    .issue(request(directory.path(), &format!("call-{index}")))
                    .unwrap(),
            );
        }
        assert!(store.issue(request(directory.path(), "overflow")).is_err());
        drop(grants);
    }

    #[test]
    fn consumed_grants_are_closed_against_reissue_and_reconsumption() {
        let directory = tempfile::tempdir().unwrap();
        let store = ExecGrantStore::default();
        let request = request(directory.path(), "call-consumed");
        let issued = store.issue(request.clone()).unwrap();
        let consumed = store.consume(&request).unwrap();
        assert_eq!(consumed.request(), &request);

        // The consumed invocation is closed: it can be neither re-issued nor
        // consumed a second time.
        let error = store.issue(request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(store.consume(&request).is_err());
        drop(issued);
        drop(consumed);
    }

    #[test]
    fn consumed_script_grants_are_closed_against_reissue_and_reconsumption() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), b"approved").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = Arc::new(resolve_and_read_script(&policy, Path::new("run.sh")).unwrap());
        let store = ExecGrantStore::default();
        let request = ExecApprovalRequest::new(
            "session",
            std::fs::canonicalize(directory.path()).unwrap(),
            script.sha256(),
            "33".repeat(32),
            "call-script-closed",
        );
        let issued = store
            .issue_with_script(request.clone(), Arc::clone(&script))
            .unwrap();
        let root = directory.path().canonicalize().unwrap();
        let consumed = store
            .consume_script("session", &root, "call-script-closed")
            .unwrap();
        assert!(consumed.script().is_some());

        let error = store.issue(request.clone()).unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(
            store
                .consume_script("session", &root, "call-script-closed")
                .is_err()
        );
        drop(issued);
        drop(consumed);
    }

    #[test]
    fn exec_tab_ownership_serializes_without_the_live_registry() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut ownership = ExecTabOwnership::with_registry("owner-x", registry).unwrap();
        ownership.record_created("target-1").unwrap();
        ownership.set_current("target-1");
        let value = serde_json::to_value(&ownership).unwrap();
        let rendered = value.to_string();
        assert!(rendered.contains("owner-x"), "{rendered}");
        assert!(rendered.contains("target-1"), "{rendered}");
        assert!(!rendered.contains("registry"), "{rendered}");
        assert_eq!(value["current"], "target-1");
    }

    #[test]
    fn exec_tab_ownership_claims_are_shared_through_one_registry() {
        let registry = Arc::new(TabOwnershipRegistry::default());
        let mut first = ExecTabOwnership::with_registry("owner-a", Arc::clone(&registry)).unwrap();
        let mut second = ExecTabOwnership::with_registry("owner-b", Arc::clone(&registry)).unwrap();
        first.record_created("shared-target").unwrap();
        let error = second.record_created("shared-target").unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");

        // Releasing through one owner makes the target claimable by the other.
        assert!(first.remove_created("shared-target"));
        second.record_created("shared-target").unwrap();
    }

    #[tokio::test]
    async fn wait_timeout_cancellation_and_channel_close_deny_late_issue() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();

        let timeout_request = request(directory.path(), "timeout");
        let (_sender, receiver) = watch::channel(false);
        let error = gate
            .wait_and_consume(
                &timeout_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_millis(5),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)));
        assert!(gate.store().issue(timeout_request).is_err());

        let cancel_request = request(directory.path(), "cancel");
        let (sender, receiver) = watch::channel(false);
        sender.send(true).unwrap();
        let error = gate
            .wait_and_consume(
                &cancel_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(gate.store().issue(cancel_request).is_err());

        let closed_request = request(directory.path(), "closed");
        let (sender, receiver) = watch::channel(false);
        drop(sender);
        let error = gate
            .wait_and_consume(
                &closed_request,
                std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)));
        assert!(gate.store().issue(closed_request).is_err());
    }

    #[tokio::test]
    async fn aborted_waiter_revokes_and_rejects_late_issue() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();
        let waiter_request = request(directory.path(), "aborted");
        let waiting_gate = gate.clone();
        let waiting_request = waiter_request.clone();
        let (_sender, receiver) = watch::channel(false);
        let task = tokio::spawn(async move {
            waiting_gate
                .wait_and_consume(
                    &waiting_request,
                    std::future::pending::<HermesResult<ExecApprovalGrant>>(),
                    Duration::from_secs(60),
                    &receiver,
                )
                .await
        });
        tokio::task::yield_now().await;
        task.abort();
        let _ = task.await;
        assert!(gate.store().issue(waiter_request).is_err());
    }

    #[tokio::test]
    async fn wait_rejects_mismatch_and_consumes_exact_grant_once() {
        let directory = tempfile::tempdir().unwrap();
        let gate = ExecApprovalGate::default();
        let expected = request(directory.path(), "expected");
        let mismatched = request(directory.path(), "mismatched");
        let wrong_grant = gate.store().issue(mismatched).unwrap();
        let (_sender, receiver) = watch::channel(false);
        let error = gate
            .wait_and_consume(
                &expected,
                async move { Ok(wrong_grant) },
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));

        let gate = ExecApprovalGate::default();
        let exact = request(directory.path(), "exact");
        let grant = gate.store().issue(exact.clone()).unwrap();
        let consumed = gate
            .wait_and_consume(
                &exact,
                async move { Ok(grant) },
                Duration::from_secs(1),
                &receiver,
            )
            .await
            .unwrap();
        assert_eq!(consumed.request(), &exact);
        assert!(gate.store().consume(&exact).is_err());
    }
}

#[cfg(all(test, target_os = "linux"))]
#[allow(clippy::unwrap_used)]
mod memfd_tests {
    use super::*;

    #[test]
    fn materialized_memfd_keeps_cloexec_until_spawn() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("run.sh"), b"approved").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let script = resolve_and_read_script(&policy, Path::new("run.sh")).unwrap();
        let materialized = materialize_approved_script(&script).unwrap();
        assert!(
            rustix::io::fcntl_getfd(materialized.descriptor.as_ref())
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC)
        );

        materialized.clear_cloexec_for_spawn().unwrap();
        assert!(
            !rustix::io::fcntl_getfd(materialized.descriptor.as_ref())
                .unwrap()
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
    }

    #[test]
    fn seal_and_verify_memfd_rejects_pre_seal_tamper() {
        use rustix::fs::{MemfdFlags, memfd_create};

        let descriptor = memfd_create(
            c"hermes-browser-exec-test",
            MemfdFlags::ALLOW_SEALING | MemfdFlags::CLOEXEC,
        )
        .unwrap();
        let mut file = std::fs::File::from(descriptor);
        let expected_bytes = b"approved bytes";
        let expected_sha256 = hex::encode(Sha256::digest(expected_bytes));
        file.write_all(expected_bytes).unwrap();
        let mut tamper = file.try_clone().unwrap();
        tamper.seek(SeekFrom::Start(0)).unwrap();
        tamper.write_all(b"tampered bytes").unwrap();
        assert!(matches!(
            seal_and_verify_memfd(file, expected_bytes, &expected_sha256),
            Err(HermesError::Security(_))
        ));
    }
}
