//! Background process registry with bounded output and completion broadcasts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{
    Arc, Mutex as StdMutex, RwLock as StdRwLock, RwLockWriteGuard as StdRwLockWriteGuard,
};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, SecretScope};
use time::OffsetDateTime;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, Notify, RwLock, broadcast};

use crate::bounded::try_build_clean_env;
use crate::local::{
    ChildCleanupGuard, DEFAULT_MAX_OUTPUT_BYTES, MAX_TIMEOUT_SECS, OutputStream, RedactScopes,
    RedactingStream, SharedOutput, char_preview, duration_millis, resolve_spawn_cwd,
    trim_trailing_incomplete_utf8,
};
use crate::process_group::{kill_optional_process_group, wait_and_cleanup_group};
use crate::types::{
    BackgroundProcessInfo, ExecRequest, PinnedCwd, ProcessCompletionEvent, ProcessState,
    TerminalErr,
};

/// Default background process deadline in seconds (1 hour) when omitted.
pub const DEFAULT_BG_TIMEOUT_SECS: u64 = 3_600;

/// Grace period used to drain background output readers after process exit.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Maximum time spent reaping a background child after process-group termination.
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Default broadcast capacity for completion events.
const DEFAULT_BROADCAST_CAPACITY: usize = 128;

/// Maximum number of completed process records retained in registry history.
const MAX_RETAINED_FINISHED: usize = 128;

/// Maximum running processes across every session in one registry.
pub const MAX_CONCURRENT_RUNNING: usize = 16;

/// Maximum running processes owned by one session.
pub const MAX_CONCURRENT_RUNNING_PER_SESSION: usize = 4;

/// Maximum bytes accepted by one background stdin write.
pub const MAX_STDIN_WRITE_BYTES: usize = 64 * 1024;

/// Maximum time spent acquiring stdin and flushing one write to a background child.
const STDIN_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Minimum timeout accepted by [`BackgroundProcessRegistry::wait`] in milliseconds.
pub const MIN_WAIT_TIMEOUT_MS: u64 = 100;

/// Maximum timeout accepted by [`BackgroundProcessRegistry::wait`] in milliseconds.
pub const MAX_WAIT_TIMEOUT_MS: u64 = 30_000;

/// Maximum captured output retained per background process for polling and logs.
const CAPTURE_MAX_BYTES: usize = 64 * 1024;

/// Maximum bytes returned by one log slice.
const MAX_LOG_SLICE_BYTES: usize = 64 * 1024;

/// Owner used by the legacy unscoped API.
const LEGACY_SESSION_ID: &str = "";

/// Snapshot returned by [`BackgroundProcessRegistry::poll`].
#[derive(Debug, Clone)]
pub struct ProcessPoll {
    /// Process identifier.
    pub id: String,
    /// Current lifecycle state.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Redacted output captured since the previous poll.
    pub output: String,
    /// Number of bytes in `output`.
    pub output_bytes: usize,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether output was discarded or a partial line is still buffered.
    pub capture_truncated: bool,
}

/// Snapshot returned by [`BackgroundProcessRegistry::log`].
#[derive(Debug, Clone)]
pub struct ProcessLog {
    /// Process identifier.
    pub id: String,
    /// Current lifecycle state.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Redacted log slice.
    pub output: String,
    /// Byte offset applied to the redacted captured output.
    pub offset: usize,
    /// Requested byte limit before bounding.
    pub limit: usize,
    /// Offset to request next, when more captured output remains.
    pub next_offset: Option<usize>,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether the capture or returned slice was shortened.
    pub truncated: bool,
}

/// Snapshot returned by [`BackgroundProcessRegistry::wait`].
#[derive(Debug, Clone)]
pub struct ProcessWait {
    /// Process identifier.
    pub id: String,
    /// Lifecycle state at return time.
    pub state: ProcessState,
    /// Exit code when the process exited normally.
    pub exit_code: Option<i32>,
    /// Whether the wait deadline elapsed before the process finished.
    pub timed_out: bool,
    /// Redacted captured output, bounded to the per-process capture limit.
    pub output: String,
    /// Number of bytes in `output`.
    pub output_bytes: usize,
    /// Number of raw captured bytes retained for this process.
    pub captured_bytes: usize,
    /// Number of complete or partial lines in the retained capture.
    pub captured_lines: usize,
    /// Total raw bytes observed, including bytes discarded past the capture bound.
    pub total_bytes: u64,
    /// Whether output was discarded past the capture bound.
    pub capture_truncated: bool,
}

/// Result returned by [`BackgroundProcessRegistry::write`].
#[derive(Debug, Clone)]
pub struct ProcessWrite {
    /// Process identifier.
    pub id: String,
    /// Number of bytes accepted by the child's stdin pipe.
    pub bytes_written: usize,
    /// Whether the write closed stdin and delivered EOF.
    pub stdin_closed: bool,
}

/// Result returned by [`BackgroundProcessRegistry::close`].
#[derive(Debug, Clone)]
pub struct ProcessClose {
    /// Process identifier.
    pub id: String,
    /// State observed when the process was removed from the registry.
    pub state: ProcessState,
    /// Whether the process was still running and received a termination signal.
    pub was_running: bool,
    /// Whether a termination signal was newly delivered.
    pub killed: bool,
}

type CaptureMap = BTreeMap<String, Arc<StdMutex<JobCapture>>>;

/// Registry managing long-running background shell processes.
pub struct BackgroundProcessRegistry {
    /// Async source-of-truth snapshots maintained by monitor tasks.
    infos: Arc<RwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    /// Synchronous mirror backing the lock-free-in-async-context `list`/`get` API.
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    captures: Arc<StdMutex<CaptureMap>>,
    completions: broadcast::Sender<ProcessCompletionEvent>,
    default_cwd: PathBuf,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
    secrets: Option<Arc<SecretScope>>,
}

impl BackgroundProcessRegistry {
    /// Create a registry with a default working directory and output bound.
    pub fn new(default_cwd: impl Into<PathBuf>) -> Self {
        Self::with_limits(default_cwd, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a registry with an explicit default output bound.
    pub fn with_limits(default_cwd: impl Into<PathBuf>, default_max_output_bytes: usize) -> Self {
        let (completions, _receiver) = broadcast::channel(DEFAULT_BROADCAST_CAPACITY);
        Self {
            infos: Arc::new(RwLock::new(BTreeMap::new())),
            sync_snapshot: Arc::new(StdRwLock::new(BTreeMap::new())),
            controls: Arc::new(StdMutex::new(BTreeMap::new())),
            captures: Arc::new(StdMutex::new(BTreeMap::new())),
            completions,
            default_cwd: default_cwd.into(),
            default_timeout_secs: DEFAULT_BG_TIMEOUT_SECS,
            default_max_output_bytes,
            secrets: None,
        }
    }

    /// Configure the default and maximum deadline (in seconds) for background processes.
    #[must_use]
    pub fn with_timeout(mut self, default_timeout_secs: u64) -> Self {
        self.default_timeout_secs = default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        self
    }

    /// Attach a secret scope used to redact logs, snapshots, and completion events.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Return the default and maximum deadline in seconds for managed processes.
    #[must_use]
    pub const fn default_timeout_secs(&self) -> u64 {
        self.default_timeout_secs
    }

    /// Return the default and maximum combined output byte bound for managed processes.
    #[must_use]
    pub const fn default_max_output_bytes(&self) -> usize {
        self.default_max_output_bytes
    }

    /// Spawn an unscoped background process through the legacy API.
    pub fn spawn(&self, req: ExecRequest) -> HermesResult<String> {
        self.spawn_for_session(req, LEGACY_SESSION_ID)
    }

    /// Spawn a background shell process owned by `session_id` with stdin redirected to null.
    pub fn spawn_for_session(&self, req: ExecRequest, session_id: &str) -> HermesResult<String> {
        self.spawn_for_session_with_stdin(req, session_id, false)
    }

    /// Spawn a background shell process owned by `session_id`, optionally piping stdin.
    pub fn spawn_for_session_with_stdin(
        &self,
        req: ExecRequest,
        session_id: &str,
        pipe_stdin: bool,
    ) -> HermesResult<String> {
        let ExecRequest {
            command,
            cwd,
            timeout_secs,
            env,
            max_output_bytes,
            cwd_fd,
            secrets: request_secrets,
        } = req;
        if command.trim().is_empty() {
            return Err(TerminalErr::InvalidRequest(
                "background command must not be empty".to_owned(),
            )
            .into());
        }
        let cwd = cwd.unwrap_or_else(|| self.default_cwd.clone());
        if cwd_fd.is_none() && !cwd.is_dir() {
            return Err(TerminalErr::InvalidRequest(format!(
                "background working directory does not exist: {}",
                cwd.display()
            ))
            .into());
        }
        let runtime = tokio::runtime::Handle::try_current().map_err(|_| {
            TerminalErr::Backend(
                "background process spawning requires an active Tokio runtime".to_owned(),
            )
        })?;
        let max_timeout = self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
        let timeout_secs =
            timeout_secs.map_or(max_timeout, |requested| requested.clamp(1, max_timeout));
        let max_output_bytes = max_output_bytes
            .map_or(self.default_max_output_bytes, |requested| {
                requested.min(self.default_max_output_bytes)
            });
        let secrets = RedactScopes::new(request_secrets, self.secrets.clone());
        let redacted_command = secrets.redact(&command);
        let id = uuid::Uuid::new_v4().to_string();
        let started_at = OffsetDateTime::now_utc();
        let started = Instant::now();

        tracing::debug!(
            process_id = %id,
            command = %char_preview(&redacted_command, 256),
            cwd = %secrets.redact(&cwd.display().to_string()),
            timeout_secs,
            pipe_stdin,
            "spawning background process"
        );

        let snapshot = self.sync_snapshot.write().map_err(|_| {
            TerminalErr::Backend("background registry lock was unavailable during spawn".to_owned())
        })?;
        enforce_running_cap(&snapshot, session_id)?;

        let mut child = spawn_background_child(&command, &cwd, cwd_fd.as_ref(), &env, pipe_stdin)
            .inspect_err(|error| {
            tracing::warn!(
                process_id = %id,
                error = %secrets.redact(&error.to_string()),
                "failed to spawn background process"
            );
        })?;
        drop(cwd_fd);
        drop(command);
        let pgid = child.id();
        let (stdout, stderr, stdin) = take_child_pipes(&mut child, pgid, pipe_stdin)?;

        self.register_spawned_child(
            &runtime,
            snapshot,
            SpawnedChild {
                id: id.clone(),
                session_id: session_id.to_owned(),
                command: redacted_command,
                cwd,
                started_at,
                started,
                timeout_secs,
                max_output_bytes,
                secrets,
                child,
                pgid,
                stdout,
                stderr,
                stdin,
                stdin_piped: pipe_stdin,
            },
        )?;
        Ok(id)
    }

    fn register_spawned_child(
        &self,
        runtime: &tokio::runtime::Handle,
        mut snapshot: StdRwLockWriteGuard<'_, BTreeMap<String, BackgroundProcessInfo>>,
        mut spawned: SpawnedChild,
    ) -> HermesResult<()> {
        let capture = Arc::new(StdMutex::new(JobCapture::new(
            spawned.secrets.clone(),
            spawned.max_output_bytes.min(CAPTURE_MAX_BYTES),
        )));
        if let Ok(mut captures) = self.captures.lock() {
            captures.insert(spawned.id.clone(), Arc::clone(&capture));
        } else {
            cleanup_failed_spawn(&mut spawned.child, spawned.pgid);
            return Err(TerminalErr::Backend(
                "background capture lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let info = BackgroundProcessInfo {
            id: spawned.id.clone(),
            session_id: spawned.session_id,
            command: spawned.command.clone(),
            cwd: spawned.cwd,
            state: ProcessState::Running,
            started_at: spawned.started_at,
            finished_at: None,
            output_preview: String::new(),
        };
        snapshot.insert(spawned.id.clone(), info.clone());
        evict_finished_records(&mut snapshot);
        prune_captures(&self.captures, &snapshot);
        drop(snapshot);

        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(spawned.pgid),
            stdin: Mutex::new(spawned.stdin),
            stdin_piped: spawned.stdin_piped,
        });
        if let Ok(mut controls) = self.controls.lock() {
            controls.insert(spawned.id.clone(), Arc::clone(&control));
        } else {
            cleanup_failed_spawn(&mut spawned.child, spawned.pgid);
            if let Ok(mut snapshot) = self.sync_snapshot.write() {
                snapshot.remove(&spawned.id);
            }
            if let Ok(mut captures) = self.captures.lock() {
                captures.remove(&spawned.id);
            }
            return Err(TerminalErr::Backend(
                "background control lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let map_id = spawned.id.clone();
        let context = MonitorContext {
            id: spawned.id,
            pgid: spawned.pgid,
            command: spawned.command,
            started: spawned.started,
            timeout_secs: spawned.timeout_secs,
            max_output_bytes: spawned.max_output_bytes,
            secrets: spawned.secrets,
            infos: Arc::clone(&self.infos),
            sync_snapshot: Arc::clone(&self.sync_snapshot),
            controls: Arc::clone(&self.controls),
            captures: Arc::clone(&self.captures),
            completions: self.completions.clone(),
            control,
            capture,
        };
        let infos = Arc::clone(&self.infos);
        let child = spawned.child;
        let stdout = spawned.stdout;
        let stderr = spawned.stderr;
        runtime.spawn(async move {
            {
                let mut guard = infos.write().await;
                guard.insert(map_id, info);
                evict_finished_records(&mut guard);
            }
            monitor_process(child, stdout, stderr, context).await;
        });
        Ok(())
    }

    /// List snapshots of all known processes in start-time order.
    pub fn list(&self) -> Vec<BackgroundProcessInfo> {
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return Vec::new();
        };
        let mut processes: Vec<BackgroundProcessInfo> = snapshot.values().cloned().collect();
        processes.sort_by(|left, right| {
            left.started_at
                .cmp(&right.started_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        processes
    }

    /// Retrieve a snapshot by process identifier.
    pub fn get(&self, id: &str) -> Option<BackgroundProcessInfo> {
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return None;
        };
        snapshot.get(id).cloned()
    }

    /// List only processes owned by `session_id`, in start-time order.
    pub fn list_for_session(&self, session_id: &str) -> Vec<BackgroundProcessInfo> {
        let Ok(snapshot) = self.sync_snapshot.read() else {
            return Vec::new();
        };
        let mut processes: Vec<BackgroundProcessInfo> = snapshot
            .values()
            .filter(|info| info.session_id == session_id)
            .cloned()
            .collect();
        processes.sort_by(|left, right| {
            left.started_at
                .cmp(&right.started_at)
                .then_with(|| left.id.cmp(&right.id))
        });
        processes
    }

    /// Retrieve a process only when it belongs to `session_id`.
    pub fn get_for_session(&self, id: &str, session_id: &str) -> Option<BackgroundProcessInfo> {
        self.get(id).filter(|info| info.session_id == session_id)
    }

    /// Request termination only when the process belongs to `session_id`.
    pub fn kill_for_session(&self, id: &str, session_id: &str) -> HermesResult<bool> {
        if self.get_for_session(id, session_id).is_none() {
            return Ok(false);
        }
        self.kill(id)
    }

    /// Return redacted output captured since the previous poll.
    ///
    /// Only `session_id` may inspect the job. While the process is running,
    /// output is released at complete-line boundaries so a credential split
    /// across two pipe reads is redacted as one unit before being returned.
    pub fn poll(&self, session_id: &str, job_id: &str) -> HermesResult<ProcessPoll> {
        let info = self.owned_info(session_id, job_id)?;
        let capture = self.capture(job_id)?;
        let finished = is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        let (output, _raw_bytes, _truncated) = guard.take_unread(finished);
        let output_bytes = output.len();
        let capture_truncated = guard.truncated || guard.has_pending_output();
        Ok(ProcessPoll {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            output,
            output_bytes,
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            capture_truncated,
        })
    }

    /// Return a bounded slice of redacted captured output.
    ///
    /// `offset` and `limit` address the redacted captured byte stream. While the
    /// process is running, an incomplete trailing line is withheld so secrets
    /// split across pipe reads are redacted as one unit before being returned.
    /// Only `session_id` may inspect the job.
    pub fn log(
        &self,
        session_id: &str,
        job_id: &str,
        offset: usize,
        limit: usize,
    ) -> HermesResult<ProcessLog> {
        if limit == 0 {
            return Err(TerminalErr::InvalidRequest(
                "log limit must be greater than zero".to_owned(),
            )
            .into());
        }
        let info = self.owned_info(session_id, job_id)?;
        let capture = self.capture(job_id)?;
        let finished = is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        if finished {
            guard.finish();
        }
        let redacted = guard.redacted_text(finished);
        let total = redacted.len();
        let mut start = offset.min(total);
        while start < total && !redacted.is_char_boundary(start) {
            start = start.saturating_add(1);
        }
        let bounded_limit = limit.min(MAX_LOG_SLICE_BYTES);
        let mut end = start.saturating_add(bounded_limit).min(total);
        while end > start && !redacted.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        if end == start && start < total {
            end = start.saturating_add(1);
            while end < total && !redacted.is_char_boundary(end) {
                end = end.saturating_add(1);
            }
        }
        let truncated =
            guard.truncated || end < total || guard.has_incomplete_trailing_line(finished);
        Ok(ProcessLog {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            output: redacted[start..end].to_owned(),
            offset: start,
            limit,
            next_offset: (end < total).then_some(end),
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            truncated,
        })
    }

    /// Await process exit for at most `timeout_ms`, clamped to 100–30,000 ms.
    ///
    /// No registry mutex is held across an `.await`; completion is observed by
    /// checking the session-scoped snapshot and waiting on the completion
    /// broadcast. Only `session_id` may observe the job.
    pub async fn wait(
        &self,
        session_id: &str,
        job_id: &str,
        timeout_ms: u64,
    ) -> HermesResult<ProcessWait> {
        let timeout =
            Duration::from_millis(timeout_ms.clamp(MIN_WAIT_TIMEOUT_MS, MAX_WAIT_TIMEOUT_MS));
        let deadline = Instant::now() + timeout;
        let mut receiver = self.subscribe();
        loop {
            let info = self.owned_info(session_id, job_id)?;
            if is_finished(info.state) {
                return self.wait_snapshot(info, false);
            }
            let remaining = match deadline.checked_duration_since(Instant::now()) {
                Some(remaining) if !remaining.is_zero() => remaining,
                _ => return self.wait_snapshot(info, true),
            };
            match tokio::time::timeout(remaining, receiver.recv()).await {
                Ok(Ok(event)) if event.id == job_id => {}
                Ok(Ok(_) | Err(broadcast::error::RecvError::Lagged(_))) => {}
                Ok(Err(broadcast::error::RecvError::Closed)) => {
                    tokio::task::yield_now().await;
                }
                Err(_) => return self.wait_snapshot(info, true),
            }
        }
    }

    /// Write bounded UTF-8 bytes to the child's stdin pipe.
    ///
    /// Returns a clear error when the job is not owned by `session_id`, has
    /// already exited, or its stdin has been closed. When `close_stdin` is
    /// `true`, stdin is dropped after the write to deliver EOF.
    pub async fn write(
        &self,
        session_id: &str,
        job_id: &str,
        data: &str,
        close_stdin: bool,
    ) -> HermesResult<ProcessWrite> {
        if data.len() > MAX_STDIN_WRITE_BYTES {
            return Err(TerminalErr::InvalidRequest(format!(
                "stdin write exceeds the {MAX_STDIN_WRITE_BYTES}-byte limit"
            ))
            .into());
        }
        let info = self.owned_info(session_id, job_id)?;
        if is_finished(info.state) {
            return Err(TerminalErr::InvalidRequest(format!(
                "background process '{job_id}' has already completed; stdin is closed"
            ))
            .into());
        }
        let control = {
            let controls = self.controls.lock().map_err(|_| {
                TerminalErr::Backend("background control lock was poisoned".to_owned())
            })?;
            controls.get(job_id).cloned()
        }
        .ok_or_else(|| {
            TerminalErr::InvalidRequest(format!(
                "stdin is not available for background process '{job_id}'"
            ))
        })?;
        if !control.stdin_piped {
            return Err(TerminalErr::InvalidRequest(format!(
                "stdin was not piped for background process '{job_id}'; start it with 'stdin: true'"
            ))
            .into());
        }
        let write_result = tokio::time::timeout(STDIN_WRITE_TIMEOUT, async {
            let mut guard = control.stdin.lock().await;
            let Some(stdin) = guard.as_mut() else {
                return Err(TerminalErr::InvalidRequest(format!(
                    "stdin for background process '{job_id}' is already closed"
                ))
                .into());
            };
            if let Err(error) = stdin.write_all(data.as_bytes()).await {
                if error.kind() == std::io::ErrorKind::BrokenPipe {
                    guard.take();
                    return Err(TerminalErr::InvalidRequest(format!(
                        "stdin for background process '{job_id}' is closed"
                    ))
                    .into());
                }
                return Err(TerminalErr::Io(error).into());
            }
            if let Err(error) = stdin.flush().await {
                if error.kind() == std::io::ErrorKind::BrokenPipe {
                    guard.take();
                    return Err(TerminalErr::InvalidRequest(format!(
                        "stdin for background process '{job_id}' is closed"
                    ))
                    .into());
                }
                return Err(TerminalErr::Io(error).into());
            }
            let mut closed = false;
            if close_stdin {
                guard.take();
                closed = true;
            }
            Ok::<bool, HermesError>(closed)
        })
        .await;
        let closed = match write_result {
            Ok(inner) => inner?,
            Err(_) => {
                return Err(TerminalErr::Io(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("timed out writing to stdin of background process '{job_id}'"),
                ))
                .into());
            }
        };
        Ok(ProcessWrite {
            id: info.id,
            bytes_written: data.len(),
            stdin_closed: closed,
        })
    }

    /// Terminate a running job and remove it from the registry.
    ///
    /// Returns `None` when the identifier is unknown or owned by another
    /// session, making cross-session probes indistinguishable from missing ids.
    pub fn close(&self, session_id: &str, job_id: &str) -> HermesResult<Option<ProcessClose>> {
        let Some(info) = self.get_for_session(job_id, session_id) else {
            return Ok(None);
        };
        let was_running = info.state == ProcessState::Running;
        let killed = if was_running {
            self.kill(job_id)?
        } else {
            false
        };
        if let Ok(mut snapshot) = self.sync_snapshot.write() {
            snapshot.remove(job_id);
        }
        if let Ok(mut infos) = self.infos.try_write() {
            infos.remove(job_id);
        }
        if let Ok(mut controls) = self.controls.lock()
            && let Some(control) = controls.remove(job_id)
            && let Ok(mut stdin) = control.stdin.try_lock()
        {
            stdin.take();
        }
        if let Ok(mut captures) = self.captures.lock() {
            captures.remove(job_id);
        }
        Ok(Some(ProcessClose {
            id: info.id,
            state: info.state,
            was_running,
            killed,
        }))
    }

    /// Resolve an owned snapshot or return a session-neutral not-found error.
    fn owned_info(&self, session_id: &str, job_id: &str) -> HermesResult<BackgroundProcessInfo> {
        self.get_for_session(job_id, session_id)
            .ok_or_else(|| not_found_error(job_id).into())
    }

    /// Clone the capture handle for an existing job.
    fn capture(&self, job_id: &str) -> HermesResult<Arc<StdMutex<JobCapture>>> {
        let captures = self
            .captures
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        captures
            .get(job_id)
            .cloned()
            .ok_or_else(|| not_found_error(job_id).into())
    }

    /// Collect the redacted captured output for a finished or timed-out wait.
    ///
    /// While the process is still running, an incomplete trailing line is withheld
    /// until terminated or process exit to avoid exposing split secrets.
    fn wait_snapshot(
        &self,
        info: BackgroundProcessInfo,
        timed_out: bool,
    ) -> HermesResult<ProcessWait> {
        let capture = self.capture(&info.id)?;
        let finished = !timed_out && is_finished(info.state);
        let mut guard = capture
            .lock()
            .map_err(|_| TerminalErr::Backend("background capture lock was poisoned".to_owned()))?;
        if finished {
            guard.finish();
        }
        let output = guard.redacted_text(finished);
        let output_bytes = output.len();
        Ok(ProcessWait {
            id: info.id,
            state: info.state,
            exit_code: exit_code(info.state),
            timed_out,
            output,
            output_bytes,
            captured_bytes: guard.captured_bytes(),
            captured_lines: guard.captured_lines(),
            total_bytes: guard.total_bytes,
            capture_truncated: guard.truncated || guard.has_incomplete_trailing_line(finished),
        })
    }

    /// Request termination of a running process.
    ///
    /// Returns `true` when a live process was signalled and `false` when the
    /// identifier is unknown or the process has already completed.
    pub fn kill(&self, id: &str) -> HermesResult<bool> {
        let control = {
            let controls = self.controls.lock().map_err(|_| {
                TerminalErr::Backend("background control lock was poisoned".to_owned())
            })?;
            controls.get(id).cloned()
        };
        let Some(control) = control else {
            return Ok(false);
        };
        if control.kill_requested.swap(true, Ordering::SeqCst) {
            return Ok(false);
        }
        control.signal_group();
        control.notify.notify_one();
        Ok(true)
    }

    /// Subscribe to terminal-state completion events.
    pub fn subscribe(&self) -> broadcast::Receiver<ProcessCompletionEvent> {
        self.completions.subscribe()
    }

    /// Request termination of every live background process.
    ///
    /// Returns the number of processes that were newly signalled.
    pub fn kill_all(&self) -> usize {
        let Ok(controls) = self.controls.lock() else {
            return 0;
        };
        let mut signalled = 0;
        for control in controls.values() {
            if !control.kill_requested.swap(true, Ordering::SeqCst) {
                control.signal_group();
                control.notify.notify_one();
                signalled += 1;
            }
        }
        signalled
    }

    /// Serialize all known process snapshots as a structured JSON array.
    pub fn list_json(&self) -> HermesResult<String> {
        Ok(serde_json::to_string(&self.list())?)
    }
}

impl Drop for BackgroundProcessRegistry {
    fn drop(&mut self) {
        let _ = self.kill_all();
    }
}

/// Return whether a process snapshot represents a terminal state.
fn is_finished(state: ProcessState) -> bool {
    !matches!(state, ProcessState::Running)
}

fn enforce_running_cap(
    records: &BTreeMap<String, BackgroundProcessInfo>,
    session_id: &str,
) -> HermesResult<()> {
    let mut global_running = 0_usize;
    let mut session_running = 0_usize;
    for info in records
        .values()
        .filter(|info| info.state == ProcessState::Running)
    {
        global_running = global_running.saturating_add(1);
        if info.session_id == session_id {
            session_running = session_running.saturating_add(1);
        }
    }
    if global_running >= MAX_CONCURRENT_RUNNING {
        return Err(TerminalErr::Backend(format!(
            "background process limit reached: at most {MAX_CONCURRENT_RUNNING} processes may run concurrently"
        ))
        .into());
    }
    if session_running >= MAX_CONCURRENT_RUNNING_PER_SESSION {
        return Err(TerminalErr::Backend(format!(
            "session background process limit reached: at most {MAX_CONCURRENT_RUNNING_PER_SESSION} processes may run concurrently"
        ))
        .into());
    }
    Ok(())
}

/// Retain only the newest [`MAX_RETAINED_FINISHED`] completed records.
fn evict_finished_records(records: &mut BTreeMap<String, BackgroundProcessInfo>) {
    let mut finished = records
        .iter()
        .filter(|(_, info)| is_finished(info.state))
        .map(|(id, info)| {
            (
                info.finished_at.unwrap_or(info.started_at),
                info.started_at,
                id.clone(),
            )
        })
        .collect::<Vec<_>>();
    if finished.len() <= MAX_RETAINED_FINISHED {
        return;
    }
    finished.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| left.2.cmp(&right.2))
    });
    let excess = finished.len().saturating_sub(MAX_RETAINED_FINISHED);
    for (_, _, id) in finished.into_iter().take(excess) {
        records.remove(&id);
    }
}

/// Completion event sender plus immutable context for one background process.
struct MonitorContext {
    id: String,
    pgid: Option<u32>,
    command: String,
    started: Instant,
    timeout_secs: u64,
    max_output_bytes: usize,
    secrets: RedactScopes,
    infos: Arc<RwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    captures: Arc<StdMutex<CaptureMap>>,
    completions: broadcast::Sender<ProcessCompletionEvent>,
    control: Arc<KillControl>,
    capture: Arc<StdMutex<JobCapture>>,
}

struct SpawnedChild {
    id: String,
    session_id: String,
    command: String,
    cwd: PathBuf,
    started_at: OffsetDateTime,
    started: Instant,
    timeout_secs: u64,
    max_output_bytes: usize,
    secrets: RedactScopes,
    child: Child,
    pgid: Option<u32>,
    stdout: ChildStdout,
    stderr: ChildStderr,
    stdin: Option<ChildStdin>,
    stdin_piped: bool,
}

fn take_child_pipes(
    child: &mut Child,
    pgid: Option<u32>,
    pipe_stdin: bool,
) -> HermesResult<(ChildStdout, ChildStderr, Option<ChildStdin>)> {
    let Some(stdout) = child.stdout.take() else {
        cleanup_failed_spawn(child, pgid);
        return Err(
            TerminalErr::Backend("background stdout pipe was not available".to_owned()).into(),
        );
    };
    let Some(stderr) = child.stderr.take() else {
        cleanup_failed_spawn(child, pgid);
        return Err(
            TerminalErr::Backend("background stderr pipe was not available".to_owned()).into(),
        );
    };
    let stdin = if pipe_stdin {
        let Some(stdin) = child.stdin.take() else {
            cleanup_failed_spawn(child, pgid);
            return Err(
                TerminalErr::Backend("background stdin pipe was not available".to_owned()).into(),
            );
        };
        Some(stdin)
    } else {
        None
    };
    Ok((stdout, stderr, stdin))
}

struct KillControl {
    notify: Notify,
    kill_requested: AtomicBool,
    pgid: StdMutex<Option<u32>>,
    stdin: Mutex<Option<ChildStdin>>,
    stdin_piped: bool,
}

impl KillControl {
    fn signal_group(&self) {
        if let Ok(pgid) = self.pgid.lock() {
            kill_optional_process_group(*pgid);
        }
    }

    fn mark_reaped(&self) {
        if let Ok(mut pgid) = self.pgid.lock() {
            *pgid = None;
        }
    }
}

enum WaitOutcome {
    Exited(std::io::Result<std::process::ExitStatus>),
    KillRequested,
    Deadline,
}

async fn monitor_process(
    mut child: Child,
    stdout: ChildStdout,
    stderr: ChildStderr,
    context: MonitorContext,
) {
    let shared_output = Arc::new(Mutex::new(SharedOutput::with_secrets(
        context.max_output_bytes,
        context.secrets.clone(),
    )));
    let stdout_task = tokio::spawn(read_stream_captured(
        stdout,
        Arc::clone(&shared_output),
        OutputStream::Stdout,
        Arc::clone(&context.capture),
    ));
    let stderr_task = tokio::spawn(read_stream_captured(
        stderr,
        Arc::clone(&shared_output),
        OutputStream::Stderr,
        Arc::clone(&context.capture),
    ));
    let mut cleanup = ChildCleanupGuard::new(context.pgid);
    cleanup.track_readers(&stdout_task, &stderr_task);

    let (state, reaped) = wait_for_terminal_state(&mut child, &context).await;
    if reaped {
        context.control.mark_reaped();
        sync_control_removal(&context.controls, &context.id);
        cleanup.child_reaped();
    }
    if !matches!(state, ProcessState::Exited { .. }) {
        stdout_task.abort();
        stderr_task.abort();
    }

    let duration_ms = duration_millis(context.started.elapsed());
    let finished_at = Some(OffsetDateTime::now_utc());

    let stdout_abort = stdout_task.abort_handle();
    let stderr_abort = stderr_task.abort_handle();
    let drained = tokio::time::timeout(READER_DRAIN_GRACE, async {
        let _ = stdout_task.await;
        let _ = stderr_task.await;
    })
    .await
    .is_ok();
    if !drained {
        stdout_abort.abort();
        stderr_abort.abort();
        tokio::task::yield_now().await;
    }

    let (stdout, stderr, _truncated) = {
        let mut sink = shared_output.lock().await;
        sink.finish()
    };
    if let Ok(mut guard) = context.capture.lock() {
        guard.finish();
    }
    let combined = combine_output(&stdout, &stderr);
    let redacted_combined = context.secrets.redact(&combined);
    let output_preview = char_preview(&redacted_combined, 1024);
    let output_tail = char_tail(&redacted_combined, 4096);

    {
        let mut infos = context.infos.write().await;
        if let Some(info) = infos.get_mut(&context.id) {
            info.state = state;
            info.finished_at = finished_at;
            info.output_preview.clone_from(&output_preview);
        }
        evict_finished_records(&mut infos);
    }
    if let Ok(mut snapshot) = context.sync_snapshot.write() {
        if let Some(info) = snapshot.get_mut(&context.id) {
            info.state = state;
            info.finished_at = finished_at;
            info.output_preview.clone_from(&output_preview);
        }
        evict_finished_records(&mut snapshot);
        prune_captures(&context.captures, &snapshot);
    }
    sync_control_removal(&context.controls, &context.id);

    tracing::debug!(
        process_id = %context.id,
        command = %char_preview(&context.command, 256),
        state = ?state,
        duration_ms,
        "background process completed"
    );

    let event = ProcessCompletionEvent {
        id: context.id,
        command: context.command,
        state,
        duration_ms,
        output_tail,
    };
    let _ = context.completions.send(event);
}

async fn wait_for_terminal_state(
    child: &mut Child,
    context: &MonitorContext,
) -> (ProcessState, bool) {
    let outcome = wait_for_child(child, context.pgid, &context.control, context.timeout_secs).await;
    match outcome {
        WaitOutcome::Exited(result) => match result {
            Ok(status) => {
                let state = if context.control.kill_requested.load(Ordering::SeqCst) {
                    ProcessState::Killed
                } else {
                    ProcessState::Exited {
                        exit_code: status.code().unwrap_or(-1),
                    }
                };
                (state, true)
            }
            Err(error) => {
                tracing::warn!(
                    process_id = %context.id,
                    error = %context.secrets.redact(&error.to_string()),
                    "failed while waiting for background process"
                );
                let live_pgid = child.id().filter(|&id| context.pgid == Some(id));
                kill_optional_process_group(live_pgid);
                if let Err(kill_error) = child.start_kill() {
                    tracing::debug!(
                        process_id = %context.id,
                        error = %context.secrets.redact(&kill_error.to_string()),
                        "failed to clean up background process after wait error"
                    );
                }
                let reaped =
                    child.id().is_none() || reap_child(child, &context.id, &context.secrets).await;
                (ProcessState::Exited { exit_code: -1 }, reaped)
            }
        },
        WaitOutcome::KillRequested => {
            let reaped = terminate_child(child, &context.id, context.pgid, &context.secrets).await;
            (ProcessState::Killed, reaped)
        }
        WaitOutcome::Deadline => {
            let reaped = terminate_child(child, &context.id, context.pgid, &context.secrets).await;
            let state = if context.control.kill_requested.load(Ordering::SeqCst) {
                ProcessState::Killed
            } else {
                ProcessState::TimedOut
            };
            (state, reaped)
        }
    }
}

async fn wait_for_child(
    child: &mut Child,
    pgid: Option<u32>,
    control: &KillControl,
    timeout_secs: u64,
) -> WaitOutcome {
    let notified = control.notify.notified();
    tokio::pin!(notified);
    let deadline = tokio::time::sleep(Duration::from_secs(timeout_secs.clamp(1, MAX_TIMEOUT_SECS)));
    tokio::pin!(deadline);

    tokio::select! {
        result = wait_and_cleanup_group(child, pgid, || control.mark_reaped()) => {
            WaitOutcome::Exited(result)
        }
        () = &mut notified => WaitOutcome::KillRequested,
        () = &mut deadline => WaitOutcome::Deadline,
    }
}

async fn terminate_child(
    child: &mut Child,
    process_id: &str,
    pgid: Option<u32>,
    secrets: &RedactScopes,
) -> bool {
    let live_pgid = child.id().filter(|&id| pgid == Some(id));
    kill_optional_process_group(live_pgid);
    if let Err(error) = child.start_kill() {
        tracing::debug!(
            process_id = %process_id,
            error = %secrets.redact(&error.to_string()),
            "failed to signal background process"
        );
    }
    child.id().is_none() || reap_child(child, process_id, secrets).await
}

async fn reap_child(child: &mut Child, process_id: &str, secrets: &RedactScopes) -> bool {
    match tokio::time::timeout(REAP_GRACE, child.wait()).await {
        Ok(Ok(_)) => true,
        Ok(Err(error)) => {
            tracing::debug!(
                process_id = %process_id,
                error = %secrets.redact(&error.to_string()),
                "failed to reap background process"
            );
            false
        }
        Err(_) => {
            tracing::debug!(
                process_id = %process_id,
                "background process did not exit within the reap grace period"
            );
            false
        }
    }
}

fn combine_output(stdout: &str, stderr: &str) -> String {
    match (stdout.is_empty(), stderr.is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.to_owned(),
        (true, false) => stderr.to_owned(),
        (false, false) => format!("{stdout}\n{stderr}"),
    }
}

fn char_tail(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    text.chars().skip(count - max_chars).collect()
}

fn sync_control_removal(controls: &StdMutex<BTreeMap<String, Arc<KillControl>>>, id: &str) {
    if let Ok(mut guard) = controls.lock() {
        guard.remove(id);
    }
}

fn not_found_error(job_id: &str) -> TerminalErr {
    TerminalErr::InvalidRequest(format!(
        "background process '{job_id}' was not found for this session"
    ))
}

fn exit_code(state: ProcessState) -> Option<i32> {
    match state {
        ProcessState::Exited { exit_code } => Some(exit_code),
        ProcessState::Running | ProcessState::TimedOut | ProcessState::Killed => None,
    }
}

fn prune_captures(
    captures: &StdMutex<CaptureMap>,
    records: &BTreeMap<String, BackgroundProcessInfo>,
) {
    if let Ok(mut captures) = captures.lock() {
        captures.retain(|id, _| records.contains_key(id));
    }
}

/// Bounded, redacted capture shared by the monitor and process-management APIs.
///
/// Each child pipe (`stdout` and `stderr`) passes through its own
/// [`RedactingStream`] *before* bytes are copied into `bytes` up to `max_bytes`,
/// preventing both truncation-boundary secret splits and cross-pipe interleaving
/// of mid-line secrets.
struct JobCapture {
    stdout_redactor: RedactingStream,
    stderr_redactor: RedactingStream,
    max_bytes: usize,
    bytes: Vec<u8>,
    total_bytes: u64,
    truncated: bool,
    unread: usize,
}

impl JobCapture {
    fn new(secrets: RedactScopes, max_bytes: usize) -> Self {
        Self {
            stdout_redactor: RedactingStream::new(secrets.clone()),
            stderr_redactor: RedactingStream::new(secrets),
            max_bytes,
            bytes: Vec::new(),
            total_bytes: 0,
            truncated: false,
            unread: 0,
        }
    }

    #[cfg(test)]
    fn push(&mut self, chunk: &[u8]) {
        self.push_stream(OutputStream::Stdout, chunk);
    }

    fn push_stream(&mut self, stream: OutputStream, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        self.total_bytes = self.total_bytes.saturating_add(chunk.len() as u64);
        if self.truncated || self.max_bytes == 0 {
            self.truncated = true;
            self.clear_redactors();
            return;
        }
        let redactor = match stream {
            OutputStream::Stdout => &mut self.stdout_redactor,
            OutputStream::Stderr => &mut self.stderr_redactor,
        };
        let max_bytes = self.max_bytes;
        let bytes = &mut self.bytes;
        let truncated = &mut self.truncated;
        redactor.push(chunk, |emitted| {
            append_redacted_bounded(bytes, truncated, max_bytes, emitted.as_bytes());
            !*truncated
        });
        if self.truncated {
            self.clear_redactors();
        }
    }

    fn finish(&mut self) {
        if self.truncated || self.max_bytes == 0 {
            if !self.stdout_redactor.is_empty() || !self.stderr_redactor.is_empty() {
                self.truncated = true;
            }
            self.clear_redactors();
            return;
        }
        let max_bytes = self.max_bytes;
        let bytes = &mut self.bytes;
        let truncated = &mut self.truncated;
        self.stdout_redactor.finish(|emitted| {
            append_redacted_bounded(bytes, truncated, max_bytes, emitted.as_bytes());
        });
        if *truncated {
            self.clear_redactors();
            return;
        }
        self.stderr_redactor.finish(|emitted| {
            append_redacted_bounded(bytes, truncated, max_bytes, emitted.as_bytes());
        });
        if self.truncated {
            self.clear_redactors();
        }
    }

    fn clear_redactors(&mut self) {
        self.stdout_redactor.clear();
        self.stderr_redactor.clear();
    }

    fn has_buffered_pending(&self) -> bool {
        !self.truncated && (!self.stdout_redactor.is_empty() || !self.stderr_redactor.is_empty())
    }

    fn captured_bytes(&self) -> usize {
        self.bytes.len()
    }

    fn captured_lines(&self) -> usize {
        let newlines = self
            .bytes
            .split(|byte| *byte == b'\n')
            .count()
            .saturating_sub(1);
        let trailing = usize::from(!self.bytes.is_empty() && !self.bytes.ends_with(b"\n"));
        newlines.saturating_add(trailing)
    }

    fn has_pending_output(&self) -> bool {
        self.unread < self.bytes.len() || self.has_buffered_pending()
    }

    fn has_incomplete_trailing_line(&self, finished: bool) -> bool {
        !finished && self.has_buffered_pending()
    }

    fn take_unread(&mut self, finished: bool) -> (String, usize, bool) {
        if finished {
            self.finish();
        }
        let end = self.bytes.len();
        let start = self.unread.min(end);
        if end <= start {
            return (String::new(), 0, self.truncated);
        }
        let output = String::from_utf8_lossy(&self.bytes[start..end]).into_owned();
        let consumed = end.saturating_sub(start);
        self.unread = end;
        (output, consumed, self.truncated)
    }

    fn redacted_text(&self, finished: bool) -> String {
        if !finished || !self.has_buffered_pending() {
            if self.bytes.is_empty() {
                return String::new();
            }
            return String::from_utf8_lossy(&self.bytes).into_owned();
        }
        let mut combined = self.bytes.clone();
        let mut truncated = self.truncated;
        let stdout_tail = self.stdout_redactor.finish_preview();
        append_redacted_bounded(
            &mut combined,
            &mut truncated,
            self.max_bytes,
            stdout_tail.as_bytes(),
        );
        if !truncated {
            let stderr_tail = self.stderr_redactor.finish_preview();
            append_redacted_bounded(
                &mut combined,
                &mut truncated,
                self.max_bytes,
                stderr_tail.as_bytes(),
            );
        }
        String::from_utf8_lossy(&combined).into_owned()
    }
}

fn append_redacted_bounded(
    bytes: &mut Vec<u8>,
    truncated: &mut bool,
    max_bytes: usize,
    redacted: &[u8],
) {
    if redacted.is_empty() || *truncated {
        return;
    }
    let remaining = max_bytes.saturating_sub(bytes.len());
    if redacted.len() <= remaining {
        bytes.extend_from_slice(redacted);
        return;
    }
    if remaining > 0 {
        let prefix = trim_trailing_incomplete_utf8(&redacted[..remaining]);
        bytes.extend_from_slice(prefix);
    }
    *truncated = true;
}

/// Read a child pipe into the shared preview capture and the pollable capture.
async fn read_stream_captured<R>(
    mut reader: R,
    shared: Arc<Mutex<SharedOutput>>,
    stream: OutputStream,
    job: Arc<StdMutex<JobCapture>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                {
                    let mut sink = shared.lock().await;
                    sink.push(stream, &buffer[..read]);
                }
                let mut capture = job
                    .lock()
                    .map_err(|_| std::io::Error::other("background capture lock was poisoned"))?;
                capture.push_stream(stream, &buffer[..read]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

fn spawn_background_child(
    command: &str,
    cwd: &Path,
    cwd_fd: Option<&PinnedCwd>,
    env: &BTreeMap<String, String>,
    pipe_stdin: bool,
) -> HermesResult<Child> {
    let spawn_cwd = resolve_spawn_cwd(Some(cwd), cwd_fd)?;
    let mut child_command = Command::new("sh");
    child_command
        .arg("-c")
        .arg(command)
        .stdin(if pipe_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(try_build_clean_env(env)?);
    if let Some(directory) = spawn_cwd.as_ref() {
        child_command.current_dir(directory.path());
    }
    #[cfg(unix)]
    child_command.process_group(0);
    Ok(child_command.spawn().map_err(TerminalErr::Io)?)
}

fn cleanup_failed_spawn(child: &mut Child, pgid: Option<u32>) {
    kill_optional_process_group(pgid);
    let _ = child.start_kill();
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Duration;

    use tempfile::tempdir;
    use time::OffsetDateTime;

    use super::{BackgroundProcessRegistry, MAX_RETAINED_FINISHED, evict_finished_records};
    use crate::types::{BackgroundProcessInfo, ExecRequest, ProcessState};

    fn finished_info(id: &str, started_at: OffsetDateTime) -> BackgroundProcessInfo {
        BackgroundProcessInfo {
            id: id.to_owned(),
            session_id: "history-test".to_owned(),
            command: "true".to_owned(),
            cwd: PathBuf::from("/tmp"),
            state: ProcessState::Exited { exit_code: 0 },
            started_at,
            finished_at: Some(started_at),
            output_preview: String::new(),
        }
    }

    #[test]
    fn finished_history_evicts_oldest_records_and_keeps_running_processes() {
        let mut records = BTreeMap::new();
        let running_started = OffsetDateTime::now_utc() - time::Duration::hours(1);
        records.insert(
            "running-oldest".to_owned(),
            BackgroundProcessInfo {
                id: "running-oldest".to_owned(),
                session_id: "history-test".to_owned(),
                command: "sleep 30".to_owned(),
                cwd: PathBuf::from("/tmp"),
                state: ProcessState::Running,
                started_at: running_started,
                finished_at: None,
                output_preview: String::new(),
            },
        );
        let base_started = OffsetDateTime::now_utc();
        for index in 0..MAX_RETAINED_FINISHED + 3 {
            let id = format!("finished-{index:03}");
            let offset = i64::try_from(index).unwrap();
            let started_at = base_started + time::Duration::milliseconds(offset);
            records.insert(id.clone(), finished_info(&id, started_at));
        }

        evict_finished_records(&mut records);

        assert_eq!(records.len(), MAX_RETAINED_FINISHED + 1);
        assert!(records.contains_key("running-oldest"));
        assert!(!records.contains_key("finished-000"));
        assert!(!records.contains_key("finished-001"));
        assert!(!records.contains_key("finished-002"));
        assert!(records.contains_key("finished-003"));
        let newest = format!("finished-{:03}", MAX_RETAINED_FINISHED + 2);
        assert!(records.contains_key(&newest));
    }

    #[tokio::test]
    async fn dropping_registry_terminates_running_children_without_blocking() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let mut receiver = registry.subscribe();
        let id = registry
            .spawn(ExecRequest {
                command: "sleep 30".to_owned(),
                ..ExecRequest::default()
            })
            .unwrap();

        drop(registry);

        let event = tokio::time::timeout(Duration::from_secs(3), receiver.recv())
            .await
            .expect("background child was not terminated during registry drop")
            .expect("completion broadcast channel closed unexpectedly");
        assert_eq!(event.id, id);
        assert_eq!(event.state, ProcessState::Killed);
    }

    #[tokio::test]
    async fn log_utf8_pagination_advances_past_multibyte_chars_and_returns_adjusted_offset() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "printf 'é🚀a'".to_owned(),
                    ..ExecRequest::default()
                },
                "utf8-session",
            )
            .unwrap();
        let waited = registry.wait("utf8-session", &id, 5_000).await.unwrap();
        assert!(!waited.timed_out);

        let mut offset = 0_usize;
        let mut combined = String::new();
        let mut offsets = Vec::new();
        for _ in 0..10 {
            let page = registry.log("utf8-session", &id, offset, 1).unwrap();
            offsets.push(page.offset);
            combined.push_str(&page.output);
            let Some(next) = page.next_offset else {
                break;
            };
            assert!(next > offset, "pagination must advance past {offset}");
            offset = next;
        }
        assert_eq!(combined, "é🚀a");
        assert_eq!(offsets, vec![0, 2, 6]);

        let mid = registry.log("utf8-session", &id, 1, 1).unwrap();
        assert_eq!(mid.offset, 2);
        assert_eq!(mid.output, "🚀");
        assert_eq!(mid.next_offset, Some(6));
    }

    #[tokio::test]
    async fn split_secret_trailing_line_is_withheld_and_stdin_is_opt_in() {
        use std::sync::Arc;

        use hermes_core::{HermesError, SecretScope};

        use super::{JobCapture, STDIN_WRITE_TIMEOUT};
        use crate::local::RedactScopes;

        let mut scope = SecretScope::in_memory();
        scope.set("SPLIT_KEY", "sk-split-part1part2").unwrap();
        let mut capture = JobCapture::new(RedactScopes::new(Some(Arc::new(scope)), None), 4096);
        capture.push(b"line1\nvalue=sk-split-part1");
        assert_eq!(capture.redacted_text(false), "line1\n");
        assert!(capture.has_incomplete_trailing_line(false));
        capture.push(b"part2\n");
        assert_eq!(capture.redacted_text(false), "line1\nvalue=[REDACTED]\n");
        assert!(!capture.has_incomplete_trailing_line(false));
        capture.push(b"tail-no-nl");
        assert_eq!(capture.redacted_text(false), "line1\nvalue=[REDACTED]\n");
        assert_eq!(
            capture.redacted_text(true),
            "line1\nvalue=[REDACTED]\ntail-no-nl"
        );
        assert_eq!(STDIN_WRITE_TIMEOUT, Duration::from_secs(5));

        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let cat_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "cat".to_owned(),
                    ..ExecRequest::default()
                },
                "eof-session",
            )
            .unwrap();
        let cat_wait = registry.wait("eof-session", &cat_id, 5_000).await.unwrap();
        assert!(!cat_wait.timed_out);
        assert_eq!(cat_wait.exit_code, Some(0));

        let sleep_id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30".to_owned(),
                    ..ExecRequest::default()
                },
                "eof-session",
            )
            .unwrap();
        let err = registry
            .write("eof-session", &sleep_id, "hi", false)
            .await
            .unwrap_err();
        assert!(matches!(err, HermesError::Validation(_)), "{err}");
        assert!(err.to_string().contains("not piped"), "{err}");
        let _ = registry.close("eof-session", &sleep_id);
    }

    #[tokio::test]
    async fn background_redacts_secret_straddling_capture_and_preview_cap() {
        use std::sync::Arc;

        use hermes_core::SecretScope;

        use super::JobCapture;
        use crate::local::{OutputStream, RedactScopes};

        let secret = "P4v-bg-boundary-secret-6021";
        let mut scope = SecretScope::in_memory();
        scope.set("BG_SECRET", secret).unwrap();
        let scopes = RedactScopes::new(Some(Arc::new(scope)), None);

        // JobCapture: secret straddles max_bytes (20), split across chunks with interleaved stderr.
        let mut capture = JobCapture::new(scopes, 20);
        capture.push_stream(OutputStream::Stdout, b"012345678901234P4v-");
        capture.push_stream(OutputStream::Stderr, b"note\n");
        capture.push_stream(OutputStream::Stdout, b"bg-boundary-secret-6021\n");
        let text = capture.redacted_text(false);
        assert!(capture.truncated);
        assert!(text.len() <= 20);
        assert!(!text.contains("P4v"));
        assert!(!text.contains("6021"));
        assert!(text.contains("note\n"));

        // End-to-end registry: preview, completion event, log, and wait redact before truncating.
        let directory = tempdir().unwrap();
        let mut reg_scope = SecretScope::in_memory();
        reg_scope.set("BG_SECRET", secret).unwrap();
        let registry = BackgroundProcessRegistry::with_limits(directory.path().to_path_buf(), 24)
            .with_secrets(Arc::new(reg_scope));
        let mut receiver = registry.subscribe();
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: format!("printf '01234567890123456789{secret}'"),
                    ..ExecRequest::default()
                },
                "redact-session",
            )
            .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("completion timed out")
            .expect("channel closed");
        assert_eq!(event.id, id);
        let polled = registry.poll("redact-session", &id).unwrap();
        for surface in [
            event.output_tail.as_str(),
            registry.get(&id).unwrap().output_preview.as_str(),
            polled.output.as_str(),
            registry
                .log("redact-session", &id, 0, 1024)
                .unwrap()
                .output
                .as_str(),
            registry
                .wait("redact-session", &id, 5_000)
                .await
                .unwrap()
                .output
                .as_str(),
        ] {
            assert!(!surface.contains("P4v"), "leaked prefix in {surface:?}");
            assert!(!surface.contains("6021"), "leaked suffix in {surface:?}");
            assert!(!surface.contains("boundary"), "leaked body in {surface:?}");
        }
        assert!(event.output_tail.contains("[REDACTED]"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_normal_exit_kills_orphaned_grandchildren() {
        let directory = tempdir().unwrap();
        let registry = BackgroundProcessRegistry::new(directory.path().to_path_buf());
        let id = registry
            .spawn_for_session(
                ExecRequest {
                    command: "sleep 30 & echo $!; sleep 0.05; exit 0".to_owned(),
                    ..ExecRequest::default()
                },
                "orphan-session",
            )
            .unwrap();
        let waited = registry.wait("orphan-session", &id, 5_000).await.unwrap();
        assert!(!waited.timed_out);
        assert_eq!(waited.exit_code, Some(0));
        let pid = waited.output.trim().parse::<u32>().unwrap();
        let target = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap()).unwrap();
        for _ in 0..50 {
            if matches!(
                rustix::process::test_kill_process(target),
                Err(rustix::io::Errno::SRCH)
            ) {
                return;
            }
            let zombie = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid.to_string()])
                .output()
                .is_ok_and(|out| {
                    !out.status.success()
                        || String::from_utf8_lossy(&out.stdout).trim().starts_with('Z')
                });
            if zombie {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("background grandchild process {pid} survived leader exit");
    }
}
