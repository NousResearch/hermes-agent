//! Background process registry with bounded output and completion broadcasts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};
use std::time::{Duration, Instant};

use chrono::Utc;
use hermes_core::{HermesResult, SecretScope};
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::{Mutex, Notify, RwLock, broadcast};

use crate::bounded::try_build_clean_env;
use crate::local::{
    ChildCleanupGuard, DEFAULT_MAX_OUTPUT_BYTES, MAX_TIMEOUT_SECS, OutputStream, RedactScopes,
    SharedOutput, char_preview, duration_millis, read_stream, resolve_spawn_cwd,
};
use crate::process_group::kill_optional_process_group;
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

/// Owner used by the legacy unscoped API.
const LEGACY_SESSION_ID: &str = "";

/// Registry managing long-running background shell processes.
pub struct BackgroundProcessRegistry {
    /// Async source-of-truth snapshots maintained by monitor tasks.
    infos: Arc<RwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    /// Synchronous mirror backing the lock-free-in-async-context `list`/`get` API.
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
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

    /// Spawn a background shell process owned by `session_id`.
    pub fn spawn_for_session(&self, req: ExecRequest, session_id: &str) -> HermesResult<String> {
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
        let started_at = Utc::now();
        let started = Instant::now();

        tracing::debug!(
            process_id = %id,
            command = %char_preview(&redacted_command, 256),
            cwd = %secrets.redact(&cwd.display().to_string()),
            timeout_secs,
            "spawning background process"
        );

        let mut snapshot = self.sync_snapshot.write().map_err(|_| {
            TerminalErr::Backend("background registry lock was unavailable during spawn".to_owned())
        })?;
        enforce_running_cap(&snapshot, session_id)?;

        let mut child =
            spawn_background_child(&command, &cwd, cwd_fd.as_ref(), &env).inspect_err(|error| {
                tracing::warn!(
                    process_id = %id,
                    error = %secrets.redact(&error.to_string()),
                    "failed to spawn background process"
                );
            })?;
        drop(cwd_fd);
        drop(command);
        let pgid = child.id();

        let Some(stdout) = child.stdout.take() else {
            cleanup_failed_spawn(&mut child, pgid);
            return Err(TerminalErr::Backend(
                "background stdout pipe was not available".to_owned(),
            )
            .into());
        };
        let Some(stderr) = child.stderr.take() else {
            cleanup_failed_spawn(&mut child, pgid);
            return Err(TerminalErr::Backend(
                "background stderr pipe was not available".to_owned(),
            )
            .into());
        };

        let info = BackgroundProcessInfo {
            id: id.clone(),
            session_id: session_id.to_owned(),
            command: redacted_command.clone(),
            cwd,
            state: ProcessState::Running,
            started_at,
            finished_at: None,
            output_preview: String::new(),
        };
        snapshot.insert(id.clone(), info.clone());
        evict_finished_records(&mut snapshot);
        drop(snapshot);

        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
            pgid: StdMutex::new(pgid),
        });
        if let Ok(mut controls) = self.controls.lock() {
            controls.insert(id.clone(), Arc::clone(&control));
        } else {
            cleanup_failed_spawn(&mut child, pgid);
            if let Ok(mut snapshot) = self.sync_snapshot.write() {
                snapshot.remove(&id);
            }
            return Err(TerminalErr::Backend(
                "background control lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let context = MonitorContext {
            id: id.clone(),
            pgid,
            command: redacted_command,
            started,
            timeout_secs,
            max_output_bytes,
            secrets,
            infos: Arc::clone(&self.infos),
            sync_snapshot: Arc::clone(&self.sync_snapshot),
            controls: Arc::clone(&self.controls),
            completions: self.completions.clone(),
            control,
        };
        let infos = Arc::clone(&self.infos);
        let map_id = id.clone();
        runtime.spawn(async move {
            {
                let mut guard = infos.write().await;
                guard.insert(map_id, info);
                evict_finished_records(&mut guard);
            }
            monitor_process(child, stdout, stderr, context).await;
        });
        Ok(id)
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
    completions: broadcast::Sender<ProcessCompletionEvent>,
    control: Arc<KillControl>,
}

#[derive(Debug)]
struct KillControl {
    notify: Notify,
    kill_requested: AtomicBool,
    pgid: StdMutex<Option<u32>>,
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
    let capture = Arc::new(Mutex::new(SharedOutput::new(context.max_output_bytes)));
    let stdout_task = tokio::spawn(read_stream(
        stdout,
        Arc::clone(&capture),
        OutputStream::Stdout,
    ));
    let stderr_task = tokio::spawn(read_stream(
        stderr,
        Arc::clone(&capture),
        OutputStream::Stderr,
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
    let finished_at = Some(Utc::now());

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
        let sink = capture.lock().await;
        sink.finish()
    };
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
    let outcome = wait_for_child(child, &context.control, context.timeout_secs).await;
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
                kill_optional_process_group(context.pgid);
                if let Err(kill_error) = child.start_kill() {
                    tracing::debug!(
                        process_id = %context.id,
                        error = %context.secrets.redact(&kill_error.to_string()),
                        "failed to clean up background process after wait error"
                    );
                }
                let reaped = reap_child(child, &context.id, &context.secrets).await;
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
    control: &KillControl,
    timeout_secs: u64,
) -> WaitOutcome {
    let notified = control.notify.notified();
    tokio::pin!(notified);
    let deadline = tokio::time::sleep(Duration::from_secs(timeout_secs.clamp(1, MAX_TIMEOUT_SECS)));
    tokio::pin!(deadline);

    tokio::select! {
        result = child.wait() => WaitOutcome::Exited(result),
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
    kill_optional_process_group(pgid);
    if let Err(error) = child.start_kill() {
        tracing::debug!(
            process_id = %process_id,
            error = %secrets.redact(&error.to_string()),
            "failed to signal background process"
        );
    }
    reap_child(child, process_id, secrets).await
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

fn spawn_background_child(
    command: &str,
    cwd: &Path,
    cwd_fd: Option<&PinnedCwd>,
    env: &BTreeMap<String, String>,
) -> HermesResult<Child> {
    let spawn_cwd = resolve_spawn_cwd(Some(cwd), cwd_fd)?;
    let mut child_command = Command::new("sh");
    child_command
        .arg("-c")
        .arg(command)
        .stdin(Stdio::null())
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

    use chrono::Utc;
    use tempfile::tempdir;

    use super::{BackgroundProcessRegistry, MAX_RETAINED_FINISHED, evict_finished_records};
    use crate::types::{BackgroundProcessInfo, ExecRequest, ProcessState};

    fn finished_info(id: &str, started_at: chrono::DateTime<Utc>) -> BackgroundProcessInfo {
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
        let running_started = Utc::now() - chrono::Duration::hours(1);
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
        let base_started = Utc::now();
        for index in 0..MAX_RETAINED_FINISHED + 3 {
            let id = format!("finished-{index:03}");
            let offset = i64::try_from(index).unwrap();
            let started_at = base_started + chrono::Duration::milliseconds(offset);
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
}
