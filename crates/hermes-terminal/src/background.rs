//! Background process registry with bounded output and completion broadcasts.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock as StdRwLock};
use std::time::{Duration, Instant};

use chrono::Utc;
use hermes_core::HermesResult;
use tokio::process::{Child, ChildStderr, ChildStdout, Command};
use tokio::sync::{Mutex, Notify, RwLock, broadcast};

use crate::bounded::{BoundedBuffer, build_clean_env};
use crate::local::{
    DEFAULT_MAX_OUTPUT_BYTES, char_preview, duration_millis, read_stream, redact_for_log,
};
use crate::types::{
    BackgroundProcessInfo, ExecRequest, ProcessCompletionEvent, ProcessState, TerminalErr,
};

/// Grace period used to drain background output readers after process exit.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Default broadcast capacity for completion events.
const DEFAULT_BROADCAST_CAPACITY: usize = 128;

/// Maximum number of completed process records retained in registry history.
const MAX_RETAINED_FINISHED: usize = 128;

/// Registry managing long-running background shell processes.
pub struct BackgroundProcessRegistry {
    /// Async source-of-truth snapshots maintained by monitor tasks.
    infos: Arc<RwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    /// Synchronous mirror backing the lock-free-in-async-context `list`/`get` API.
    sync_snapshot: Arc<StdRwLock<BTreeMap<String, BackgroundProcessInfo>>>,
    controls: Arc<StdMutex<BTreeMap<String, Arc<KillControl>>>>,
    completions: broadcast::Sender<ProcessCompletionEvent>,
    default_cwd: PathBuf,
    default_max_output_bytes: usize,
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
            default_max_output_bytes,
        }
    }

    /// Spawn a background shell process and return its generated identifier.
    pub fn spawn(&self, req: ExecRequest) -> HermesResult<String> {
        let ExecRequest {
            command,
            cwd,
            timeout_secs,
            env,
            max_output_bytes,
        } = req;
        if command.trim().is_empty() {
            return Err(TerminalErr::InvalidRequest(
                "background command must not be empty".to_owned(),
            )
            .into());
        }

        let cwd = cwd.unwrap_or_else(|| self.default_cwd.clone());
        if !cwd.is_dir() {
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
        let max_output_bytes = max_output_bytes.unwrap_or(self.default_max_output_bytes);
        let id = uuid::Uuid::new_v4().to_string();
        let started_at = Utc::now();
        let started = Instant::now();

        tracing::debug!(
            process_id = %id,
            command = %char_preview(&redact_for_log(&command), 256),
            cwd = %redact_for_log(&cwd.display().to_string()),
            "spawning background process"
        );

        let mut child = spawn_background_child(&command, &cwd, &env).map_err(|error| {
            tracing::warn!(
                process_id = %id,
                error = %redact_for_log(&error.to_string()),
                "failed to spawn background process"
            );
            TerminalErr::from(error)
        })?;

        let stdout = child.stdout.take().ok_or_else(|| {
            TerminalErr::Backend("background stdout pipe was not available".to_owned())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            TerminalErr::Backend("background stderr pipe was not available".to_owned())
        })?;

        let info = BackgroundProcessInfo {
            id: id.clone(),
            command: command.clone(),
            cwd: cwd.clone(),
            state: ProcessState::Running,
            started_at,
            finished_at: None,
            output_preview: String::new(),
        };
        if let Ok(mut snapshot) = self.sync_snapshot.write() {
            snapshot.insert(id.clone(), info.clone());
            evict_finished_records(&mut snapshot);
        } else {
            return Err(TerminalErr::Backend(
                "background registry lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let control = Arc::new(KillControl {
            notify: Notify::new(),
            kill_requested: AtomicBool::new(false),
        });
        if let Ok(mut controls) = self.controls.lock() {
            controls.insert(id.clone(), Arc::clone(&control));
        } else {
            return Err(TerminalErr::Backend(
                "background control lock was unavailable during spawn".to_owned(),
            )
            .into());
        }

        let context = MonitorContext {
            id: id.clone(),
            command,
            started,
            timeout_secs,
            max_output_bytes,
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
    command: String,
    started: Instant,
    timeout_secs: Option<u64>,
    max_output_bytes: usize,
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
    let stdout_capture = Arc::new(Mutex::new(BoundedBuffer::new(context.max_output_bytes)));
    let stderr_capture = Arc::new(Mutex::new(BoundedBuffer::new(context.max_output_bytes)));
    let stdout_task = tokio::spawn(read_stream(stdout, Arc::clone(&stdout_capture)));
    let stderr_task = tokio::spawn(read_stream(stderr, Arc::clone(&stderr_capture)));

    let state = wait_for_terminal_state(&mut child, &context).await;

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

    let stdout = {
        let capture = stdout_capture.lock().await;
        capture.finish()
    };
    let stderr = {
        let capture = stderr_capture.lock().await;
        capture.finish()
    };
    let combined = combine_output(&stdout, &stderr);
    let output_preview = char_preview(&combined, 1024);
    let output_tail = char_tail(&combined, 4096);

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
        command = %char_preview(&redact_for_log(&context.command), 256),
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

async fn wait_for_terminal_state(child: &mut Child, context: &MonitorContext) -> ProcessState {
    let outcome = wait_for_child(child, &context.control, context.timeout_secs).await;
    match outcome {
        WaitOutcome::Exited(result) => match result {
            Ok(status) if !context.control.kill_requested.load(Ordering::SeqCst) => {
                ProcessState::Exited {
                    exit_code: status.code().unwrap_or(-1),
                }
            }
            Ok(_) => ProcessState::Killed,
            Err(error) => {
                tracing::warn!(
                    process_id = %context.id,
                    error = %redact_for_log(&error.to_string()),
                    "failed while waiting for background process"
                );
                if let Err(kill_error) = child.start_kill() {
                    tracing::debug!(
                        process_id = %context.id,
                        error = %redact_for_log(&kill_error.to_string()),
                        "failed to clean up background process after wait error"
                    );
                }
                let _ = child.wait().await;
                ProcessState::Exited { exit_code: -1 }
            }
        },
        WaitOutcome::KillRequested => {
            terminate_child(child, &context.id).await;
            ProcessState::Killed
        }
        WaitOutcome::Deadline => {
            terminate_child(child, &context.id).await;
            if context.control.kill_requested.load(Ordering::SeqCst) {
                ProcessState::Killed
            } else {
                ProcessState::TimedOut
            }
        }
    }
}

async fn wait_for_child(
    child: &mut Child,
    control: &KillControl,
    timeout_secs: Option<u64>,
) -> WaitOutcome {
    let notified = control.notify.notified();
    tokio::pin!(notified);
    let deadline = async move {
        if let Some(seconds) = timeout_secs {
            tokio::time::sleep(Duration::from_secs(seconds.max(1))).await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    tokio::pin!(deadline);

    tokio::select! {
        result = child.wait() => WaitOutcome::Exited(result),
        () = &mut notified => WaitOutcome::KillRequested,
        () = &mut deadline => WaitOutcome::Deadline,
    }
}

async fn terminate_child(child: &mut Child, process_id: &str) {
    if let Err(error) = child.start_kill() {
        tracing::debug!(
            process_id = %process_id,
            error = %redact_for_log(&error.to_string()),
            "failed to signal background process"
        );
    }
    let _ = child.wait().await;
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
    env: &BTreeMap<String, String>,
) -> std::io::Result<Child> {
    let mut child_command = Command::new("sh");
    child_command
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(build_clean_env(env));
    child_command.spawn()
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
