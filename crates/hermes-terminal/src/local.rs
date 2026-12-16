//! Local shell backend with bounded capture and deadline enforcement.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesResult, TerminalBackendKind};
use hermes_security::Redactor;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinHandle};

use crate::bounded::{BoundedBuffer, try_build_clean_env};
use crate::process_group::kill_optional_process_group;
use crate::types::{ExecOutput, ExecRequest, TerminalBackend, TerminalErr};

/// Default foreground command timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Default maximum captured bytes per output stream.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Grace period used to drain output readers after a child reaches a terminal state.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Maximum time spent reaping a child after its process group is killed.
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Last-resort cleanup for cancellation and early error returns.
#[derive(Debug)]
pub(crate) struct ChildCleanupGuard {
    pgid: Option<u32>,
    stdout_abort: Option<AbortHandle>,
    stderr_abort: Option<AbortHandle>,
}

impl ChildCleanupGuard {
    pub(crate) fn new(pgid: Option<u32>) -> Self {
        Self {
            pgid,
            stdout_abort: None,
            stderr_abort: None,
        }
    }

    pub(crate) fn track_readers(
        &mut self,
        stdout_task: &JoinHandle<std::io::Result<()>>,
        stderr_task: &JoinHandle<std::io::Result<()>>,
    ) {
        self.stdout_abort = Some(stdout_task.abort_handle());
        self.stderr_abort = Some(stderr_task.abort_handle());
    }

    pub(crate) fn child_reaped(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ChildCleanupGuard {
    fn drop(&mut self) {
        kill_optional_process_group(self.pgid);
        if let Some(abort) = &self.stdout_abort {
            abort.abort();
        }
        if let Some(abort) = &self.stderr_abort {
            abort.abort();
        }
    }
}

/// Local-host terminal backend executing commands through `sh -c`.
#[allow(clippy::struct_field_names)]
#[derive(Debug, Clone)]
pub struct LocalTerminal {
    default_cwd: PathBuf,
    default_timeout_secs: u64,
    default_max_output_bytes: usize,
}

impl LocalTerminal {
    /// Create a local backend with default timeout and output bounds.
    pub fn new(default_cwd: impl Into<PathBuf>) -> Self {
        Self::with_limits(default_cwd, DEFAULT_TIMEOUT_SECS, DEFAULT_MAX_OUTPUT_BYTES)
    }

    /// Create a local backend with explicit defaults.
    pub fn with_limits(
        default_cwd: impl Into<PathBuf>,
        default_timeout_secs: u64,
        default_max_output_bytes: usize,
    ) -> Self {
        Self {
            default_cwd: default_cwd.into(),
            default_timeout_secs,
            default_max_output_bytes,
        }
    }

    /// Return the configured fallback working directory.
    pub fn default_cwd(&self) -> &Path {
        &self.default_cwd
    }
}

impl Default for LocalTerminal {
    fn default() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::new(cwd)
    }
}

#[async_trait]
impl TerminalBackend for LocalTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Local
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        let argv = vec!["sh".to_owned(), "-c".to_owned(), req.command.clone()];
        let cwd = req.cwd.as_deref().unwrap_or(self.default_cwd.as_path());
        let timeout_secs = req.timeout_secs.unwrap_or(self.default_timeout_secs);
        let max_output_bytes = req
            .max_output_bytes
            .unwrap_or(self.default_max_output_bytes);
        run_argv(
            &argv,
            Some(cwd),
            &req.env,
            timeout_secs,
            max_output_bytes,
            "local",
        )
        .await
    }
}

/// Run a complete argv with piped, bounded output capture and a hard deadline.
///
/// The first element of `argv` is the executable and the remaining elements are
/// passed without shell interpretation. `timeout_secs` is clamped to at least
/// one second so an accidental zero cannot create a busy timeout loop.
pub(crate) async fn run_argv(
    argv: &[String],
    cwd: Option<&Path>,
    env: &BTreeMap<String, String>,
    timeout_secs: u64,
    max_output_bytes: usize,
    backend_label: &str,
) -> HermesResult<ExecOutput> {
    let (program, program_args) = argv
        .split_first()
        .ok_or_else(|| TerminalErr::InvalidRequest("empty argv".to_owned()))?;

    let joined = argv.join(" ");
    let redacted_command = redact_for_log(&joined);
    let cwd_preview = cwd.map_or_else(|| "<default>".to_owned(), |path| path.display().to_string());
    tracing::debug!(
        backend = backend_label,
        command = %char_preview(&redacted_command, 256),
        cwd = %redact_for_log(&cwd_preview),
        "starting terminal process"
    );

    let mut child = spawn_with_pipes(program, program_args, cwd, env, backend_label)?;
    let pgid = child.id();
    let mut cleanup = ChildCleanupGuard::new(pgid);

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| TerminalErr::Backend("child stdout pipe was not available".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| TerminalErr::Backend("child stderr pipe was not available".to_owned()))?;

    let stdout_capture = Arc::new(Mutex::new(BoundedBuffer::new(max_output_bytes)));
    let stderr_capture = Arc::new(Mutex::new(BoundedBuffer::new(max_output_bytes)));
    let stdout_task = tokio::spawn(read_stream(stdout, Arc::clone(&stdout_capture)));
    let stderr_task = tokio::spawn(read_stream(stderr, Arc::clone(&stderr_capture)));
    cleanup.track_readers(&stdout_task, &stderr_task);

    let started = Instant::now();
    let timeout_secs = timeout_secs.max(1);
    let (exit_status, timed_out) =
        match tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait()).await {
            Ok(Ok(status)) => {
                cleanup.child_reaped();
                (Some(status), false)
            }
            Ok(Err(error)) => {
                stdout_task.abort();
                stderr_task.abort();
                kill_optional_process_group(pgid);
                let _ = child.start_kill();
                tracing::warn!(
                    backend = backend_label,
                    error = %redact_for_log(&error.to_string()),
                    "failed while waiting for terminal process"
                );
                return Err(TerminalErr::Io(error).into());
            }
            Err(_) => {
                tracing::warn!(
                    backend = backend_label,
                    timeout_secs,
                    "terminal process exceeded its deadline and is being killed"
                );
                kill_optional_process_group(pgid);
                if let Err(error) = child.start_kill() {
                    tracing::debug!(
                        backend = backend_label,
                        error = %redact_for_log(&error.to_string()),
                        "failed to signal timed-out terminal process"
                    );
                }
                if matches!(
                    tokio::time::timeout(REAP_GRACE, child.wait()).await,
                    Ok(Ok(_))
                ) {
                    cleanup.child_reaped();
                }
                stdout_task.abort();
                stderr_task.abort();
                tokio::task::yield_now().await;
                (None, true)
            }
        };

    let duration_ms = duration_millis(started.elapsed());
    drain_readers(stdout_task, stderr_task).await;

    let (stdout, stdout_truncated) = {
        let capture = stdout_capture.lock().await;
        (capture.finish(), capture.is_truncated())
    };
    let (stderr, stderr_truncated) = {
        let capture = stderr_capture.lock().await;
        (capture.finish(), capture.is_truncated())
    };
    let exit_code = exit_status
        .as_ref()
        .and_then(std::process::ExitStatus::code)
        .unwrap_or(-1);

    tracing::debug!(
        backend = backend_label,
        exit_code,
        timed_out,
        duration_ms,
        truncated = stdout_truncated || stderr_truncated,
        "terminal process finished"
    );

    Ok(ExecOutput {
        exit_code,
        stdout,
        stderr,
        truncated: stdout_truncated || stderr_truncated,
        timed_out,
        duration_ms,
    })
}

/// Spawn an argv with null stdin, piped output, a clean environment, and
/// kill-on-drop semantics.
fn spawn_with_pipes(
    program: &str,
    program_args: &[String],
    cwd: Option<&Path>,
    env: &BTreeMap<String, String>,
    backend_label: &str,
) -> HermesResult<Child> {
    let mut command = Command::new(program);
    command
        .args(program_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(try_build_clean_env(env)?);
    if let Some(directory) = cwd {
        command.current_dir(directory);
    }
    #[cfg(unix)]
    command.process_group(0);

    let child = command.spawn().map_err(|error| {
        tracing::warn!(
            backend = backend_label,
            error = %redact_for_log(&error.to_string()),
            "failed to spawn terminal process"
        );
        TerminalErr::from(error)
    })?;
    Ok(child)
}

/// Read a child output pipe into a shared bounded capture buffer.
pub(crate) async fn read_stream<R>(
    mut reader: R,
    capture: Arc<Mutex<BoundedBuffer>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let mut sink = capture.lock().await;
                sink.push(&buffer[..read]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Drain reader tasks for a bounded grace period, aborting any stragglers.
async fn drain_readers(
    stdout_task: JoinHandle<std::io::Result<()>>,
    stderr_task: JoinHandle<std::io::Result<()>>,
) {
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
}

/// Redact a log-bound string using the security crate's pattern redactor.
pub(crate) fn redact_for_log(text: &str) -> String {
    Redactor::redact_text(text, None)
}

/// Retain at most `max_chars` Unicode scalar values from a string.
pub(crate) fn char_preview(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
pub(crate) fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
