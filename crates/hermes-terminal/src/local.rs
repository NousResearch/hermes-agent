//! Local shell backend with bounded capture and deadline enforcement.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::Redactor;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinHandle};

use crate::bounded::{BoundedBuffer, TRUNCATION_MARKER, try_build_clean_env};
use crate::process_group::kill_optional_process_group;
use crate::types::{ExecOutput, ExecRequest, PinnedCwd, TerminalBackend, TerminalErr};

/// Default foreground command timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Hard upper bound on command timeouts in seconds (24 hours), matching `TerminalConfig`.
pub const MAX_TIMEOUT_SECS: u64 = 86_400;

/// Default maximum captured bytes combined across `stdout` and `stderr`.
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
    secrets: Option<Arc<SecretScope>>,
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
            secrets: None,
        }
    }

    /// Attach a secret scope used when redacting terminal diagnostic logs.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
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

    fn max_timeout_secs(&self) -> u64 {
        self.default_timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(self.default_max_output_bytes)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        let argv = vec!["sh".to_owned(), "-c".to_owned(), req.command.clone()];
        let cwd = req.cwd.as_deref().unwrap_or(self.default_cwd.as_path());
        let max_timeout = self.max_timeout_secs();
        let timeout_secs = req
            .timeout_secs
            .map_or(max_timeout, |requested| requested.clamp(1, max_timeout));
        let max_output_bytes = req
            .max_output_bytes
            .map_or(self.default_max_output_bytes, |requested| {
                requested.min(self.default_max_output_bytes)
            });
        let secrets = RedactScopes::new(req.secrets.clone(), self.secrets.clone());
        run_argv_with_options(
            &argv,
            RunOptions {
                cwd: Some(cwd),
                cwd_fd: req.cwd_fd.as_ref(),
                env: &req.env,
                timeout_secs,
                max_output_bytes,
                backend_label: "local",
                secrets: &secrets,
            },
        )
        .await
    }
}

/// Parameters controlling one foreground `argv` execution.
pub(crate) struct RunOptions<'a> {
    pub(crate) cwd: Option<&'a Path>,
    pub(crate) cwd_fd: Option<&'a PinnedCwd>,
    pub(crate) env: &'a BTreeMap<String, String>,
    pub(crate) timeout_secs: u64,
    pub(crate) max_output_bytes: usize,
    pub(crate) backend_label: &'a str,
    pub(crate) secrets: &'a RedactScopes,
}

/// Run a complete argv with piped, bounded output capture and a hard deadline.
///
/// The first element of `argv` is the executable and the remaining elements are
/// passed without shell interpretation. `timeout_secs` is clamped to
/// `1..=MAX_TIMEOUT_SECS` and `max_output_bytes` is shared across combined
/// `stdout` and `stderr`.
pub(crate) async fn run_argv_with_options(
    argv: &[String],
    options: RunOptions<'_>,
) -> HermesResult<ExecOutput> {
    let (program, program_args) = argv
        .split_first()
        .ok_or_else(|| TerminalErr::InvalidRequest("empty argv".to_owned()))?;

    let joined = argv.join(" ");
    let redacted_command = options.secrets.redact(&joined);
    let cwd_preview = options
        .cwd
        .map_or_else(|| "<default>".to_owned(), |path| path.display().to_string());
    tracing::debug!(
        backend = options.backend_label,
        command = %char_preview(&redacted_command, 256),
        cwd = %options.secrets.redact(&cwd_preview),
        "starting terminal process"
    );

    let mut child = spawn_with_pipes(program, program_args, &options)?;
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

    let capture = Arc::new(Mutex::new(SharedOutput::new(options.max_output_bytes)));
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
    cleanup.track_readers(&stdout_task, &stderr_task);

    let started = Instant::now();
    let timeout_secs = options.timeout_secs.clamp(1, MAX_TIMEOUT_SECS);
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
                    backend = options.backend_label,
                    error = %options.secrets.redact(&error.to_string()),
                    "failed while waiting for terminal process"
                );
                return Err(TerminalErr::Io(error).into());
            }
            Err(_) => {
                tracing::warn!(
                    backend = options.backend_label,
                    timeout_secs,
                    "terminal process exceeded its deadline and is being killed"
                );
                kill_optional_process_group(pgid);
                if let Err(error) = child.start_kill() {
                    tracing::debug!(
                        backend = options.backend_label,
                        error = %options.secrets.redact(&error.to_string()),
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

    let (stdout, stderr, truncated) = {
        let sink = capture.lock().await;
        sink.finish()
    };
    let exit_code = exit_status
        .as_ref()
        .and_then(std::process::ExitStatus::code)
        .unwrap_or(-1);

    tracing::debug!(
        backend = options.backend_label,
        exit_code,
        timed_out,
        duration_ms,
        truncated,
        "terminal process finished"
    );

    Ok(ExecOutput {
        exit_code,
        stdout,
        stderr,
        truncated,
        timed_out,
        duration_ms,
    })
}

/// Spawn an argv with null stdin, piped output, a clean environment, and
/// kill-on-drop semantics.
fn spawn_with_pipes(
    program: &str,
    program_args: &[String],
    options: &RunOptions<'_>,
) -> HermesResult<Child> {
    let spawn_cwd = resolve_spawn_cwd(options.cwd, options.cwd_fd)?;
    let mut command = Command::new(program);
    command
        .args(program_args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .envs(try_build_clean_env(options.env)?);
    if let Some(directory) = spawn_cwd.as_ref() {
        command.current_dir(directory.path());
    }
    #[cfg(unix)]
    command.process_group(0);

    let child = command.spawn().map_err(|error| {
        tracing::warn!(
            backend = options.backend_label,
            error = %options.secrets.redact(&error.to_string()),
            "failed to spawn terminal process"
        );
        TerminalErr::from(error)
    })?;
    Ok(child)
}

/// Working-directory path passed to [`Command::current_dir`], owning any
/// `O_CLOEXEC` duplicate descriptor that must remain open until `spawn()` finishes.
pub(crate) struct SpawnCwd {
    path: PathBuf,
    #[cfg(target_os = "linux")]
    _guard: Option<std::os::fd::OwnedFd>,
}

impl SpawnCwd {
    fn from_path(path: PathBuf) -> Self {
        Self {
            path,
            #[cfg(target_os = "linux")]
            _guard: None,
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

/// Resolve the path passed to [`Command::current_dir`] while pinning any open
/// descriptor on Linux via `/proc/self/fd/<fd>`.
///
/// The caller must keep the returned [`SpawnCwd`] alive across `Command::spawn()`:
/// on Linux, `try_clone()` guarantees an `O_CLOEXEC` duplicate descriptor whose
/// `/proc/self/fd/<fd>` magic link jumps directly to the open directory's kernel
/// dentry before `execve` closes it, eliminating check-to-use symlink swaps and
/// FD leaks without requiring `unsafe` `pre_exec`.
pub(crate) fn resolve_spawn_cwd(
    cwd: Option<&Path>,
    cwd_fd: Option<&PinnedCwd>,
) -> HermesResult<Option<SpawnCwd>> {
    let Some(pinned) = cwd_fd else {
        return Ok(cwd.map(|path| SpawnCwd::from_path(path.to_path_buf())));
    };
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::{AsRawFd, OwnedFd};
        use std::os::unix::fs::MetadataExt;

        let cloned = pinned.fd().try_clone().map_err(TerminalErr::Io)?;
        let file = std::fs::File::from(cloned);
        let fd_meta = file.metadata().map_err(TerminalErr::Io)?;
        if !fd_meta.is_dir() {
            return Err(hermes_core::HermesError::Security(
                "pinned working directory descriptor is not a directory".to_owned(),
            ));
        }
        let cloned_fd = OwnedFd::from(file);
        let proc_path = PathBuf::from(format!("/proc/self/fd/{}", cloned_fd.as_raw_fd()));
        let proc_meta = std::fs::metadata(&proc_path).map_err(TerminalErr::Io)?;
        if !proc_meta.is_dir()
            || proc_meta.dev() != fd_meta.dev()
            || proc_meta.ino() != fd_meta.ino()
        {
            return Err(hermes_core::HermesError::Security(
                "pinned working directory descriptor no longer matches /proc/self/fd".to_owned(),
            ));
        }
        Ok(Some(SpawnCwd {
            path: proc_path,
            _guard: Some(cloned_fd),
        }))
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let cloned = pinned.fd().try_clone().map_err(TerminalErr::Io)?;
        let fd_meta = std::fs::File::from(cloned)
            .metadata()
            .map_err(TerminalErr::Io)?;
        if !fd_meta.is_dir() {
            return Err(hermes_core::HermesError::Security(
                "pinned working directory descriptor is not a directory".to_owned(),
            ));
        }
        Ok(cwd.map(|path| SpawnCwd::from_path(path.to_path_buf())))
    }
    #[cfg(not(unix))]
    {
        let _ = pinned;
        Ok(cwd.map(|path| SpawnCwd::from_path(path.to_path_buf())))
    }
}

/// Which child pipe produced an incoming chunk of bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputStream {
    Stdout,
    Stderr,
}

#[derive(Debug)]
struct StreamSlot {
    buffer: BoundedBuffer,
    claimed: usize,
    budget_truncated: bool,
}

impl StreamSlot {
    fn new(max_bytes: usize) -> Self {
        Self {
            buffer: BoundedBuffer::new(max_bytes),
            claimed: 0,
            budget_truncated: false,
        }
    }

    fn finish(&self) -> (String, bool) {
        let mut rendered = self.buffer.finish();
        let buffer_truncated = self.buffer.is_truncated();
        if self.budget_truncated && !buffer_truncated {
            rendered.push_str(TRUNCATION_MARKER);
        }
        (rendered, buffer_truncated || self.budget_truncated)
    }
}

/// Combined byte-budgeted capture shared across `stdout` and `stderr`.
///
/// When only one stream writes, it may claim the full `max_bytes` budget and
/// preserve both head and tail. When both streams write, the sum of retained
/// payload bytes across both streams never exceeds `max_bytes`.
#[derive(Debug)]
pub(crate) struct SharedOutput {
    max_bytes: usize,
    remaining: usize,
    stdout: StreamSlot,
    stderr: StreamSlot,
}

impl SharedOutput {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            remaining: max_bytes,
            stdout: StreamSlot::new(max_bytes),
            stderr: StreamSlot::new(max_bytes),
        }
    }

    pub(crate) fn push(&mut self, stream: OutputStream, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let slot = match stream {
            OutputStream::Stdout => &mut self.stdout,
            OutputStream::Stderr => &mut self.stderr,
        };
        let granted = self.remaining.min(bytes.len());
        self.remaining = self.remaining.saturating_sub(granted);
        slot.claimed = slot.claimed.saturating_add(granted);

        if slot.claimed == self.max_bytes || granted == bytes.len() {
            slot.buffer.push(bytes);
        } else {
            if granted > 0 {
                slot.buffer
                    .push(trim_trailing_incomplete_utf8(&bytes[..granted]));
            }
            slot.budget_truncated = true;
        }
    }

    pub(crate) fn finish(&self) -> (String, String, bool) {
        let (stdout, stdout_truncated) = self.stdout.finish();
        let (stderr, stderr_truncated) = self.stderr.finish();
        (stdout, stderr, stdout_truncated || stderr_truncated)
    }
}

fn trim_trailing_incomplete_utf8(bytes: &[u8]) -> &[u8] {
    let len = bytes.len();
    let start = len.saturating_sub(4);
    for index in (start..len).rev() {
        let Some(&byte) = bytes.get(index) else {
            continue;
        };
        if byte & 0b1100_0000 == 0b1000_0000 {
            continue;
        }
        let expected = match byte {
            0x00..=0x7f => 1,
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 0,
        };
        if expected == 0 {
            return bytes;
        }
        if index + expected > len {
            return bytes.get(..index).unwrap_or_default();
        }
        return bytes;
    }
    bytes
}

/// Read a child output pipe into a shared bounded capture buffer.
pub(crate) async fn read_stream<R>(
    mut reader: R,
    capture: Arc<Mutex<SharedOutput>>,
    stream: OutputStream,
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
                sink.push(stream, &buffer[..read]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Zero, one, or two secret scopes applied when redacting terminal records.
#[derive(Debug, Clone, Default)]
pub(crate) struct RedactScopes {
    primary: Option<Arc<SecretScope>>,
    secondary: Option<Arc<SecretScope>>,
}

impl RedactScopes {
    pub(crate) fn new(
        primary: Option<Arc<SecretScope>>,
        secondary: Option<Arc<SecretScope>>,
    ) -> Self {
        let secondary = match (&primary, secondary) {
            (Some(first), Some(second)) if Arc::ptr_eq(first, &second) => None,
            (_, other) => other,
        };
        Self { primary, secondary }
    }

    pub(crate) fn redact(&self, text: &str) -> String {
        match (&self.primary, &self.secondary) {
            (None, None) => Redactor::redact_text(text, None),
            (Some(scope), None) | (None, Some(scope)) => {
                Redactor::redact_text(text, Some(scope.as_ref()))
            }
            (Some(first), Some(second)) => {
                let second_pass = second.redact(text);
                Redactor::redact_text(&second_pass, Some(first.as_ref()))
            }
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

/// Retain at most `max_chars` Unicode scalar values from a string.
pub(crate) fn char_preview(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
pub(crate) fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
