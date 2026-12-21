//! Local shell backend with bounded capture and deadline enforcement.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::Redactor;
use hermes_security::boundary::{BoundaryFacts, Knowledge, derive_boundary_facts};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tokio::task::{AbortHandle, JoinHandle};

use crate::bounded::{BoundedBuffer, TRUNCATION_MARKER, try_build_clean_env};
use crate::process_group::{kill_optional_process_group, wait_and_cleanup_group};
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

    /// Attach a secret scope used when redacting terminal output and diagnostic logs.
    #[must_use]
    pub fn with_secrets(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Return the configured fallback working directory.
    pub fn default_cwd(&self) -> &Path {
        &self.default_cwd
    }

    /// Boundary facts an approval card shows for this backend.
    ///
    /// The local backend runs in this process, so it sees the whole host
    /// filesystem with unrestricted network and availability is verified unless
    /// the caller explicitly marks a probe unavailable.
    #[must_use]
    pub fn boundary_facts(&self, available: Option<bool>) -> BoundaryFacts {
        let availability = crate::availability_from_probe(available).or(Some(Knowledge::Verified));
        derive_boundary_facts("local", None, false, availability)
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

    let capture = Arc::new(Mutex::new(SharedOutput::with_secrets(
        options.max_output_bytes,
        options.secrets.clone(),
    )));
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
    let (exit_status, timed_out) = match tokio::time::timeout(
        Duration::from_secs(timeout_secs),
        wait_and_cleanup_group(&mut child, pgid, || {}),
    )
    .await
    {
        Ok(Ok(status)) => {
            cleanup.child_reaped();
            (Some(status), false)
        }
        Ok(Err(error)) => {
            stdout_task.abort();
            stderr_task.abort();
            let live_pgid = child.id().filter(|&id| pgid == Some(id));
            if child.id().is_none() {
                cleanup.child_reaped();
            }
            kill_optional_process_group(live_pgid);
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
            let live_pgid = child.id().filter(|&id| pgid == Some(id));
            kill_optional_process_group(live_pgid);
            if let Err(error) = child.start_kill() {
                tracing::debug!(
                    backend = options.backend_label,
                    error = %options.secrets.redact(&error.to_string()),
                    "failed to signal timed-out terminal process"
                );
            }
            if child.id().is_none()
                || matches!(
                    tokio::time::timeout(REAP_GRACE, child.wait()).await,
                    Ok(Ok(_))
                )
            {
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
        let mut sink = capture.lock().await;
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
///
/// When a descriptor is pinned on any other platform this fails closed: the
/// child working directory could only come from an unpinned (TOCTOU-vulnerable)
/// path or, when `cwd` is `None`, silently inherit the parent process's working
/// directory, so the spawn is refused instead of falling back.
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
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pinned;
        Err(pinned_cwd_unsupported_platform_error())
    }
}

/// Fail-closed refusal for pinned working directories on platforms that cannot
/// pin `spawn()` to the opened descriptor without `/proc/self/fd` magic links.
///
/// Mirrors the descriptor-pinned execution contract already enforced by the
/// exec harness in `hermes-browser`: never silently fall back to an unpinned
/// path or the parent process's working directory.
#[cfg(any(not(target_os = "linux"), test))]
pub(crate) fn pinned_cwd_unsupported_platform_error() -> hermes_core::HermesError {
    hermes_core::HermesError::Security(
        "pinned working directory execution is unsupported on this platform without /proc/self/fd"
            .to_owned(),
    )
}

/// Which child pipe produced an incoming chunk of bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputStream {
    Stdout,
    Stderr,
}

#[derive(Debug)]
struct StreamBudget {
    buffer: BoundedBuffer,
    claimed: usize,
    written: usize,
    budget_truncated: bool,
}

impl StreamBudget {
    fn new(max_bytes: usize) -> Self {
        Self {
            buffer: BoundedBuffer::new(max_bytes),
            claimed: 0,
            written: 0,
            budget_truncated: false,
        }
    }

    const fn is_closed(&self, remaining: usize, max_bytes: usize) -> bool {
        self.claimed < max_bytes
            && remaining == 0
            && (self.budget_truncated || self.written >= self.claimed)
    }

    fn write_redacted(&mut self, remaining: &mut usize, max_bytes: usize, emitted: &[u8]) {
        if emitted.is_empty() {
            return;
        }
        if self.claimed == max_bytes {
            self.buffer.push(emitted);
            return;
        }
        if self.budget_truncated {
            return;
        }
        let headroom = self.claimed.saturating_sub(self.written);
        if emitted.len() > headroom {
            let extra_needed = emitted.len().saturating_sub(headroom);
            let extra = (*remaining).min(extra_needed);
            *remaining = remaining.saturating_sub(extra);
            self.claimed = self.claimed.saturating_add(extra);
            if self.claimed == max_bytes {
                self.buffer.push(emitted);
                return;
            }
        }
        let available = self.claimed.saturating_sub(self.written);
        if emitted.len() <= available {
            self.buffer.push(emitted);
            self.written = self.written.saturating_add(emitted.len());
        } else {
            if available > 0 {
                let prefix = trim_trailing_incomplete_utf8(&emitted[..available]);
                self.buffer.push(prefix);
                self.written = self.written.saturating_add(prefix.len());
            }
            self.budget_truncated = true;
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

#[derive(Debug)]
struct StreamSlot {
    budget: StreamBudget,
    redactor: RedactingStream,
}

impl StreamSlot {
    fn new(max_bytes: usize, secrets: RedactScopes) -> Self {
        Self {
            budget: StreamBudget::new(max_bytes),
            redactor: RedactingStream::new(secrets),
        }
    }

    fn finish(&mut self, remaining: &mut usize, max_bytes: usize) -> (String, bool) {
        let budget = &mut self.budget;
        self.redactor.finish(|emitted| {
            budget.write_redacted(remaining, max_bytes, emitted.as_bytes());
        });
        self.budget.finish()
    }
}

/// Combined byte-budgeted capture shared across `stdout` and `stderr`.
///
/// Incoming chunks are streamed through a bounded [`RedactingStream`] *before*
/// truncation so secrets straddling pipe-read or `max_bytes` boundaries are
/// replaced prior to dropping excess bytes.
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
    #[cfg(test)]
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self::with_secrets(max_bytes, RedactScopes::default())
    }

    pub(crate) fn with_secrets(max_bytes: usize, secrets: RedactScopes) -> Self {
        Self {
            max_bytes,
            remaining: max_bytes,
            stdout: StreamSlot::new(max_bytes, secrets.clone()),
            stderr: StreamSlot::new(max_bytes, secrets),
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
        if self.max_bytes == 0 {
            slot.budget.budget_truncated = true;
            return;
        }
        let granted = self.remaining.min(bytes.len());
        self.remaining = self.remaining.saturating_sub(granted);
        slot.budget.claimed = slot.budget.claimed.saturating_add(granted);
        if slot.budget.is_closed(self.remaining, self.max_bytes) {
            slot.budget.budget_truncated = true;
            slot.redactor.clear();
            return;
        }
        let budget = &mut slot.budget;
        let remaining = &mut self.remaining;
        let max_bytes = self.max_bytes;
        slot.redactor.push(bytes, |emitted| {
            budget.write_redacted(remaining, max_bytes, emitted.as_bytes());
            !budget.is_closed(*remaining, max_bytes)
        });
    }

    pub(crate) fn finish(&mut self) -> (String, String, bool) {
        let (stdout, stdout_truncated) = self.stdout.finish(&mut self.remaining, self.max_bytes);
        let (stderr, stderr_truncated) = self.stderr.finish(&mut self.remaining, self.max_bytes);
        (stdout, stderr, stdout_truncated || stderr_truncated)
    }
}

pub(crate) fn trim_trailing_incomplete_utf8(bytes: &[u8]) -> &[u8] {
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

    fn scan_properties(&self) -> SecretScanProperties {
        let mut props = SecretScanProperties::default();
        for scope in [&self.primary, &self.secondary].into_iter().flatten() {
            for key in scope.keys() {
                let Some(value) = scope.get(&key) else {
                    continue;
                };
                if value.len() < 6 {
                    continue;
                }
                props.max_len = props.max_len.max(value.len());
                props.has_multiline |= value.contains('\n');
                props.has_whitespace |= value.bytes().any(|byte| byte.is_ascii_whitespace());
            }
        }
        props
    }
}

/// Default trailing overlap retained across forced single-line redaction flushes.
///
/// Covers built-in credential shapes, long JWTs, RSA PEM keys, and process-env
/// fallback secrets even when a line carries no newline or whitespace boundary.
const DEFAULT_REDACT_OVERLAP: usize = 8 * 1024;

/// Hard upper bound on the trailing redaction overlap window per stream (64 KiB).
const MAX_REDACT_OVERLAP: usize = 64 * 1024;

/// Minimum pending bytes before a single incomplete line triggers an overflow flush.
const DEFAULT_REDACT_FLUSH_THRESHOLD: usize = 32 * 1024;

/// Maximum raw slice appended per iteration so oversized pushes stay bounded.
const REDACT_CHUNK_SIZE: usize = 8192;

/// Placeholder emitted by [`Redactor`] and [`SecretScope`].
const REDACTED_PLACEHOLDER: &str = "[REDACTED]";

#[derive(Debug, Default, Clone, Copy)]
struct SecretScanProperties {
    max_len: usize,
    has_multiline: bool,
    has_whitespace: bool,
}

/// Bounded-memory streaming redactor applied *before* output truncation.
///
/// Complete lines are redacted as units (holding open PEM blocks and dangling
/// assignment/bearer prefixes until closed when possible). Single lines that
/// exceed the flush threshold are flushed in bounded steps while retaining a
/// trailing overlap window of `max(DEFAULT_REDACT_OVERLAP, longest_secret_len)`
/// capped at [`MAX_REDACT_OVERLAP`] so secrets straddling chunk or byte-budget
/// boundaries are redacted prior to truncation without unbounded buffering.
#[derive(Debug)]
pub(crate) struct RedactingStream {
    secrets: RedactScopes,
    overlap_bytes: usize,
    flush_threshold: usize,
    has_multiline_secret: bool,
    has_whitespace_secret: bool,
    pending: Vec<u8>,
    in_redacted_token: bool,
}

impl RedactingStream {
    pub(crate) fn new(secrets: RedactScopes) -> Self {
        let props = secrets.scan_properties();
        let overlap_bytes = DEFAULT_REDACT_OVERLAP
            .max(props.max_len)
            .min(MAX_REDACT_OVERLAP);
        let flush_threshold = overlap_bytes
            .saturating_mul(2)
            .max(DEFAULT_REDACT_FLUSH_THRESHOLD);
        Self {
            secrets,
            overlap_bytes,
            flush_threshold,
            has_multiline_secret: props.has_multiline,
            has_whitespace_secret: props.has_whitespace,
            pending: Vec::new(),
            in_redacted_token: false,
        }
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.pending.shrink_to_fit();
        self.in_redacted_token = false;
    }

    /// Feed raw bytes into the stream, invoking `emit` with already-redacted
    /// UTF-8 slices. Returning `false` from `emit` stops further processing and
    /// releases the internal staging buffer immediately.
    pub(crate) fn push(&mut self, bytes: &[u8], mut emit: impl FnMut(&str) -> bool) {
        for mut sub in bytes.chunks(REDACT_CHUNK_SIZE) {
            if self.in_redacted_token {
                let Some(delim) = sub
                    .iter()
                    .position(|byte| byte.is_ascii_whitespace() || matches!(*byte, b'\'' | b'"'))
                else {
                    continue;
                };
                self.in_redacted_token = false;
                sub = &sub[delim..];
            }
            self.pending.extend_from_slice(sub);
            if !self.flush_newline(&mut emit) || !self.flush_overflow(&mut emit) {
                self.clear();
                return;
            }
        }
    }

    /// Redact and emit any remaining buffered bytes at end-of-stream.
    pub(crate) fn finish(&mut self, mut emit: impl FnMut(&str)) {
        if self.pending.is_empty() {
            self.in_redacted_token = false;
            return;
        }
        let redacted = self.finish_preview();
        self.clear();
        if !redacted.is_empty() {
            emit(&redacted);
        }
    }

    /// Redact any remaining buffered bytes without consuming them.
    pub(crate) fn finish_preview(&self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let raw = String::from_utf8_lossy(&self.pending);
        self.secrets.redact(&raw)
    }

    fn flush_newline(&mut self, emit: &mut impl FnMut(&str) -> bool) -> bool {
        if self.has_multiline_secret {
            return true;
        }
        let Some(last_nl) = self.pending.iter().rposition(|&byte| byte == b'\n') else {
            return true;
        };
        let mut cut = last_nl.saturating_add(1);
        let mut pem_clear_above = usize::MAX;
        while cut > 0 {
            if cut < pem_clear_above {
                match pem_status(&self.pending[..cut]) {
                    PemStatus::ClearAbove(floor) => pem_clear_above = floor,
                    PemStatus::Unclosed(begin) => {
                        let Some(prev_nl) = self.pending[..begin]
                            .iter()
                            .rposition(|&byte| byte == b'\n')
                        else {
                            return true;
                        };
                        cut = prev_nl.saturating_add(1);
                        pem_clear_above = usize::MAX;
                        continue;
                    }
                }
            }
            if let Some(prefix_start) = pending_secret_prefix_start(&self.pending[..cut]) {
                let Some(prev_nl) = self.pending[..prefix_start]
                    .iter()
                    .rposition(|&byte| byte == b'\n')
                else {
                    return true;
                };
                cut = prev_nl.saturating_add(1);
                continue;
            }
            let prefix = String::from_utf8_lossy(&self.pending[..cut]);
            let redacted = self.secrets.redact(&prefix);
            self.pending.drain(..cut);
            return redacted.is_empty() || emit(&redacted);
        }
        true
    }

    fn flush_overflow(&mut self, emit: &mut impl FnMut(&str) -> bool) -> bool {
        if self.pending.len() < self.flush_threshold {
            return true;
        }
        let valid_len = trim_trailing_incomplete_utf8(&self.pending).len();
        if valid_len == 0 {
            return true;
        }
        let trailing_utf8 = self.pending[valid_len..].to_vec();
        let text = String::from_utf8_lossy(&self.pending[..valid_len]).into_owned();
        let keep_start = text.floor_char_boundary(text.len().saturating_sub(self.overlap_bytes));

        if !self.has_whitespace_secret
            && let Some(cut) = find_safe_whitespace_cut(&text, keep_start, self.overlap_bytes)
        {
            let redacted = self.secrets.redact(&text[..cut]);
            self.replace_pending(&text.as_bytes()[cut..], &trailing_utf8);
            return redacted.is_empty() || emit(&redacted);
        }

        let raw_prefix = &text[..keep_start];
        let raw_tail = &text[keep_start..];
        let redacted = self.secrets.redact(&text);
        let tail_independent = redacted == text
            || (redacted.starts_with(raw_prefix)
                && redacted.get(keep_start..) == Some(self.secrets.redact(raw_tail).as_str()));
        if tail_independent {
            let keep_going = raw_prefix.is_empty() || emit(raw_prefix);
            self.replace_pending(raw_tail.as_bytes(), &trailing_utf8);
            return keep_going;
        }

        if has_trailing_redaction(&text, &redacted) {
            self.in_redacted_token = true;
        }
        let emit_len =
            redacted.floor_char_boundary(redacted.len().saturating_sub(self.overlap_bytes));
        let keep_going = emit_len == 0 || emit(&redacted[..emit_len]);
        self.replace_pending(&redacted.as_bytes()[emit_len..], &trailing_utf8);
        keep_going
    }

    fn replace_pending(&mut self, tail: &[u8], trailing_utf8: &[u8]) {
        self.pending.clear();
        self.pending.extend_from_slice(tail);
        self.pending.extend_from_slice(trailing_utf8);
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|win| win == needle)
}

fn rfind_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .rposition(|win| win == needle)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PemStatus {
    /// Every `-----BEGIN` in the slice is closed at or before the returned byte offset.
    ClearAbove(usize),
    /// The last `-----BEGIN` at the returned byte offset has no closing `-----END...-----`.
    Unclosed(usize),
}

fn pem_status(bytes: &[u8]) -> PemStatus {
    const BEGIN: &[u8] = b"-----BEGIN";
    const END: &[u8] = b"-----END";
    const DASHES: &[u8] = b"-----";

    let Some(begin) = rfind_bytes(bytes, BEGIN) else {
        return PemStatus::ClearAbove(0);
    };
    let after_begin = &bytes[begin..];
    if let Some(end) = find_bytes(after_begin, END) {
        let after_end = end.saturating_add(END.len());
        if let Some(close) = find_bytes(&after_begin[after_end..], DASHES) {
            let close_end = begin
                .saturating_add(after_end)
                .saturating_add(close)
                .saturating_add(DASHES.len());
            return PemStatus::ClearAbove(close_end);
        }
    }
    PemStatus::Unclosed(begin)
}

fn trim_end_ws_bytes(bytes: &[u8]) -> usize {
    let mut end = bytes.len();
    while end > 0 {
        let last = bytes[end - 1];
        if last.is_ascii() {
            if last.is_ascii_whitespace() {
                end -= 1;
                continue;
            }
            break;
        }
        let min_start = end.saturating_sub(4);
        let mut start = end - 1;
        while start > min_start && bytes[start] & 0b1100_0000 == 0b1000_0000 {
            start -= 1;
        }
        let Some(ch) = std::str::from_utf8(&bytes[start..end])
            .ok()
            .and_then(|slice| slice.chars().next_back())
        else {
            break;
        };
        if ch.is_whitespace() {
            end = start;
        } else {
            break;
        }
    }
    end
}

/// Return the starting byte offset of a trailing assignment/bearer prefix if
/// `bytes` ends with one that could continue onto the next chunk, without
/// allocating or scanning past the trailing whitespace and keyword.
fn pending_secret_prefix_start(bytes: &[u8]) -> Option<usize> {
    const KEYWORDS: &[&[u8]] = &[b"password", b"secret", b"token", b"api_key", b"bearer"];

    let trimmed_end = trim_end_ws_bytes(bytes);
    if trimmed_end == 0 {
        return None;
    }
    if matches!(bytes[trimmed_end - 1], b'=' | b':') {
        return Some(trimmed_end - 1);
    }
    let unquoted_end = if matches!(bytes[trimmed_end - 1], b'"' | b'\'') {
        trim_end_ws_bytes(&bytes[..trimmed_end - 1])
    } else {
        trimmed_end
    };
    if unquoted_end == 0 {
        return None;
    }
    if matches!(bytes[unquoted_end - 1], b'=' | b':') {
        return Some(unquoted_end - 1);
    }
    // Longest keyword is 8 bytes; scanning up to 9 bytes distinguishes longer words.
    let min_start = unquoted_end.saturating_sub(9);
    let mut word_start = unquoted_end;
    while word_start > min_start {
        let byte = bytes[word_start - 1];
        if byte.is_ascii_alphanumeric() || byte == b'_' {
            word_start -= 1;
        } else {
            break;
        }
    }
    let word = &bytes[word_start..unquoted_end];
    KEYWORDS
        .iter()
        .any(|keyword| word.eq_ignore_ascii_case(keyword))
        .then_some(word_start)
}

#[cfg(test)]
fn ends_with_pending_secret_prefix(text: &str) -> bool {
    pending_secret_prefix_start(text.as_bytes()).is_some()
}

fn find_safe_whitespace_cut(text: &str, keep_start: usize, overlap_bytes: usize) -> Option<usize> {
    let max_retained = overlap_bytes.saturating_add(overlap_bytes / 2);
    let min_cut = text.len().saturating_sub(max_retained).max(1);
    let bytes = text.as_bytes();
    let mut cut = keep_start.min(bytes.len());
    let mut pem_clear_above = usize::MAX;
    while cut >= min_cut {
        if cut < pem_clear_above {
            match pem_status(&bytes[..cut]) {
                PemStatus::ClearAbove(floor) => pem_clear_above = floor,
                PemStatus::Unclosed(begin) => {
                    cut = begin;
                    pem_clear_above = usize::MAX;
                    continue;
                }
            }
        }
        if !bytes[cut - 1].is_ascii_whitespace() {
            cut -= 1;
            continue;
        }
        if let Some(prefix_start) = pending_secret_prefix_start(&bytes[..cut]) {
            cut = prefix_start;
            continue;
        }
        return Some(cut);
    }
    None
}

fn has_trailing_redaction(raw: &str, redacted: &str) -> bool {
    redacted.ends_with(REDACTED_PLACEHOLDER)
        && !raw.ends_with(REDACTED_PLACEHOLDER)
        && !raw.ends_with(['"', '\''])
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use hermes_core::{HermesError, SecretScope};
    use hermes_security::boundary::{Knowledge, NetworkPolicy};
    use tempfile::tempdir;

    use super::{
        DEFAULT_REDACT_OVERLAP, LocalTerminal, OutputStream, RedactScopes, RedactingStream,
        SharedOutput, ends_with_pending_secret_prefix, pinned_cwd_unsupported_platform_error,
        resolve_spawn_cwd,
    };
    use crate::bounded::TRUNCATION_MARKER;
    #[cfg(unix)]
    use crate::types::PinnedCwd;
    use crate::types::{ExecRequest, TerminalBackend};

    fn scope_with(key: &str, value: &str) -> RedactScopes {
        let mut scope = SecretScope::in_memory();
        scope.set(key, value).unwrap();
        RedactScopes::new(Some(Arc::new(scope)), None)
    }

    #[test]
    fn local_boundary_facts_are_in_process_and_unrestricted() {
        let terminal = LocalTerminal::new("/host/proj");

        let facts = terminal.boundary_facts(None);
        assert_eq!(facts.env_type, "local");
        assert_eq!(facts.availability, Knowledge::Verified);
        assert_eq!(facts.network, NetworkPolicy::Unrestricted);
        assert_eq!(facts.mounts.len(), 1);
        assert_eq!(facts.mounts[0].target, "/");
        assert!(!facts.host_access);

        assert_eq!(
            terminal.boundary_facts(Some(true)).availability,
            Knowledge::Verified
        );
        let unavailable = terminal.boundary_facts(Some(false));
        assert_eq!(unavailable.availability, Knowledge::Unavailable);
        assert!(
            unavailable
                .notes
                .iter()
                .any(|note| note.contains("will not run elsewhere"))
        );
    }

    #[test]
    fn shared_output_redacts_secret_straddling_budget_and_chunks() {
        let secret = "Z9q-super-secret-token-7741";
        let scopes = scope_with("API_SECRET", secret);

        // Single-stream head+tail: secret straddles max_bytes (20) and chunks.
        let mut single = SharedOutput::with_secrets(20, scopes.clone());
        single.push(OutputStream::Stdout, b"012345678901234Z9q-super");
        single.push(OutputStream::Stdout, b"-secret-token-7741");
        let (stdout, stderr, truncated) = single.finish();
        assert!(truncated);
        assert_eq!(stderr.len(), 0);
        assert!(!stdout.contains("Z9q"));
        assert!(!stdout.contains("super"));
        assert!(!stdout.contains("7741"));
        assert!(stdout.contains("[REDACTED]"));
        assert!(stdout.replace(TRUNCATION_MARKER, "").len() <= 20);

        // Interleaved stdout + stderr: secret straddles stdout's claimed 10-byte cap.
        let mut interleaved = SharedOutput::with_secrets(14, scopes);
        interleaved.push(OutputStream::Stdout, b"123456Z9q-");
        interleaved.push(OutputStream::Stderr, b"ERR!");
        interleaved.push(OutputStream::Stdout, b"super-secret-token-7741");
        let (stdout, stderr, truncated) = interleaved.finish();
        assert!(truncated);
        assert!(!stdout.contains("Z9q"));
        assert!(!stdout.contains("super"));
        assert!(!stdout.contains("7741"));
        assert_eq!(stderr, "ERR!");
        assert!(
            stdout.replace(TRUNCATION_MARKER, "").len()
                + stderr.replace(TRUNCATION_MARKER, "").len()
                <= 14
        );
    }

    #[test]
    fn redacting_stream_handles_regex_patterns_unicode_and_oversized_lines() {
        let secret = "K8m-boundary-secret-99123";
        let mut stream = RedactingStream::new(scope_with("BOUNDARY", secret));
        let mut emitted = String::new();
        let mut payload = vec![b'A'; 32 * 1024 - 8];
        payload.extend_from_slice(secret.as_bytes());
        payload.extend_from_slice(b" ");
        payload.extend_from_slice(&vec![b'B'; 40 * 1024]);
        payload.extend_from_slice(b"password=hunter2_secret_value");
        payload.extend_from_slice(&vec![b'C'; 4 * 1024]);
        payload.push(b'\n');

        let mut peak_pending = 0_usize;
        for chunk in payload.chunks(4096) {
            stream.push(chunk, |part| {
                emitted.push_str(part);
                true
            });
            peak_pending = peak_pending.max(stream.pending.len());
        }
        stream.finish(|part| emitted.push_str(part));

        assert!(
            peak_pending < stream.flush_threshold,
            "pending buffer exceeded threshold: {peak_pending} >= {}",
            stream.flush_threshold
        );
        assert!(!emitted.contains("K8m"));
        assert!(!emitted.contains("99123"));
        assert!(!emitted.contains("hunter2_secret_value"));
        assert!(emitted.contains("password=[REDACTED]"));

        // Long unbroken `sk-` token across forced overflow flushes does not leak tail.
        let mut token_stream = RedactingStream::new(RedactScopes::default());
        let mut token_out = String::new();
        token_stream.push(b"sk-", |part| {
            token_out.push_str(part);
            true
        });
        let body = vec![b'x'; 70 * 1024];
        token_stream.push(&body, |part| {
            token_out.push_str(part);
            true
        });
        token_stream.push(b" tail-marker\n", |part| {
            token_out.push_str(part);
            true
        });
        token_stream.finish(|part| token_out.push_str(part));
        assert_eq!(token_out, "[REDACTED] tail-marker\n");

        // Secret longer than DEFAULT_REDACT_OVERLAP scales overlap dynamically.
        let long_secret = format!("LONGSECRET_{}", "S".repeat(DEFAULT_REDACT_OVERLAP + 2048));
        let mut long_stream = RedactingStream::new(scope_with("LONG", &long_secret));
        let mut long_out = String::new();
        let mut long_payload = vec![b'Z'; 40 * 1024];
        long_payload.extend_from_slice(long_secret.as_bytes());
        long_payload.extend_from_slice(b"Z");
        long_stream.push(&long_payload, |part| {
            long_out.push_str(part);
            true
        });
        long_stream.finish(|part| long_out.push_str(part));
        assert!(!long_out.contains("LONGSECRET_"));
        assert!(long_out.contains("[REDACTED]"));

        // Non-ASCII character and quote-with-space before a keyword stay safe.
        assert!(ends_with_pending_secret_prefix("cléépassword\n"));
        assert!(ends_with_pending_secret_prefix("password:\n"));
        assert!(ends_with_pending_secret_prefix("\"password \"\n"));
        assert!(ends_with_pending_secret_prefix("password = \"  \n"));
        assert!(!ends_with_pending_secret_prefix("clééok\n"));
    }

    #[test]
    fn redacting_stream_stays_linear_on_adversarial_colons_and_unclosed_pem() {
        use std::time::{Duration, Instant};

        // Quoted keyword with trailing space before newline stays held and redacts.
        let mut quoted = RedactingStream::new(RedactScopes::default());
        let mut quoted_out = String::new();
        quoted.push(b"\"password \"\n", |part| {
            quoted_out.push_str(part);
            true
        });
        assert_eq!(quoted_out.len(), 0);
        quoted.push(b": hunter2_secret\n", |part| {
            quoted_out.push_str(part);
            true
        });
        quoted.finish(|part| quoted_out.push_str(part));
        assert!(!quoted_out.contains("hunter2_secret"));
        assert!(quoted_out.contains("[REDACTED]"));

        // Invalid UTF-8 prefix + 16,384 `:\n` lines must not trigger quadratic copies.
        let started = Instant::now();
        let mut colons = Vec::with_capacity(1 + 2 * 16_384 + 32);
        colons.push(0xff);
        for _ in 0..16_384 {
            colons.extend_from_slice(b":\n");
        }
        colons.extend_from_slice(b"sk-colon-secret-1234567890\n");
        let mut colon_stream = RedactingStream::new(RedactScopes::default());
        let mut colon_out = String::new();
        let mut peak_pending = 0_usize;
        for chunk in colons.chunks(4096) {
            colon_stream.push(chunk, |part| {
                colon_out.push_str(part);
                true
            });
            peak_pending = peak_pending.max(colon_stream.pending.len());
        }
        colon_stream.finish(|part| colon_out.push_str(part));
        assert!(peak_pending < colon_stream.flush_threshold);
        assert!(colon_out.contains('\u{fffd}'));
        assert!(!colon_out.contains("sk-colon-secret-1234567890"));
        assert!(colon_out.contains("[REDACTED]"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "colon stress took {:?}",
            started.elapsed()
        );

        // Unclosed PEM header followed by 16,384 `a ` tokens must stay linear and bounded.
        let started = Instant::now();
        let mut pem = b"-----BEGIN PRIVATE KEY-----\n".to_vec();
        for _ in 0..16_384 {
            pem.extend_from_slice(b"a ");
        }
        pem.extend_from_slice(b"sk-1234567890123456\n");
        let mut pem_stream = RedactingStream::new(RedactScopes::default());
        let mut pem_out = String::new();
        let mut pem_peak = 0_usize;
        for chunk in pem.chunks(4096) {
            pem_stream.push(chunk, |part| {
                pem_out.push_str(part);
                true
            });
            pem_peak = pem_peak.max(pem_stream.pending.len());
        }
        pem_stream.finish(|part| pem_out.push_str(part));
        assert!(pem_peak < pem_stream.flush_threshold);
        assert!(!pem_out.contains("sk-1234567890123456"));
        assert!(pem_out.contains("[REDACTED]"));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "unclosed PEM stress took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn redacting_stream_holds_pem_and_multiline_and_handles_zero_budget() {
        let mut stream = RedactingStream::new(RedactScopes::default());
        let mut out = String::new();
        let pem = concat!(
            "before\n",
            "-----BEGIN RSA PRIVATE KEY-----\n",
            "MIIEowIBAAKCAQEAsecretlineone\n",
            "MIIEowIBAAKCAQEAsecretlinetwo\n",
            "-----END RSA PRIVATE KEY-----\n",
            "after\n",
        );
        for chunk in pem.as_bytes().chunks(13) {
            stream.push(chunk, |part| {
                out.push_str(part);
                true
            });
        }
        stream.finish(|part| out.push_str(part));
        assert_eq!(out, "before\n[REDACTED]\nafter\n");

        let mut zero = SharedOutput::with_secrets(0, RedactScopes::default());
        zero.push(OutputStream::Stdout, b"sk-1234567890123456");
        let (stdout, stderr, truncated) = zero.finish();
        assert!(truncated);
        assert_eq!(stdout, TRUNCATION_MARKER);
        assert_eq!(stderr.len(), 0);
    }

    #[tokio::test]
    async fn local_execute_redacts_secrets_before_truncation() {
        let directory = tempdir().unwrap();
        let mut scope = SecretScope::in_memory();
        scope
            .set("LOCAL_API_KEY", "Q7x-local-secret-88210")
            .unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 24)
            .with_secrets(Arc::new(scope));
        let req = ExecRequest {
            command: "printf '01234567890123456789Q7x-local-secret-88210'".to_owned(),
            ..ExecRequest::default()
        };
        let output = terminal.execute(&req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert!(output.truncated);
        assert!(!output.stdout.contains("Q7x"));
        assert!(!output.stdout.contains("88210"));
        assert!(output.stdout.contains("[REDACTED]"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn local_normal_exit_kills_orphaned_grandchildren_without_reap_race() {
        use std::time::{Duration, Instant};

        let directory = tempdir().unwrap();
        let terminal = LocalTerminal::with_limits(directory.path().to_path_buf(), 5, 4096);
        let req = ExecRequest {
            command: "sleep 30 & echo $!; sleep 0.05; exit 0".to_owned(),
            ..ExecRequest::default()
        };
        let started = Instant::now();
        let output = tokio::time::timeout(Duration::from_secs(5), terminal.execute(&req))
            .await
            .expect("normal exit with grandchild holding stdout hung")
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(output.exit_code, 0);
        assert!(!output.timed_out);
        assert!(
            elapsed < Duration::from_secs(2),
            "expected prompt EOF after killing grandchild, took {elapsed:?}"
        );
        let pid = output.stdout.trim().parse::<u32>().unwrap();
        assert_pid_gone(pid).await;
    }

    #[cfg(unix)]
    async fn assert_pid_gone(pid: u32) {
        use std::time::Duration;

        let raw = i32::try_from(pid).unwrap();
        let target = rustix::process::Pid::from_raw(raw).unwrap();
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
        panic!("grandchild process {pid} survived leader exit");
    }

    #[test]
    fn resolve_spawn_cwd_without_descriptor_keeps_unpinned_path_fallback() {
        let path = Path::new("/resolve-spawn-cwd-unpinned-probe");
        let Some(resolved) =
            resolve_spawn_cwd(Some(path), None).expect("unpinned resolution must not fail")
        else {
            panic!("unpinned resolution must keep the explicit path");
        };
        assert_eq!(resolved.path(), path);
    }

    #[test]
    fn pinned_cwd_unsupported_platform_error_is_a_security_refusal() {
        let HermesError::Security(message) = pinned_cwd_unsupported_platform_error() else {
            panic!("pinned working directories must refuse with a security error");
        };
        assert_eq!(
            message,
            "pinned working directory execution is unsupported on this platform without /proc/self/fd"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::used_underscore_binding)]
    fn resolve_spawn_cwd_pins_descriptor_even_without_explicit_path() {
        use std::os::fd::{AsRawFd, OwnedFd};
        use std::os::unix::fs::MetadataExt;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let pinned = PinnedCwd::from_fd(descriptor);

        let Some(resolved) = resolve_spawn_cwd(None, Some(&pinned))
            .expect("Linux must resolve pinned descriptors via /proc/self/fd")
        else {
            panic!("pinned descriptor must not fall back to the parent working directory");
        };

        let Some(guard) = resolved._guard.as_ref() else {
            panic!("cloned descriptor guard must stay alive across spawn()");
        };
        let proc_path = resolved.path();
        assert_eq!(
            proc_path,
            Path::new(&format!("/proc/self/fd/{}", guard.as_raw_fd()))
        );

        let proc_meta = std::fs::metadata(proc_path).unwrap();
        let dir_meta = std::fs::metadata(directory.path()).unwrap();
        assert_eq!(proc_meta.dev(), dir_meta.dev());
        assert_eq!(proc_meta.ino(), dir_meta.ino());
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    #[test]
    fn resolve_spawn_cwd_fails_closed_when_pinning_is_unsupported() {
        use std::os::fd::OwnedFd;

        let directory = tempdir().unwrap();
        let descriptor = OwnedFd::from(std::fs::File::open(directory.path()).unwrap());
        let pinned = PinnedCwd::from_fd(descriptor);

        for cwd in [None, Some(directory.path())] {
            let Err(HermesError::Security(message)) = resolve_spawn_cwd(cwd, Some(&pinned)) else {
                panic!("pinned descriptor must fail closed instead of spawning unpinned");
            };
            assert_eq!(
                message,
                "pinned working directory execution is unsupported on this platform without /proc/self/fd"
            );
        }
    }
}
