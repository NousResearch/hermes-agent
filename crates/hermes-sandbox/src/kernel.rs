//! Bounded multi-language code-execution kernel.
//!
//! [`CodeExecutionKernel`] executes untrusted snippets written in any
//! [`CodeLanguage`] inside an ephemeral session directory confined to a
//! workspace root. Every execution:
//!
//! - writes the snippet to a fresh per-session directory and invokes the
//!   language interpreter through argv only, never through `sh -c` string
//!   concatenation;
//! - gates execution on interpreter availability: a language whose
//!   interpreter does not resolve to an executable regular file on the
//!   effective `PATH` (an injected search list when the kernel was built
//!   with one, otherwise the ambient `PATH`) is rejected with a validation
//!   error naming both the language and the missing interpreter binary,
//!   before any session directory is created;
//! - rebuilds the child environment with
//!   [`hermes_terminal::build_clean_env`], additionally stripping caller
//!   supplied `PATH` overrides so environment entries cannot hijack
//!   interpreter or loader resolution;
//! - enforces a hard deadline, killing the interpreter on expiry;
//! - captures output through [`hermes_terminal::capture_bounded`] with a
//!   head-and-tail split and a strict raw-byte ceiling; and
//! - redacts secrets from both returned streams with
//!   [`hermes_security::Redactor`].
//!
//! Network isolation is declarative: [`KernelLimits::allow_network`] is
//! surfaced to operators and orchestration layers, while the kernel itself
//! never injects proxy or credential variables. Actual egress isolation must be
//! provided by the host sandbox runtime (container or namespace) executing
//! the kernel.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult, SecretScope, ensure_private_dir};
use hermes_security::Redactor;
use hermes_terminal::{build_clean_env, capture_bounded, kill_optional_process_group};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{ChildStdin, Command};
use tokio::task::{AbortHandle, JoinHandle};
use uuid::Uuid;

/// Maximum accepted snippet source size in bytes.
pub const MAX_CODE_BYTES: usize = 256 * 1024;

/// Maximum accepted standard input size in bytes.
pub const MAX_STDIN_BYTES: usize = MAX_CODE_BYTES;

/// Default per-stream output capture bound in bytes.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Default execution deadline in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;

/// Absolute ceiling on raw bytes retained per output stream before bounded
/// capture; bytes past the ceiling are drained but discarded so a snippet can
/// never wedge the kernel in an unbounded read loop.
const RAW_CAPTURE_CEILING: usize = 8 * 1024 * 1024;

/// Minimum trailing guard band (in bytes) dropped after redaction when a stream
/// overflowed [`RAW_CAPTURE_CEILING`], so a credential split across the raw
/// ceiling cannot leak an unredacted prefix.
const RAW_OVERFLOW_GUARD_BYTES: usize = 4096;

/// Directory created under the workspace root to hold per-session scratch
/// directories.
const SCRATCH_DIR_NAME: &str = "hermes-kernel-sessions";

/// Grace period for draining stream readers after a child reaches a terminal
/// state; readers still live afterwards (for example when the snippet left a
/// grandchild holding the pipe) are aborted.
const READER_DRAIN_GRACE: Duration = Duration::from_secs(1);

/// Languages the kernel can execute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeLanguage {
    /// Python 3 snippets executed with `python3`.
    #[default]
    Python,
    /// JavaScript snippets executed with `node`.
    #[serde(rename = "javascript")]
    JavaScript,
    /// Bash snippets executed with `bash`.
    Bash,
    /// POSIX shell snippets executed with `sh`.
    Sh,
    /// Single-file Rust snippets executed with `rust-script`.
    RustScript,
}

impl CodeLanguage {
    /// Every language supported by the kernel, in declaration order.
    pub const ALL: [CodeLanguage; 5] = [
        CodeLanguage::Python,
        CodeLanguage::JavaScript,
        CodeLanguage::Bash,
        CodeLanguage::Sh,
        CodeLanguage::RustScript,
    ];

    /// Interpreter executable used to run snippets of this language.
    #[must_use]
    pub const fn interpreter(self) -> &'static str {
        match self {
            CodeLanguage::Python => "python3",
            CodeLanguage::JavaScript => "node",
            CodeLanguage::Bash => "bash",
            CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rust-script",
        }
    }

    /// Snippet file extension (without leading dot) written into the session
    /// directory.
    #[must_use]
    pub const fn file_extension(self) -> &'static str {
        match self {
            CodeLanguage::Python => "py",
            CodeLanguage::JavaScript => "js",
            CodeLanguage::Bash | CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rs",
        }
    }

    /// Stable snake-case identifier matching the serde representation and the
    /// tool schema enum.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            CodeLanguage::Python => "python",
            CodeLanguage::JavaScript => "javascript",
            CodeLanguage::Bash => "bash",
            CodeLanguage::Sh => "sh",
            CodeLanguage::RustScript => "rust_script",
        }
    }

    /// Whether the interpreter for this language is present on the ambient
    /// `PATH`.
    #[must_use]
    pub fn is_available(self) -> bool {
        let path_value = std::env::var_os("PATH");
        self.is_available_on(path_value.as_deref())
    }

    /// Whether the interpreter for this language resolves to an existing
    /// executable regular file on `path_value`, a `PATH`-style search list.
    ///
    /// Passing `None` (no `PATH` to search) fails closed and reports every
    /// language as unavailable.
    #[must_use]
    pub fn is_available_on(self, path_value: Option<&OsStr>) -> bool {
        interpreter_available_on(self.interpreter(), path_value)
    }

    /// Validation error for invoking this language while its interpreter is
    /// unavailable, naming both the language and the missing binary.
    #[must_use]
    pub(crate) fn unavailable_interpreter_error(self) -> HermesError {
        HermesError::Validation(format!(
            "code execution for language '{}' is unavailable: interpreter binary '{}' \
             was not found as an executable file on PATH",
            self.slug(),
            self.interpreter()
        ))
    }
}

impl fmt::Display for CodeLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.slug())
    }
}

impl FromStr for CodeLanguage {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        for language in Self::ALL {
            if trimmed.eq_ignore_ascii_case(language.slug()) {
                return Ok(language);
            }
        }
        let expected: Vec<&str> = Self::ALL.iter().map(|language| language.slug()).collect();
        Err(format!(
            "unknown code language '{trimmed}'; expected one of {}",
            expected.join(", ")
        ))
    }
}

/// Resource and safety limits applied to every kernel execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLimits {
    /// Execution deadline ceiling in seconds; per-request values may only lower it.
    pub timeout_secs: u64,
    /// Maximum captured bytes per output stream before head-and-tail
    /// truncation; per-request values may only lower this ceiling.
    pub max_output_bytes: usize,
    /// Maximum accepted snippet size in bytes.
    pub max_code_bytes: usize,
    /// Whether snippets may reach the network. Declarative: egress isolation
    /// is enforced by the host sandbox runtime, not by the kernel process.
    pub allow_network: bool,
}

impl Default for KernelLimits {
    fn default() -> Self {
        Self {
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_code_bytes: MAX_CODE_BYTES,
            allow_network: false,
        }
    }
}

/// One snippet execution submitted to [`CodeExecutionKernel`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecutionRequest {
    /// Language the snippet is written in.
    pub language: CodeLanguage,
    /// Snippet source code written into the ephemeral session directory.
    pub code: String,
    /// Optional standard input delivered to the interpreter.
    pub stdin: Option<String>,
    /// Optional per-request deadline override in seconds.
    pub timeout_secs: Option<u64>,
    /// Optional per-request capture bound override in bytes.
    pub max_output_bytes: Option<usize>,
    /// Additional environment variables for the child. Loader hooks, shell
    /// startup hooks, and `PATH` overrides are always stripped.
    pub env: BTreeMap<String, String>,
}

/// Captured result of one kernel execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodeExecutionOutput {
    /// Captured standard output after bounded head-and-tail capture and
    /// secret redaction.
    pub stdout: String,
    /// Captured standard error after bounded capture and redaction; timeout
    /// and termination markers are appended here.
    pub stderr: String,
    /// Interpreter exit code, or `-1` when the process was killed or timed
    /// out.
    pub exit_code: i32,
    /// Wall-clock execution duration in milliseconds.
    pub duration_ms: u64,
    /// Whether either output stream exceeded the configured capture bound.
    pub truncated: bool,
    /// Language the snippet was executed as.
    pub language: CodeLanguage,
}

/// Ephemeral multi-language code-execution kernel.
///
/// Sessions are created inside `<workspace_root>/hermes-kernel-sessions` and
/// removed as soon as the execution returns; [`CodeExecutionKernel::shutdown`]
/// sweeps any directories left behind by interrupted runs.
pub struct CodeExecutionKernel {
    workspace_root: PathBuf,
    scratch_root: PathBuf,
    limits: KernelLimits,
    interpreter_path: Option<OsString>,
    active_sessions: Arc<Mutex<BTreeSet<PathBuf>>>,
}

impl CodeExecutionKernel {
    /// Create a kernel operating inside `workspace_root`.
    ///
    /// The session scratch directory is created eagerly so a misconfigured
    /// root fails at construction time instead of during the first snippet.
    pub fn new(workspace_root: impl Into<PathBuf>, limits: KernelLimits) -> HermesResult<Self> {
        let workspace_root = workspace_root.into();
        if workspace_root.as_os_str().is_empty() {
            return Err(HermesError::Validation(
                "kernel workspace root must not be an empty path".to_owned(),
            ));
        }
        let scratch_root = workspace_root.join(SCRATCH_DIR_NAME);
        ensure_private_kernel_dir(&scratch_root)?;
        Ok(Self {
            workspace_root,
            scratch_root,
            limits,
            interpreter_path: None,
            active_sessions: Arc::new(Mutex::new(BTreeSet::new())),
        })
    }

    /// Restrict interpreter availability checks to `path`, a `PATH`-style
    /// search list, instead of the ambient `PATH` read at call time.
    ///
    /// The kernel and every tool sharing it gate snippet execution on this
    /// exact search list, so the advertised languages, tool validation, and
    /// kernel validation can never disagree. Spawned snippet processes also
    /// run with `PATH` set to this search list (dropping empty and relative
    /// entries, which the gate never resolves on) on top of the rebuilt
    /// child environment from [`hermes_terminal::build_clean_env`], so the
    /// spawned interpreter resolves on the same list that passed the gate.
    #[must_use]
    pub fn with_interpreter_path(mut self, path: Option<OsString>) -> Self {
        self.interpreter_path = path;
        self
    }

    /// Effective `PATH` for interpreter availability: the value injected
    /// with [`CodeExecutionKernel::with_interpreter_path`] when present,
    /// otherwise the ambient `PATH` read at call time.
    #[must_use]
    pub fn effective_path(&self) -> Option<OsString> {
        self.interpreter_path
            .clone()
            .or_else(|| std::env::var_os("PATH"))
    }

    /// Workspace root confining all session directories.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Limits applied to executions that do not carry per-request overrides.
    #[must_use]
    pub fn limits(&self) -> &KernelLimits {
        &self.limits
    }

    /// Number of session directories currently registered as active.
    #[must_use]
    pub fn active_session_count(&self) -> usize {
        self.active_sessions
            .lock()
            .map_or(0, |sessions| sessions.len())
    }

    /// Validate and execute `request`, returning bounded output with built-in redaction.
    ///
    /// The snippet runs as `interpreter snippet.<ext>` inside a fresh session
    /// directory with a rebuilt environment and a hard deadline. On timeout
    /// the interpreter is killed, `exit_code` is `-1`, and a marker line is
    /// appended to `stderr`.
    pub async fn execute(
        &self,
        request: CodeExecutionRequest,
    ) -> HermesResult<CodeExecutionOutput> {
        self.execute_with_secrets(request, None).await
    }

    fn ensure_interpreter_available(&self, language: CodeLanguage) -> HermesResult<()> {
        let path = self.effective_path();
        if !language.is_available_on(path.as_deref()) {
            return Err(language.unavailable_interpreter_error());
        }
        Ok(())
    }

    /// Execute `request` and additionally redact values from `secrets` in captured output.
    pub async fn execute_with_secrets(
        &self,
        request: CodeExecutionRequest,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<CodeExecutionOutput> {
        let language = request.language;
        self.ensure_interpreter_available(language)?;
        let (timeout_secs, max_output_bytes) = self.resolve_limits(&request)?;
        let (session_dir, _session) = self.create_session()?;

        let file_name = format!("snippet.{}", language.file_extension());
        write_private_snippet(&session_dir.join(&file_name), request.code.as_bytes())?;

        let stdin_bytes = match request.stdin.as_deref() {
            Some(text) => text.as_bytes().to_vec(),
            None => Vec::new(),
        };
        let mut command = build_interpreter_command(
            language,
            &file_name,
            &session_dir,
            &request.env,
            self.interpreter_path.as_deref(),
            !stdin_bytes.is_empty(),
        );

        tracing::debug!(
            interpreter = language.interpreter(),
            timeout_secs,
            code_bytes = request.code.len(),
            allow_network = self.limits.allow_network,
            "starting code execution"
        );

        let started = Instant::now();
        let mut child = command.spawn().map_err(|error| {
            tracing::warn!(
                interpreter = language.interpreter(),
                error = %error,
                "failed to spawn code execution interpreter"
            );
            HermesError::Io(std::io::Error::other(format!(
                "failed to spawn interpreter '{}' for {} snippets: {error}",
                language.interpreter(),
                language.slug()
            )))
        })?;
        // Declared after `child` so `cleanup` drops first on cancellation,
        // signaling the process group before `child` can be reaped and
        // aborting all spawned stream tasks.
        let pgid = child
            .id()
            .filter(|&pid| i32::try_from(pid).is_ok_and(|raw| raw > 0));
        let mut cleanup = ChildCleanupGuard::new(pgid);

        let stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| HermesError::Tool("child stdout pipe was not available".to_owned()))?;
        let stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| HermesError::Tool("child stderr pipe was not available".to_owned()))?;
        let stdout_sink = Arc::new(Mutex::new(CapturedStream::default()));
        let stderr_sink = Arc::new(Mutex::new(CapturedStream::default()));
        let stdout_task = tokio::spawn(read_capped(
            stdout_pipe,
            RAW_CAPTURE_CEILING,
            Arc::clone(&stdout_sink),
        ));
        let stderr_task = tokio::spawn(read_capped(
            stderr_pipe,
            RAW_CAPTURE_CEILING,
            Arc::clone(&stderr_sink),
        ));
        let stdin_task = child
            .stdin
            .take()
            .map(|pipe| tokio::spawn(write_stdin(pipe, stdin_bytes)));
        cleanup.track_tasks(&stdout_task, &stderr_task, stdin_task.as_ref());

        let (exit_status, timed_out) =
            match tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait()).await {
                Ok(Ok(status)) => {
                    cleanup.child_reaped();
                    (Some(status), false)
                }
                Ok(Err(error)) => {
                    cleanup.kill_group();
                    let _ = child.start_kill();
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        cleanup.child_reaped();
                    }
                    tracing::warn!(error = %error, "failed while waiting for code execution child");
                    return Err(HermesError::Io(error));
                }
                Err(_deadline_elapsed) => {
                    tracing::warn!(
                        interpreter = language.interpreter(),
                        timeout_secs,
                        "code execution exceeded its deadline and is being killed"
                    );
                    cleanup.kill_group();
                    if let Err(error) = child.start_kill() {
                        tracing::debug!(error = %error, "failed to kill timed-out interpreter");
                    }
                    if matches!(
                        tokio::time::timeout(READER_DRAIN_GRACE, child.wait()).await,
                        Ok(Ok(_))
                    ) || matches!(child.try_wait(), Ok(Some(_)))
                    {
                        cleanup.child_reaped();
                    }
                    (None, true)
                }
            };

        let duration_ms = duration_millis(started.elapsed());
        drain_readers(stdout_task, stderr_task, stdin_task).await;

        let (stdout, stdout_truncated) = finish_stream(&stdout_sink, max_output_bytes, secrets);
        let (stderr_text, stderr_truncated) =
            finish_stream(&stderr_sink, max_output_bytes, secrets);
        let mut stderr = stderr_text;
        if timed_out {
            let marker = format!(
                "[code execution timed out after {timeout_secs}s and the interpreter was killed]"
            );
            if !stderr.is_empty() && !stderr.ends_with('\n') {
                stderr.push('\n');
            }
            stderr.push_str(&marker);
        }
        let exit_code = exit_status
            .as_ref()
            .and_then(std::process::ExitStatus::code)
            .unwrap_or(-1);

        tracing::debug!(
            interpreter = language.interpreter(),
            exit_code,
            timed_out,
            duration_ms,
            truncated = stdout_truncated || stderr_truncated,
            "code execution finished"
        );

        Ok(CodeExecutionOutput {
            stdout,
            stderr,
            exit_code,
            duration_ms,
            truncated: stdout_truncated || stderr_truncated,
            language,
        })
    }

    /// Validate the request and resolve its effective `(timeout, output bound)`.
    fn resolve_limits(&self, request: &CodeExecutionRequest) -> HermesResult<(u64, usize)> {
        if request.code.trim().is_empty() {
            return Err(HermesError::Validation(
                "code execution 'code' must not be empty".to_owned(),
            ));
        }
        if request.code.len() > self.limits.max_code_bytes {
            return Err(HermesError::Validation(format!(
                "code execution 'code' is {} bytes, exceeding the {} byte limit",
                request.code.len(),
                self.limits.max_code_bytes
            )));
        }
        if let Some(stdin) = request.stdin.as_deref()
            && stdin.len() > MAX_STDIN_BYTES
        {
            return Err(HermesError::Validation(format!(
                "code execution 'stdin' is {} bytes, exceeding the {MAX_STDIN_BYTES} byte limit",
                stdin.len()
            )));
        }
        let timeout_secs = request
            .timeout_secs
            .unwrap_or(self.limits.timeout_secs)
            .max(1)
            .min(self.limits.timeout_secs);
        let max_output_bytes = request
            .max_output_bytes
            .unwrap_or(self.limits.max_output_bytes)
            .min(self.limits.max_output_bytes);
        if max_output_bytes == 0 {
            return Err(HermesError::Validation(
                "code execution output bound must be greater than zero".to_owned(),
            ));
        }
        Ok((timeout_secs, max_output_bytes))
    }

    /// Create and register a fresh ephemeral session directory.
    fn create_session(&self) -> HermesResult<(PathBuf, ScratchGuard)> {
        ensure_private_kernel_dir(&self.scratch_root)?;
        let session_dir = self.scratch_root.join(Uuid::new_v4().to_string());
        ensure_private_kernel_dir(&session_dir)?;
        if let Ok(mut sessions) = self.active_sessions.lock() {
            sessions.insert(session_dir.clone());
        }
        let guard = ScratchGuard {
            path: session_dir.clone(),
            sessions: Arc::clone(&self.active_sessions),
        };
        Ok((session_dir, guard))
    }

    /// Remove every leftover session directory and the scratch root itself.
    ///
    /// Intended for a quiesced kernel (no executions in flight); returns the
    /// number of leftover session directories removed.
    pub fn shutdown(&self) -> HermesResult<usize> {
        let mut removed = 0_usize;
        let mut failure: Option<std::io::Error> = None;
        if let Ok(mut sessions) = self.active_sessions.lock() {
            for path in &*sessions {
                match std::fs::remove_dir_all(path) {
                    Ok(()) => removed += 1,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => removed += 1,
                    Err(error) => {
                        tracing::warn!(
                            path = %path.display(),
                            error = %error,
                            "failed to remove kernel session directory during shutdown"
                        );
                        failure = failure.or(Some(error));
                    }
                }
            }
            sessions.clear();
        }
        match std::fs::remove_dir_all(&self.scratch_root) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(
                    path = %self.scratch_root.display(),
                    error = %error,
                    "failed to remove kernel scratch root during shutdown"
                );
                failure = failure.or(Some(error));
            }
        }
        match failure {
            Some(error) => Err(HermesError::Io(error)),
            None => Ok(removed),
        }
    }
}

/// Removes the session directory and unregisters it when an execution scope
/// ends, whether it returned, errored, or was aborted.
struct ScratchGuard {
    path: PathBuf,
    sessions: Arc<Mutex<BTreeSet<PathBuf>>>,
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.path) {
            tracing::debug!(
                path = %self.path.display(),
                error = %error,
                "failed to remove kernel session directory"
            );
        }
        if let Ok(mut sessions) = self.sessions.lock() {
            sessions.remove(&self.path);
        }
    }
}

/// Build the interpreter [`Command`] with a cleaned environment, piped I/O, and
/// (on Unix) its own process group so timeouts and cancellations can terminate
/// grandchildren.
///
/// When `interpreter_path` is set via
/// [`CodeExecutionKernel::with_interpreter_path`], the child `PATH` is
/// overridden with that gated search list so the spawned interpreter and its
/// subprocesses resolve on exactly the list that passed the availability
/// gate, never on the ambient `PATH`.
fn build_interpreter_command(
    language: CodeLanguage,
    file_name: &str,
    session_dir: &Path,
    extra_env: &BTreeMap<String, String>,
    interpreter_path: Option<&OsStr>,
    has_stdin: bool,
) -> Command {
    let mut command = Command::new(language.interpreter());
    command
        .arg(file_name)
        .current_dir(session_dir)
        .env_clear()
        .envs(build_clean_env(&kernel_env(extra_env)));
    if let Some(path) = interpreter_path {
        if let Some(gated) = gated_child_path(path) {
            command.env("PATH", gated);
        } else {
            command.env_remove("PATH");
        }
    }
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .stdin(if has_stdin {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    command
}

/// The `PATH` value handed to a spawned snippet when
/// [`CodeExecutionKernel::with_interpreter_path`] injected a search list.
///
/// Only non-empty absolute entries survive — the same entries the
/// availability gate consults — so the child never resolves against
/// `.`-style entries that would point at the session cwd. Rejoining fails
/// only for NUL-containing entries, which the gate skips anyway; `PATH` is
/// removed from the child environment (fail-closed) in that case.
fn gated_child_path(path_value: &OsStr) -> Option<OsString> {
    let absolute: Vec<PathBuf> = std::env::split_paths(path_value)
        .filter(|dir| !dir.as_os_str().is_empty() && dir.is_absolute())
        .collect();
    if absolute
        .iter()
        .any(|dir| dir.as_os_str().as_encoded_bytes().contains(&0))
    {
        return None;
    }
    std::env::join_paths(absolute).ok()
}

/// Signals the child's dedicated process group (until reaped) and aborts any
/// tracked stream tasks when an execution finishes early, errors, or is dropped.
struct ChildCleanupGuard {
    pgid: Option<u32>,
    stdout_abort: Option<AbortHandle>,
    stderr_abort: Option<AbortHandle>,
    stdin_abort: Option<AbortHandle>,
}

impl ChildCleanupGuard {
    fn new(pgid: Option<u32>) -> Self {
        Self {
            pgid,
            stdout_abort: None,
            stderr_abort: None,
            stdin_abort: None,
        }
    }

    fn track_tasks(
        &mut self,
        stdout: &JoinHandle<std::io::Result<()>>,
        stderr: &JoinHandle<std::io::Result<()>>,
        stdin: Option<&JoinHandle<std::io::Result<()>>>,
    ) {
        self.stdout_abort = Some(stdout.abort_handle());
        self.stderr_abort = Some(stderr.abort_handle());
        self.stdin_abort = stdin.map(JoinHandle::abort_handle);
    }

    fn kill_group(&self) {
        kill_optional_process_group(self.pgid);
    }

    fn child_reaped(&mut self) {
        self.pgid = None;
    }
}

impl Drop for ChildCleanupGuard {
    fn drop(&mut self) {
        kill_optional_process_group(self.pgid);
        if let Some(handle) = &self.stdout_abort {
            handle.abort();
        }
        if let Some(handle) = &self.stderr_abort {
            handle.abort();
        }
        if let Some(handle) = &self.stdin_abort {
            handle.abort();
        }
    }
}

/// Ensure `path` exists as a non-symlink directory with owner-only `0700`
/// permissions on Unix.
fn ensure_private_kernel_dir(path: &Path) -> HermesResult<()> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(HermesError::Security(format!(
            "refusing symlink kernel directory: {}",
            path.display()
        )));
    }
    ensure_private_dir(path)?;
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(HermesError::Security(format!(
            "refusing symlink kernel directory: {}",
            path.display()
        )));
    }
    Ok(())
}

/// Create a brand-new snippet file with owner-only `0600` permissions on Unix,
/// failing closed if the entry already exists.
fn write_private_snippet(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;

    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)
}

/// Raw bytes retained from one output stream plus an overflow flag.
#[derive(Default)]
struct CapturedStream {
    retained: Vec<u8>,
    overflow: bool,
}

/// Read `reader` into `sink`, retaining at most `cap` bytes and draining the
/// rest so the child can never block on a full pipe.
async fn read_capped<R>(
    mut reader: R,
    cap: usize,
    sink: Arc<Mutex<CapturedStream>>,
) -> std::io::Result<()>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) => return Ok(()),
            Ok(read) => {
                let mut capture = sink.lock().map_err(poisoned)?;
                let remaining = cap.saturating_sub(capture.retained.len());
                if read > remaining {
                    // Bytes past `cap` are discarded; `finish_stream` marks
                    // the stream truncated and trims a trailing guard band
                    // after redaction so a secret split across `cap` cannot
                    // leak unredacted.
                    capture.retained.extend_from_slice(&buffer[..remaining]);
                    capture.overflow = true;
                } else {
                    capture.retained.extend_from_slice(&buffer[..read]);
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

/// Deliver `bytes` to the interpreter's stdin and close the pipe for EOF.
async fn write_stdin(mut pipe: ChildStdin, bytes: Vec<u8>) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    pipe.write_all(&bytes).await?;
    pipe.shutdown().await?;
    Ok(())
}

/// Drain reader and writer tasks for a bounded grace period, aborting any
/// stragglers so a snippet leaving a live grandchild cannot stall the kernel.
async fn drain_readers(
    stdout_task: tokio::task::JoinHandle<std::io::Result<()>>,
    stderr_task: tokio::task::JoinHandle<std::io::Result<()>>,
    stdin_task: Option<tokio::task::JoinHandle<std::io::Result<()>>>,
) {
    let stdout_abort = stdout_task.abort_handle();
    let stderr_abort = stderr_task.abort_handle();
    let stdin_abort = stdin_task
        .as_ref()
        .map(tokio::task::JoinHandle::abort_handle);
    let drained = tokio::time::timeout(READER_DRAIN_GRACE, async {
        if let Some(task) = stdin_task {
            let _ = task.await;
        }
        let _ = stdout_task.await;
        let _ = stderr_task.await;
    })
    .await
    .is_ok();
    if !drained {
        if let Some(handle) = stdin_abort {
            handle.abort();
        }
        stdout_abort.abort();
        stderr_abort.abort();
        tokio::task::yield_now().await;
    }
}

/// Apply secret redaction before bounded head-and-tail capture so truncation
/// cannot split a secret across `TRUNCATION_MARKER` and leak its halves.
///
/// When `capture.overflow` is set, a secret may already have been split at
/// [`RAW_CAPTURE_CEILING`] before redaction saw it; after redacting all
/// complete secrets in the retained buffer, [`trim_overflow_tail`] drops a
/// trailing guard band (and any unclosed PEM private key header) so partial
/// boundary fragments are never surfaced.
fn finish_stream(
    sink: &Mutex<CapturedStream>,
    max_output_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, bool) {
    let Ok(capture) = sink.lock() else {
        return (String::new(), false);
    };
    let raw = String::from_utf8_lossy(&capture.retained);
    let redacted = Redactor::redact_text(&raw, secrets);
    let effective = if capture.overflow {
        trim_overflow_tail(&redacted, overflow_guard_bytes(secrets))
    } else {
        redacted.as_str()
    };
    let (captured, truncated) = capture_bounded(effective.as_bytes(), max_output_bytes);
    (captured, truncated || capture.overflow)
}

/// Compute the trailing byte window dropped after redacting an overflowed
/// stream. Doubling the longest scoped secret covers worst-case expansion when
/// short assignment matches inside a split value are replaced with `[REDACTED]`.
fn overflow_guard_bytes(secrets: Option<&SecretScope>) -> usize {
    let max_secret_len = secrets.map_or(0, |scope| {
        scope
            .keys()
            .into_iter()
            .filter_map(|key| scope.get(&key).map(|value| value.len()))
            .max()
            .unwrap_or(0)
    });
    RAW_OVERFLOW_GUARD_BYTES.max(max_secret_len.saturating_mul(2))
}

/// Trim `guard_bytes` from the end of `redacted` on a UTF-8 boundary, plus any
/// trailing unclosed PEM private key block whose closing footer was discarded
/// past [`RAW_CAPTURE_CEILING`].
fn trim_overflow_tail(redacted: &str, guard_bytes: usize) -> &str {
    let end = redacted.floor_char_boundary(redacted.len().saturating_sub(guard_bytes));
    let prefix = &redacted[..end];
    if let Some(begin) = prefix.rfind("-----BEGIN")
        && prefix[begin..].contains("PRIVATE KEY-----")
        && !prefix[begin..].contains("-----END")
    {
        &prefix[..begin]
    } else {
        prefix
    }
}

/// Filter caller-supplied environment entries before they reach
/// [`build_clean_env`], which additionally drops loader and shell-hook keys.
///
/// `PATH` overrides are stripped here because the clean-env allowlist honors
/// explicit `PATH` values, and a caller-controlled `PATH` could redirect
/// interpreter resolution.
fn kernel_env(extra: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut filtered = BTreeMap::new();
    for (key, value) in extra {
        if is_forbidden_env_key(key) {
            tracing::debug!(
                key,
                "dropping forbidden environment variable from code execution request"
            );
            continue;
        }
        filtered.insert(key.clone(), value.clone());
    }
    filtered
}

/// Whether an environment key can alter process loading, command execution, or
/// interpreter resolution, and must never reach a snippet.
fn is_forbidden_env_key(key: &str) -> bool {
    let normalized = key.to_ascii_uppercase();
    normalized.starts_with("DYLD_")
        || matches!(
            normalized.as_str(),
            "PATH"
                | "LD_PRELOAD"
                | "LD_LIBRARY_PATH"
                | "LD_AUDIT"
                | "BASH_ENV"
                | "ENV"
                | "IFS"
                | "PROMPT_COMMAND"
                | "GIT_EXTERNAL_DIFF"
                | "GIT_SSH_COMMAND"
                | "GIT_EXEC_PATH"
                | "NODE_OPTIONS"
                | "PYTHONPATH"
                | "PERL5OPT"
                | "RUBYOPT"
        )
}

/// Whether `program` resolves to an existing executable regular file on
/// `path_value`, a `PATH`-style search list.
///
/// `None` (no `PATH` to search) fails closed. Empty and relative entries
/// (an empty `PATH`, `.`, `./bin`, or the empty segments of `a::b` and a
/// trailing `:`) also fail closed: they resolve against the process cwd, so
/// an interpreter-named file there could spoof availability. The lookup never
/// mutates the process environment; callers pass the effective `PATH`
/// explicitly.
fn interpreter_available_on(program: &str, path_value: Option<&OsStr>) -> bool {
    let Some(path_value) = path_value else {
        return false;
    };
    std::env::split_paths(path_value).any(|directory| {
        if directory.as_os_str().is_empty() || !directory.is_absolute() {
            return false;
        }
        let candidate = directory.join(program);
        match std::fs::metadata(&candidate) {
            Ok(metadata) => metadata.is_file() && is_executable(&metadata),
            Err(_) => false,
        }
    })
}

#[cfg(unix)]
fn is_executable(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable(metadata: &std::fs::Metadata) -> bool {
    metadata.is_file()
}

/// Translate a lock-poisoning error into a standard I/O error.
fn poisoned<T>(_: std::sync::PoisonError<T>) -> std::io::Error {
    std::io::Error::other("output capture lock poisoned")
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]
mod tests {
    use super::*;
    use hermes_terminal::TRUNCATION_MARKER;
    use tempfile::{TempDir, tempdir};

    fn kernel(directory: &TempDir) -> CodeExecutionKernel {
        CodeExecutionKernel::new(directory.path(), KernelLimits::default()).unwrap()
    }

    fn request(language: CodeLanguage, code: &str) -> CodeExecutionRequest {
        CodeExecutionRequest {
            language,
            code: code.to_owned(),
            stdin: None,
            timeout_secs: None,
            max_output_bytes: None,
            env: BTreeMap::new(),
        }
    }

    fn scratch_root(directory: &TempDir) -> PathBuf {
        directory.path().join(SCRATCH_DIR_NAME)
    }

    #[cfg(unix)]
    fn write_interpreter_stub(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        std::fs::write(path, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    /// Restores the process cwd when dropped so a test that changes it cannot
    /// leak the change into tests running on other threads.
    #[cfg(unix)]
    struct CwdRestore(PathBuf);

    impl Drop for CwdRestore {
        fn drop(&mut self) {
            if let Err(err) = std::env::set_current_dir(&self.0)
                && !std::thread::panicking()
            {
                panic!("failed to restore cwd: {err}");
            }
        }
    }

    #[test]
    fn kernel_limits_default_to_hardened_values() {
        let limits = KernelLimits::default();
        assert_eq!(limits.timeout_secs, DEFAULT_TIMEOUT_SECS);
        assert_eq!(limits.max_output_bytes, DEFAULT_MAX_OUTPUT_BYTES);
        assert_eq!(limits.max_code_bytes, MAX_CODE_BYTES);
        assert_eq!(limits.max_code_bytes, 256 * 1024);
        assert!(!limits.allow_network);
    }

    #[test]
    fn code_language_slugs_parse_and_serialize_consistently() {
        for language in CodeLanguage::ALL {
            assert_eq!(language.to_string(), language.slug());
            assert_eq!(language.slug().parse::<CodeLanguage>().unwrap(), language);
            assert_eq!(
                serde_json::to_value(language).unwrap(),
                serde_json::json!(language.slug())
            );
        }
        assert!("fortran".parse::<CodeLanguage>().is_err());
        assert_eq!(
            "PYTHON".parse::<CodeLanguage>().unwrap(),
            CodeLanguage::Python
        );
    }

    #[test]
    fn code_language_interpreters_are_probeable() {
        let path_value = std::env::var_os("PATH");
        for language in CodeLanguage::ALL {
            assert_eq!(
                language.is_available(),
                language.is_available_on(path_value.as_deref())
            );
        }
        assert_eq!(CodeLanguage::Python.interpreter(), "python3");
        assert_eq!(CodeLanguage::RustScript.file_extension(), "rs");
        assert_eq!(CodeLanguage::Bash.file_extension(), "sh");
    }

    #[test]
    fn interpreter_availability_fails_closed_without_a_path() {
        for language in CodeLanguage::ALL {
            assert!(!language.is_available_on(None));
        }
    }

    #[cfg(unix)]
    #[test]
    fn interpreter_availability_requires_executable_regular_file_on_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        write_interpreter_stub(&bin.join("sh"), 0o755);
        // A regular file without execute permission never resolves.
        write_interpreter_stub(&bin.join("node"), 0o644);
        // A directory named like an interpreter is not a regular file, even
        // though directories carry execute permission bits.
        std::fs::create_dir(bin.join("bash")).unwrap();
        let missing = directory.path().join("missing-bin");
        let path_value =
            std::env::join_paths([missing.as_os_str().to_owned(), bin.as_os_str().to_owned()])
                .unwrap();
        let path = path_value.as_os_str();

        assert!(CodeLanguage::Python.is_available_on(Some(path)));
        assert!(CodeLanguage::Sh.is_available_on(Some(path)));
        assert!(!CodeLanguage::JavaScript.is_available_on(Some(path)));
        assert!(!CodeLanguage::Bash.is_available_on(Some(path)));
        assert!(!CodeLanguage::RustScript.is_available_on(Some(path)));
    }

    #[cfg(unix)]
    #[test]
    fn interpreter_availability_fails_closed_on_empty_or_relative_path_entries() {
        let directory = tempdir().unwrap();
        // An interpreter-named executable in the process cwd is exactly what
        // the empty segments of `a::b` or a trailing `:`, and relative entries
        // like `.` or `./bin`, would resolve against.
        write_interpreter_stub(&directory.path().join("sh"), 0o755);
        let _restore_cwd = CwdRestore(std::env::current_dir().unwrap());
        std::env::set_current_dir(directory.path()).unwrap();
        for path_value in ["", ":", ":/nonexistent", ".:", "."] {
            assert!(
                !CodeLanguage::Sh.is_available_on(Some(OsStr::new(path_value))),
                "PATH {path_value:?} must fail closed"
            );
        }
        // The same executable resolves when referenced by an absolute entry,
        // proving the failures above come from the entry shape, not the file.
        assert!(CodeLanguage::Sh.is_available_on(Some(directory.path().as_os_str())));
    }

    #[test]
    fn kernel_effective_path_prefers_the_injected_interpreter_path() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        assert_eq!(kernel.effective_path(), std::env::var_os("PATH"));
        let injected = OsString::from("/injected/interpreter/bin");
        let kernel = kernel.with_interpreter_path(Some(injected.clone()));
        assert_eq!(kernel.effective_path(), Some(injected));
    }

    #[cfg(unix)]
    #[test]
    fn gated_child_path_drops_empty_and_relative_entries() {
        // Only non-empty absolute entries survive, mirroring what the
        // availability gate consults.
        let mixed = std::env::join_paths(["/abs/bin", "", ".", "rel/bin"]).unwrap();
        assert_eq!(
            gated_child_path(mixed.as_os_str()),
            Some(OsString::from("/abs/bin"))
        );
        // A list with no absolute entry joins to an empty PATH; the gate
        // would already have failed closed on such a list.
        let relative = std::env::join_paths([".", "rel"]).unwrap();
        assert_eq!(
            gated_child_path(relative.as_os_str()),
            Some(OsString::new())
        );
        // A NUL byte inside an absolute entry cannot become a child PATH.
        let nul = PathBuf::from(<OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(
            b"/abs\0bin",
        ));
        assert_eq!(gated_child_path(nul.as_os_str()), None);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_gates_on_the_injected_interpreter_path_not_the_ambient_one() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory).with_interpreter_path(Some(path_value));

        // `sh` is available on the ambient PATH but not on the injected one,
        // so the request must be rejected before any session is created.
        let error = kernel
            .execute(request(CodeLanguage::Sh, "echo never-runs"))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("sh"), "{message}");
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_accepts_languages_resolving_only_on_the_injected_interpreter_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("sh"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let kernel = kernel(&directory).with_interpreter_path(Some(path_value));

        // The interpreter gate consults the injected path, so an `sh` that
        // resolves only there must not be rejected as unavailable; the
        // spawned child also runs with the injected list as its `PATH`, so
        // the stub in `bin` is the `sh` that runs.
        if let Err(HermesError::Validation(message)) =
            kernel.execute(request(CodeLanguage::Sh, "echo ok")).await
        {
            panic!("kernel gated on the ambient PATH instead of the injected one: {message}");
        }
        assert_eq!(kernel.active_session_count(), 0);
    }

    #[test]
    fn request_and_output_roundtrip_through_serde_json() {
        let mut request = request(CodeLanguage::Bash, "echo hi");
        request.stdin = Some("payload".to_owned());
        request.timeout_secs = Some(9);
        request.max_output_bytes = Some(4096);
        request
            .env
            .insert("HERMES_VALUE".to_owned(), "ok".to_owned());
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: CodeExecutionRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, request);

        let output = CodeExecutionOutput {
            stdout: "out".to_owned(),
            stderr: "err".to_owned(),
            exit_code: 3,
            duration_ms: 12,
            truncated: true,
            language: CodeLanguage::RustScript,
        };
        let encoded = serde_json::to_string(&output).unwrap();
        let decoded: CodeExecutionOutput = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, output);
        assert_eq!(
            serde_json::to_value(CodeLanguage::RustScript).unwrap(),
            serde_json::json!("rust_script")
        );
    }

    #[tokio::test]
    async fn kernel_executes_bash_snippet() {
        if !CodeLanguage::Bash.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::Bash,
                "arr=(one two); printf '%s' \"${arr[1]}\"",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "two");
        assert_eq!(output.stderr, "");
        assert_eq!(output.language, CodeLanguage::Bash);
        assert!(!output.truncated);
    }

    #[tokio::test]
    async fn kernel_executes_sh_snippet() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "printf 'sh-%s' ok"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "sh-ok");
    }

    #[tokio::test]
    async fn kernel_executes_python_snippet_when_available() {
        if !CodeLanguage::Python.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Python, "print(f'py-{6 * 7}')"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout.trim(), "py-42");
    }

    #[tokio::test]
    async fn kernel_executes_javascript_snippet_when_available() {
        if !CodeLanguage::JavaScript.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::JavaScript,
                "console.log(`js-${40 + 2}`);",
            ))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout.trim(), "js-42");
    }

    #[tokio::test]
    async fn kernel_runs_rust_script_or_reports_missing_interpreter() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        if CodeLanguage::RustScript.is_available() {
            let output = kernel
                .execute(request(
                    CodeLanguage::RustScript,
                    "fn main() { println!(\"rs-ok\"); }",
                ))
                .await
                .unwrap();
            assert_eq!(output.exit_code, 0);
            assert_eq!(output.stdout.trim(), "rs-ok");
        } else {
            let error = kernel
                .execute(request(CodeLanguage::RustScript, "fn main() {}"))
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            let message = error.to_string();
            assert!(message.contains("rust_script"), "{message}");
            assert!(message.contains("rust-script"), "{message}");
            assert_eq!(kernel.active_session_count(), 0);
        }
    }

    #[tokio::test]
    async fn kernel_timeout_kills_interpreter_and_cleans_session() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "sleep 30; echo never");
        req.timeout_secs = Some(1);
        let output = tokio::time::timeout(Duration::from_secs(10), kernel.execute(req))
            .await
            .expect("kernel timeout test hung")
            .unwrap();
        assert_eq!(output.exit_code, -1);
        assert!(output.stderr.contains("timed out after 1s"));
        assert!(!output.stdout.contains("never"));
        assert!(output.duration_ms >= 900);
        assert_eq!(kernel.active_session_count(), 0);
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[tokio::test]
    async fn kernel_output_truncation_keeps_head_and_tail() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(
            CodeLanguage::Sh,
            "printf 'HEAD-abcdefghijklmnopqrstuvwxyz-TAIL'",
        );
        req.max_output_bytes = Some(16);
        let output = kernel.execute(req).await.unwrap();
        assert!(output.truncated);
        assert!(output.stdout.starts_with("HEAD"));
        assert!(output.stdout.ends_with("TAIL"));
        assert!(output.stdout.contains(TRUNCATION_MARKER));
        assert!(!output.stdout.contains("mnop"));
    }

    #[tokio::test]
    async fn kernel_strips_env_hijack_variables_and_path_overrides() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "env");
        for (key, value) in [
            ("LD_PRELOAD", "/tmp/evil.so"),
            ("PYTHONPATH", "/tmp/evil-py"),
            ("NODE_OPTIONS", "--require /tmp/hook.js"),
            ("BASH_ENV", "/tmp/bash-env-hook"),
            ("PATH", "/attacker/bin"),
        ] {
            req.env.insert(key.to_owned(), value.to_owned());
        }
        req.env
            .insert("HERMES_KERNEL_TEST_VALUE".to_owned(), "stripped".to_owned());
        req.env
            .insert("SANDBOX_KERNEL_TEST_VALUE".to_owned(), "kept".to_owned());
        let output = kernel.execute(req).await.unwrap();
        assert!(output.stdout.contains("SANDBOX_KERNEL_TEST_VALUE=kept"));
        assert!(!output.stdout.contains("HERMES_KERNEL_TEST_VALUE"));
        assert!(!output.stdout.contains("attacker"));
        assert!(!output.stdout.contains("evil.so"));
        assert!(!output.stdout.contains("evil-py"));
        assert!(!output.stdout.contains("hook.js"));
        assert!(!output.stdout.contains("bash-env-hook"));
    }

    #[tokio::test]
    async fn kernel_rejects_oversized_and_empty_code() {
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            max_code_bytes: 32,
            ..KernelLimits::default()
        };
        let kernel = CodeExecutionKernel::new(directory.path(), limits).unwrap();
        let error = kernel
            .execute(request(CodeLanguage::Sh, &"a".repeat(33)))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));

        let empty = kernel
            .execute(request(CodeLanguage::Sh, "   \n "))
            .await
            .unwrap_err();
        assert!(matches!(empty, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn kernel_rejects_zero_output_bound() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "true");
        req.max_output_bytes = Some(0);
        let error = kernel.execute(req).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[test]
    fn request_overrides_cannot_raise_kernel_limits() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(
            directory.path(),
            KernelLimits {
                timeout_secs: 7,
                max_output_bytes: 64,
                ..KernelLimits::default()
            },
        )
        .unwrap();
        let mut req = request(CodeLanguage::Sh, "true");
        req.timeout_secs = Some(3_600);
        req.max_output_bytes = Some(usize::MAX);
        assert_eq!(kernel.resolve_limits(&req).unwrap(), (7, 64));

        req.timeout_secs = Some(2);
        req.max_output_bytes = Some(16);
        assert_eq!(kernel.resolve_limits(&req).unwrap(), (2, 16));
    }

    #[tokio::test]
    async fn kernel_passes_stdin_to_snippet() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let mut req = request(CodeLanguage::Sh, "cat");
        req.stdin = Some("stdin-payload".to_owned());
        let output = kernel.execute(req).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "stdin-payload");
    }

    #[tokio::test]
    async fn kernel_captures_stderr_and_exit_code() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "printf 'boom' >&2; exit 7"))
            .await
            .unwrap();
        assert_eq!(output.exit_code, 7);
        assert_eq!(output.stderr, "boom");
    }

    #[tokio::test]
    async fn kernel_redacts_secret_shapes_from_output() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(
                CodeLanguage::Sh,
                "printf 'token=supersecretvalue123\\n'",
            ))
            .await
            .unwrap();
        assert_eq!(output.stdout.trim(), "token=[REDACTED]");
        assert!(!output.stdout.contains("supersecretvalue123"));
    }

    #[tokio::test]
    async fn kernel_runs_inside_ephemeral_confined_directory() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let output = kernel
            .execute(request(CodeLanguage::Sh, "pwd"))
            .await
            .unwrap();
        // `pwd` reports the resolved session directory; the scratch root is
        // canonicalized the same way, and the session itself is already gone.
        let cwd = PathBuf::from(output.stdout.trim());
        let expected_root = std::fs::canonicalize(scratch_root(&directory)).unwrap();
        assert!(
            cwd.starts_with(&expected_root),
            "{cwd:?} vs {expected_root:?}"
        );
        assert!(!cwd.exists());
        assert_eq!(kernel.workspace_root(), directory.path());
    }

    #[tokio::test]
    async fn kernel_removes_session_directory_after_completion() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        kernel
            .execute(request(CodeLanguage::Sh, "printf 'done'"))
            .await
            .unwrap();
        assert_eq!(kernel.active_session_count(), 0);
        assert!(
            std::fs::read_dir(scratch_root(&directory))
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[tokio::test]
    async fn kernel_shutdown_sweeps_leftover_sessions() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let leftover = scratch_root(&directory).join("00000000-0000-4000-8000-000000000000");
        std::fs::create_dir_all(&leftover).unwrap();
        std::fs::write(leftover.join("snippet.sh"), "x").unwrap();
        kernel
            .active_sessions
            .lock()
            .unwrap()
            .insert(leftover.clone());

        assert_eq!(kernel.shutdown().unwrap(), 1);
        assert!(!leftover.exists());
        assert!(!scratch_root(&directory).exists());
        assert_eq!(kernel.shutdown().unwrap(), 0);
    }

    #[tokio::test]
    async fn kernel_redacts_secrets_before_truncating_and_guards_overflow_tail() {
        let mut secrets = SecretScope::in_memory();
        let secret = "opaque-kernel-split-secret-12345";
        secrets.set("KERNEL_SPLIT_SECRET", secret).unwrap();

        // Place the secret directly across the head/tail truncation boundary.
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        if CodeLanguage::Sh.is_available() {
            let mut req = request(CodeLanguage::Sh, &format!("printf 'HEAD-{secret}-TAIL'"));
            req.max_output_bytes = Some(24);
            let output = kernel
                .execute_with_secrets(req, Some(&secrets))
                .await
                .unwrap();
            assert!(
                !output.stdout.contains("opaque-kernel"),
                "{}",
                output.stdout
            );
            assert!(!output.stdout.contains("secret-12345"), "{}", output.stdout);
            assert!(output.stdout.contains("[REDACTED]"), "{}", output.stdout);
        }

        // When the raw stream overflowed RAW_CAPTURE_CEILING, a partial secret
        // sitting right at the cut point must be dropped via the guard band,
        // while complete secrets earlier in the stream are still redacted.
        let mut retained = Vec::new();
        retained.extend_from_slice(secret.as_bytes());
        retained.extend_from_slice(&vec![b'a'; RAW_OVERFLOW_GUARD_BYTES + 256]);
        retained.extend_from_slice(b"opaque-kernel-split-");
        let sink = Mutex::new(CapturedStream {
            retained,
            overflow: true,
        });
        let (captured, truncated) = finish_stream(&sink, 512, Some(&secrets));
        assert!(truncated);
        assert!(captured.starts_with("[REDACTED]"), "{captured}");
        assert!(!captured.contains("opaque-kernel"), "{captured}");

        // An unclosed PEM private key header left behind before an overflowed
        // ceiling is also stripped.
        let mut pem_retained = Vec::new();
        pem_retained.extend_from_slice(b"safe-prefix\n-----BEGIN RSA PRIVATE KEY-----\n");
        pem_retained.extend_from_slice(&vec![b'M'; RAW_OVERFLOW_GUARD_BYTES + 128]);
        let pem_sink = Mutex::new(CapturedStream {
            retained: pem_retained,
            overflow: true,
        });
        let (pem_captured, pem_truncated) = finish_stream(&pem_sink, 512, None);
        assert!(pem_truncated);
        assert!(!pem_captured.contains("PRIVATE KEY"), "{pem_captured}");
        assert!(!pem_captured.contains("MMMM"), "{pem_captured}");
    }

    #[tokio::test]
    async fn kernel_rejects_oversized_stdin() {
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);

        let mut at_limit = request(CodeLanguage::Sh, "true");
        at_limit.stdin = Some("a".repeat(MAX_STDIN_BYTES));
        assert!(kernel.resolve_limits(&at_limit).is_ok());

        let mut over_limit = request(CodeLanguage::Sh, "true");
        over_limit.stdin = Some("a".repeat(MAX_STDIN_BYTES + 1));
        let error = kernel.execute(over_limit).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("stdin"), "{error}");
    }

    #[cfg(unix)]
    fn process_is_alive(pid: u32) -> bool {
        #[cfg(target_os = "linux")]
        if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
            && let Some((_, rest)) = stat.rsplit_once(')')
            && rest.trim_start().starts_with('Z')
        {
            return false;
        }
        std::process::Command::new("sh")
            .args(["-c", &format!("kill -0 {pid} 2>/dev/null")])
            .status()
            .is_ok_and(|status| status.success())
    }

    #[cfg(unix)]
    async fn wait_for_pid_exit(pid: u32) -> bool {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if !process_is_alive(pid) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        if process_is_alive(pid) {
            let _ = std::process::Command::new("sh")
                .args(["-c", &format!("kill -9 {pid} 2>/dev/null")])
                .status();
            return false;
        }
        true
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kernel_timeout_and_cancellation_kill_process_group() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let script = r#"sleep 60 </dev/null >/dev/null 2>&1 &
printf '%s' "$!" > "$SANDBOX_PID_FILE.tmp"
mv "$SANDBOX_PID_FILE.tmp" "$SANDBOX_PID_FILE"
wait"#;

        // Timeout path kills the spawned grandchild in the child's process group.
        let timeout_pid_file = directory.path().join("timeout.pid");
        let mut timeout_req = request(CodeLanguage::Sh, script);
        timeout_req.timeout_secs = Some(1);
        timeout_req.env.insert(
            "SANDBOX_PID_FILE".to_owned(),
            timeout_pid_file.display().to_string(),
        );
        let output = kernel.execute(timeout_req).await.unwrap();
        assert_eq!(output.exit_code, -1);
        let timeout_pid: u32 = std::fs::read_to_string(&timeout_pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!(
            wait_for_pid_exit(timeout_pid).await,
            "grandchild {timeout_pid} survived timeout"
        );

        // Cancellation (dropping the future) also kills the process group.
        let cancel_pid_file = directory.path().join("cancel.pid");
        let mut cancel_req = request(CodeLanguage::Sh, script);
        cancel_req.timeout_secs = Some(30);
        cancel_req.env.insert(
            "SANDBOX_PID_FILE".to_owned(),
            cancel_pid_file.display().to_string(),
        );
        let cancel_pid = {
            let mut exec_fut = Box::pin(kernel.execute(cancel_req));
            let wait_for_file = async {
                let deadline = Instant::now() + Duration::from_secs(5);
                loop {
                    if let Ok(contents) = std::fs::read_to_string(&cancel_pid_file)
                        && let Ok(pid) = contents.trim().parse::<u32>()
                    {
                        return pid;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "grandchild pid file never appeared"
                    );
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            };
            tokio::select! {
                _ = &mut exec_fut => panic!("execution exited before grandchild started"),
                pid = wait_for_file => pid,
            }
        };
        assert!(
            wait_for_pid_exit(cancel_pid).await,
            "grandchild {cancel_pid} survived future cancellation"
        );
    }

    #[tokio::test]
    async fn child_cleanup_guard_aborts_tracked_tasks_on_drop() {
        let stdout_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        let stderr_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        let stdin_task = tokio::spawn(std::future::pending::<std::io::Result<()>>());
        {
            let mut guard = ChildCleanupGuard::new(None);
            guard.track_tasks(&stdout_task, &stderr_task, Some(&stdin_task));
        }
        assert!(stdout_task.await.unwrap_err().is_cancelled());
        assert!(stderr_task.await.unwrap_err().is_cancelled());
        assert!(stdin_task.await.unwrap_err().is_cancelled());
    }

    #[cfg(unix)]
    #[test]
    fn kernel_uses_private_dirs_and_rejects_symlink_scratch_root() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let directory = tempdir().unwrap();
        let kernel = kernel(&directory);
        let root_mode = std::fs::symlink_metadata(scratch_root(&directory))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(root_mode, 0o700);

        let (session_dir, guard) = kernel.create_session().unwrap();
        let session_mode = std::fs::symlink_metadata(&session_dir)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(session_mode, 0o700);
        drop(guard);

        let outside = tempdir().unwrap();
        let symlink_workspace = tempdir().unwrap();
        symlink(outside.path(), scratch_root(&symlink_workspace)).unwrap();
        let Err(error) =
            CodeExecutionKernel::new(symlink_workspace.path(), KernelLimits::default())
        else {
            panic!("expected symlink scratch root to be rejected");
        };
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }
}
