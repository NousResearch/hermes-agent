//! Shell-free, bounded local process execution for command TTS/STT backends.
//!
//! Commands are always spawned with an explicit argv vector, a cleared
//! environment, piped stdio, `kill_on_drop`, and a hard deadline. Standard output
//! and standard error are read through fixed-size caps so an untrusted binary or
//! model cannot force unbounded allocation.

use std::fs::OpenOptions;
use std::io::{Read as StdRead, Write as StdWrite};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::task::JoinHandle;
use uuid::Uuid;

/// Deadline applied while draining output after the child exits.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Fixed read buffer used by the bounded pipe reader.
const READ_CHUNK_BYTES: usize = 8 * 1024;

/// Complete description of one argv-only command invocation.
pub(crate) struct CommandPlan<'a> {
    /// Executable path or name resolved without a shell.
    pub(crate) program: &'a str,
    /// Pre-rendered argument vector.
    pub(crate) args: &'a [String],
    /// Optional bytes written to the child's standard input.
    pub(crate) stdin: Option<&'a [u8]>,
    /// Maximum wall-clock runtime.
    pub(crate) timeout: Duration,
    /// Maximum captured standard-output bytes.
    pub(crate) max_stdout: usize,
    /// Maximum captured standard-error bytes.
    pub(crate) max_stderr: usize,
    /// Human-readable label used in redacted diagnostics.
    pub(crate) label: &'a str,
}

/// Bounded result of one completed command.
pub(crate) struct CommandOutput {
    /// Captured standard output (at most `max_stdout` bytes).
    pub(crate) stdout: Vec<u8>,
}

/// Run an argv-only command with a clean environment and bounded capture.
pub(crate) async fn run_command(plan: CommandPlan<'_>) -> HermesResult<CommandOutput> {
    validate_invocation(plan.program, plan.args)?;
    let mut command = Command::new(plan.program);
    command
        .args(plan.args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|error| {
        HermesError::Provider(format!(
            "{} command could not start: {}",
            plan.label,
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?;

    let stdout_pipe = child.stdout.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stdout pipe", plan.label))
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stderr pipe", plan.label))
    })?;
    let stdout_task = tokio::spawn(read_limited(stdout_pipe, plan.max_stdout));
    let stderr_task = tokio::spawn(read_limited(stderr_pipe, plan.max_stderr));

    if let Some(payload) = plan.stdin {
        let payload = payload.to_vec();
        let label = plan.label.to_owned();
        if let Some(mut stdin) = child.stdin.take() {
            tokio::spawn(async move {
                if let Err(error) = stdin.write_all(&payload).await {
                    tracing::debug!(%error, label, "command stdin closed early");
                }
                if let Err(error) = stdin.shutdown().await {
                    tracing::debug!(%error, label, "command stdin shutdown failed");
                }
            });
        }
    } else {
        drop(child.stdin.take());
    }

    let status = match tokio::time::timeout(plan.timeout, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Io(error));
        }
        Err(_) => {
            if let Err(error) = child.kill().await {
                tracing::debug!(%error, label = plan.label, "failed to kill timed-out command");
            }
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "{} command did not finish within {:?}",
                plan.label, plan.timeout
            )));
        }
    };

    let (stdout, stdout_truncated) = await_reader(stdout_task, plan.label, "stdout").await?;
    let (stderr, _stderr_truncated) = await_reader(stderr_task, plan.label, "stderr").await?;
    if stdout_truncated {
        return Err(HermesError::Provider(format!(
            "{} command exceeded its {}-byte stdout limit",
            plan.label, plan.max_stdout
        )));
    }
    let stderr_text = Redactor::redact_text(&String::from_utf8_lossy(&stderr), None);
    if status.success() {
        return Ok(CommandOutput { stdout });
    }
    let summary = if stderr_text.trim().is_empty() {
        "no stderr output".to_owned()
    } else {
        stderr_text.trim().to_owned()
    };
    Err(HermesError::Provider(format!(
        "{} command exited with {}: {}",
        plan.label,
        exit_description(status),
        crate::http::truncate_chars(&summary, 2_048)
    )))
}

/// Reject empty/NUL-bearing invocations before touching the process table.
fn validate_invocation(program: &str, args: &[String]) -> HermesResult<()> {
    if program.trim().is_empty() {
        return Err(HermesError::Validation(
            "command program must not be empty".to_owned(),
        ));
    }
    if program.contains('\0') {
        return Err(HermesError::Validation(
            "command program must not contain NUL bytes".to_owned(),
        ));
    }
    for (index, argument) in args.iter().enumerate() {
        if argument.contains('\0') {
            return Err(HermesError::Validation(format!(
                "command argument {index} must not contain NUL bytes"
            )));
        }
    }
    Ok(())
}

/// Human-readable exit description without panicking on signal exits.
fn exit_description(status: ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exit code {code}"),
        None => format!("signal ({status})"),
    }
}

/// Read at most `limit` bytes, reporting whether the stream continued past it.
async fn read_limited<R>(mut reader: R, limit: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut payload = Vec::new();
    let mut buffer = [0_u8; READ_CHUNK_BYTES];
    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            return Ok((payload, false));
        }
        let capacity = limit.saturating_sub(payload.len());
        if read > capacity {
            payload.extend_from_slice(&buffer[..capacity]);
            return Ok((payload, true));
        }
        payload.extend_from_slice(&buffer[..read]);
    }
}

/// Await one bounded pipe reader, aborting cleanly on a stuck descendant.
async fn await_reader(
    task: JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
    label: &str,
    stream: &str,
) -> HermesResult<(Vec<u8>, bool)> {
    match tokio::time::timeout(DRAIN_TIMEOUT, task).await {
        Ok(Ok(Ok(value))) => Ok(value),
        Ok(Ok(Err(error))) => Err(HermesError::Io(error)),
        Ok(Err(error)) => Err(HermesError::Provider(format!(
            "{label} {stream} reader task failed: {error}"
        ))),
        Err(_) => Err(HermesError::Timeout(format!(
            "{label} {stream} reader did not finish within {DRAIN_TIMEOUT:?}"
        ))),
    }
}

/// Render `{placeholder}` tokens in an argv template without shell interpolation.
///
/// Substitution is single-pass: placeholder-like text inside a caller-supplied value
/// is inserted literally and never rescanned, so request text cannot smuggle a
/// `{output}` or `{format}` token into a later replacement.
pub(crate) fn render_args(template: &[String], values: &[(&str, &str)]) -> Vec<String> {
    template
        .iter()
        .map(|argument| render_template(argument, values))
        .collect()
}

/// Substitute the earliest matching placeholder in one template argument.
fn render_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut output = String::with_capacity(template.len());
    let mut cursor = 0_usize;
    while cursor < template.len() {
        let remainder = &template[cursor..];
        let next = values
            .iter()
            .filter_map(|(key, value)| remainder.find(key).map(|position| (position, *key, *value)))
            .min_by_key(|(position, _, _)| *position);
        let Some((position, key, value)) = next else {
            output.push_str(remainder);
            break;
        };
        output.push_str(&remainder[..position]);
        output.push_str(value);
        cursor += position + key.len();
    }
    output
}

/// Whether any argument in `template` contains `placeholder`.
pub(crate) fn contains_placeholder(template: &[String], placeholder: &str) -> bool {
    template
        .iter()
        .any(|argument| argument.contains(placeholder))
}

/// Owner-scoped temporary file removed on drop.
pub(crate) struct TempMediaFile {
    /// Absolute path inside the system temporary directory.
    path: PathBuf,
}

impl TempMediaFile {
    /// Create a new private temporary file containing `bytes`.
    pub(crate) fn create(prefix: &str, extension: &str, bytes: &[u8]) -> HermesResult<Self> {
        let path = unique_temp_path(prefix, extension);
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = match options.open(&path) {
            Ok(file) => file,
            Err(error) => return Err(HermesError::Io(error)),
        };
        if let Err(error) = file.write_all(bytes) {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return Err(HermesError::Io(error));
        }
        Ok(Self { path })
    }

    /// Reserve a unique path for a child process to create, removed on drop.
    pub(crate) fn reserve(prefix: &str, extension: &str) -> Self {
        Self {
            path: unique_temp_path(prefix, extension),
        }
    }

    /// Borrow the managed temporary path.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                path = %self.path.display(),
                %error,
                "failed to remove temporary media file"
            );
        }
    }
}

/// Build a collision-resistant path in the system temporary directory.
fn unique_temp_path(prefix: &str, extension: &str) -> PathBuf {
    let safe_prefix: String = prefix
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || *character == '-')
        .take(32)
        .collect();
    let safe_prefix = if safe_prefix.is_empty() {
        "media".to_owned()
    } else {
        safe_prefix
    };
    let safe_extension: String = extension
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .collect();
    let file_name = if safe_extension.is_empty() {
        format!("hermes-{safe_prefix}-{}", Uuid::new_v4().simple())
    } else {
        format!(
            "hermes-{safe_prefix}-{}.{safe_extension}",
            Uuid::new_v4().simple()
        )
    };
    std::env::temp_dir().join(file_name)
}

/// Read a file while enforcing a hard byte cap before allocation.
pub(crate) fn read_file_bounded(path: &Path, limit: usize, label: &str) -> HermesResult<Vec<u8>> {
    let metadata = std::fs::metadata(path)?;
    if !metadata.is_file() {
        return Err(HermesError::Validation(format!(
            "{label} path '{}' is not a regular file",
            path.display()
        )));
    }
    let declared = usize::try_from(metadata.len()).unwrap_or(usize::MAX);
    if declared > limit {
        return Err(HermesError::Provider(format!(
            "{label} file '{}' is {declared} bytes, exceeding the {limit}-byte limit",
            path.display()
        )));
    }
    let file = std::fs::File::open(path)?;
    let cap = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let mut reader = file.take(cap);
    let mut payload = Vec::new();
    reader.read_to_end(&mut payload)?;
    if payload.len() > limit {
        return Err(HermesError::Provider(format!(
            "{label} file '{}' exceeded the {limit}-byte limit while reading",
            path.display()
        )));
    }
    Ok(payload)
}
