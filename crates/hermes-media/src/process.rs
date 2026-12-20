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
use tempfile::{Builder as TempDirBuilder, TempDir};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::task::JoinHandle;
use uuid::Uuid;

/// Deadline applied while draining output after the child exits.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Fixed read buffer used by the bounded pipe reader.
const READ_CHUNK_BYTES: usize = 8 * 1024;

struct ProcessGroupGuard {
    pid: Option<u32>,
}

impl ProcessGroupGuard {
    const fn new(pid: Option<u32>) -> Self {
        Self { pid }
    }

    fn kill(&self) {
        if let Some(pid) = self.pid {
            kill_process_group(pid);
        }
    }

    const fn disarm(&mut self) {
        self.pid = None;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

struct AbortOnDrop<T>(JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    use rustix::io::Errno;
    use rustix::process::{Pid, Signal, kill_process_group};

    if pid <= 1 {
        return;
    }
    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal command process group");
    }
}

#[cfg(not(unix))]
fn kill_process_group(_pid: u32) {}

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
    #[cfg(unix)]
    command.process_group(0);
    let mut child = command.spawn().map_err(|error| {
        HermesError::Provider(format!(
            "{} command could not start: {}",
            plan.label,
            Redactor::redact_text(&error.to_string(), None)
        ))
    })?;
    let mut process_group = ProcessGroupGuard::new(child.id());

    let stdout_pipe = child.stdout.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stdout pipe", plan.label))
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| {
        HermesError::Provider(format!("{} command produced no stderr pipe", plan.label))
    })?;
    let stdout_task = tokio::spawn(read_limited(stdout_pipe, plan.max_stdout));
    let stderr_task = tokio::spawn(read_limited(stderr_pipe, plan.max_stderr));

    let _stdin_task = if let Some(payload) = plan.stdin {
        let payload = payload.to_vec();
        let label = plan.label.to_owned();
        child.stdin.take().map(|mut stdin| {
            AbortOnDrop(tokio::spawn(async move {
                if let Err(error) = stdin.write_all(&payload).await {
                    tracing::debug!(%error, label, "command stdin closed early");
                }
                if let Err(error) = stdin.shutdown().await {
                    tracing::debug!(%error, label, "command stdin shutdown failed");
                }
            }))
        })
    } else {
        drop(child.stdin.take());
        None
    };

    let status = match tokio::time::timeout(plan.timeout, child.wait()).await {
        Ok(Ok(status)) => {
            process_group.disarm();
            status
        }
        Ok(Err(error)) => {
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Io(error));
        }
        Err(_) => {
            process_group.kill();
            match child.kill().await {
                Ok(()) => process_group.disarm(),
                Err(error) => {
                    tracing::debug!(%error, label = plan.label, "failed to kill timed-out command");
                }
            }
            match child.wait().await {
                Ok(_) => process_group.disarm(),
                Err(error) => {
                    tracing::debug!(%error, label = plan.label, "failed to reap timed-out command");
                }
            }
            stdout_task.abort();
            stderr_task.abort();
            return Err(HermesError::Timeout(format!(
                "{} command did not finish within {:?}",
                plan.label, plan.timeout
            )));
        }
    };

    let (stdout, stdout_truncated) = match await_reader(stdout_task, plan.label, "stdout").await {
        Ok(output) => output,
        Err(error) => {
            stderr_task.abort();
            return Err(error);
        }
    };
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

/// Capture at most `limit` bytes and drain the remainder to avoid a broken pipe.
async fn read_limited<R>(mut reader: R, limit: usize) -> std::io::Result<(Vec<u8>, bool)>
where
    R: AsyncRead + Unpin,
{
    let mut payload = Vec::new();
    let mut buffer = [0_u8; READ_CHUNK_BYTES];
    let mut truncated = false;
    loop {
        let read = reader.read(&mut buffer).await?;
        if read == 0 {
            return Ok((payload, truncated));
        }
        let capacity = limit.saturating_sub(payload.len());
        let retained = read.min(capacity);
        payload.extend_from_slice(&buffer[..retained]);
        truncated |= retained < read;
    }
}

/// Await one bounded pipe reader, aborting cleanly on a stuck descendant.
async fn await_reader(
    mut task: JoinHandle<std::io::Result<(Vec<u8>, bool)>>,
    label: &str,
    stream: &str,
) -> HermesResult<(Vec<u8>, bool)> {
    match tokio::time::timeout(DRAIN_TIMEOUT, &mut task).await {
        Ok(Ok(Ok(value))) => Ok(value),
        Ok(Ok(Err(error))) => Err(HermesError::Io(error)),
        Ok(Err(error)) => Err(HermesError::Provider(format!(
            "{label} {stream} reader task failed: {error}"
        ))),
        Err(_) => {
            task.abort();
            Err(HermesError::Timeout(format!(
                "{label} {stream} reader did not finish within {DRAIN_TIMEOUT:?}"
            )))
        }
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

/// Reject a substituted option value that could be parsed as a new flag.
///
/// Applies to `{model}`, `{language}`, and `{voice}` values that originate from a
/// model-facing request. A leading `-` must never become a fresh argv option, and
/// control characters (including NUL) are never valid option payloads.
pub(crate) fn validate_substituted_option(label: &str, value: &str) -> HermesResult<()> {
    if value.starts_with('-') {
        return Err(HermesError::Validation(format!(
            "{label} must not start with '-' when substituted into command arguments"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{label} must not contain control characters in command arguments"
        )));
    }
    Ok(())
}

/// Reject `{text}` values that would become a leading `-` option argument.
///
/// Text delivered on standard input (no `{text}` placeholder) never reaches argv. If
/// the placeholder starts an argv token, the value is accepted only when an earlier
/// template argument is the literal `--` end-of-options marker. Literal prefixes
/// before the placeholder keep the value inside one token, so they are not option
/// injection.
pub(crate) fn validate_text_argument(template: &[String], text: &str) -> HermesResult<()> {
    if !text.starts_with('-') {
        return Ok(());
    }
    let mut unguarded = false;
    for (index, argument) in template.iter().enumerate() {
        let Some(position) = argument.find("{text}") else {
            continue;
        };
        let guarded = template[..index].iter().any(|argument| argument == "--");
        if position == 0 && !guarded {
            unguarded = true;
        }
    }
    if unguarded {
        return Err(HermesError::Validation(
            "command text must not start with '-' unless the template inserts it after '--' or receives it on stdin"
                .to_owned(),
        ));
    }
    Ok(())
}

/// Owner-scoped temporary directory and file removed together on drop.
pub(crate) struct TempMediaFile {
    /// Private (mode `0700` on Unix) directory holding the media file.
    ///
    /// The field is never read directly; holding it keeps the directory alive so its
    /// `Drop` implementation removes the file and directory together.
    _directory: TempDir,
    /// Absolute path inside the private directory.
    path: PathBuf,
}

impl TempMediaFile {
    /// Create a new private temporary file containing `bytes`.
    pub(crate) fn create(prefix: &str, extension: &str, bytes: &[u8]) -> HermesResult<Self> {
        let directory = private_temp_dir()?;
        let path = directory.path().join(temp_file_name(prefix, extension));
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
        Ok(Self {
            _directory: directory,
            path,
        })
    }

    /// Reserve a unique path inside a private directory for a child to create.
    ///
    /// The containing directory is created by [`tempfile::Builder`] with owner-only
    /// permissions (explicitly `0700` on Unix), so no sibling `/tmp` user can race the
    /// path or pre-create a symlink for the child to follow.
    pub(crate) fn reserve(prefix: &str, extension: &str) -> HermesResult<Self> {
        let directory = private_temp_dir()?;
        let path = directory.path().join(temp_file_name(prefix, extension));
        Ok(Self {
            _directory: directory,
            path,
        })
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
        // The private `_directory` drops after this method and removes the empty directory.
    }
}

/// Create an owner-only temporary directory under the system temporary directory.
fn private_temp_dir() -> HermesResult<TempDir> {
    let directory = TempDirBuilder::new()
        .prefix("hermes-media-")
        .tempdir()
        .map_err(HermesError::Io)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o700))
            .map_err(HermesError::Io)?;
    }
    Ok(directory)
}

/// Build a collision-resistant file name for a private directory.
fn temp_file_name(prefix: &str, extension: &str) -> String {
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
    if safe_extension.is_empty() {
        format!("hermes-{safe_prefix}-{}", Uuid::new_v4().simple())
    } else {
        format!(
            "hermes-{safe_prefix}-{}.{safe_extension}",
            Uuid::new_v4().simple()
        )
    }
}

/// Read an already-open regular file while enforcing a hard byte cap.
pub(crate) fn read_open_file_bounded(
    file: std::fs::File,
    path: &Path,
    limit: usize,
    label: &str,
) -> HermesResult<Vec<u8>> {
    let metadata = file.metadata()?;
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

/// Read a confined file while enforcing a hard byte cap before allocation.
pub(crate) fn read_file_bounded(path: &Path, limit: usize, label: &str) -> HermesResult<Vec<u8>> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let file_name = path.file_name().ok_or_else(|| {
        HermesError::Validation(format!(
            "{label} path '{}' has no file name",
            path.display()
        ))
    })?;
    let policy = hermes_security::PathPolicy::new(parent)?;
    let (file, resolved) = policy.open_read_resolved(Path::new(file_name))?;
    read_open_file_bounded(file, &resolved, limit, label)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn read_file_bounded_accepts_absolute_temp_media_paths() {
        let file = TempMediaFile::create("read-test", "wav", b"audio").unwrap();
        assert_eq!(
            read_file_bounded(file.path(), 5, "test input").unwrap(),
            b"audio"
        );
        let error = read_file_bounded(file.path(), 4, "test input").unwrap_err();
        assert!(
            matches!(&error, HermesError::Provider(message) if message.contains("exceeding the 4-byte limit")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn bounded_reads_reject_symlinks_and_non_regular_files() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("audio.wav"), b"audio").unwrap();
        let link = directory.path().join("link.wav");
        symlink("audio.wav", &link).unwrap();
        let error = read_file_bounded(&link, 16, "test input").unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");

        let error = read_file_bounded(directory.path(), 16, "test input").unwrap_err();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        let file = std::fs::File::open(directory.path()).unwrap();
        let error = read_open_file_bounded(file, directory.path(), 16, "test input").unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("is not a regular file")),
            "{error:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn oversized_stderr_is_drained_without_sigpipe() {
        const STDERR_LIMIT: usize = 64 * 1024;

        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", "printf '%131072s' x >&2"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        command.process_group(0);
        let mut child = command.spawn().unwrap();
        let stderr = child.stderr.take().unwrap();
        let reader = tokio::spawn(read_limited(stderr, STDERR_LIMIT));
        let status = child.wait().await.unwrap();
        let (captured, truncated) = reader.await.unwrap().unwrap();

        assert!(status.success(), "verbose child failed: {status}");
        assert!(truncated);
        assert_eq!(captured.len(), STDERR_LIMIT);
        assert!(captured.iter().all(|byte| *byte == b' '));
    }

    #[cfg(unix)]
    fn process_is_running(pid: u32) -> bool {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else {
            return false;
        };
        stat.rsplit_once(") ")
            .and_then(|(_, fields)| fields.chars().next())
            .is_some_and(|state| !matches!(state, 'Z' | 'X'))
    }

    #[cfg(unix)]
    #[test]
    fn kill_process_group_terminates_dedicated_child_group() {
        use std::os::unix::process::{CommandExt as _, ExitStatusExt as _};

        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()
            .unwrap();
        let pid = child.id();
        assert!(pid > 1);
        assert!(child.try_wait().unwrap().is_none());

        kill_process_group(pid);

        let status = child.wait().unwrap();
        assert!(!status.success());
        assert!(status.signal().is_some(), "child exited normally: {status}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn command_timeout_kills_sleeping_grandchild() {
        let marker = TempMediaFile::reserve("group-kill", "pid").unwrap();
        let args = vec![
            "-c".to_owned(),
            "/bin/sleep 30 & echo $! > \"$1\"; wait".to_owned(),
            "sh".to_owned(),
            marker.path().to_string_lossy().into_owned(),
        ];
        let result = run_command(CommandPlan {
            program: "/bin/sh",
            args: &args,
            stdin: None,
            timeout: Duration::from_millis(500),
            max_stdout: 16,
            max_stderr: 64 * 1024,
            label: "process-group test",
        })
        .await;
        assert!(matches!(&result, Err(HermesError::Timeout(_))));

        let pid = std::fs::read_to_string(marker.path())
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        assert!(pid > 0);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while process_is_running(pid) && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(!process_is_running(pid), "grandchild {pid} survived");
    }
}
