//! Bridge to a standalone `evolve` executable with strict argument arrays,
//! allowlisted environment propagation, bounded output capture, and timeouts.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::ffi::{OsStr, OsString};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};

use hermes_core::{HermesError, HermesResult};

/// Environment variable naming an explicit executable override.
pub const EVOLVE_BIN_ENV: &str = "HERMES_EVOLVE_BIN";
/// Default executable name searched on `PATH`.
pub const DEFAULT_EVOLVE_BIN_NAME: &str = "evolve";
/// Maximum captured bytes per output stream (4 MiB).
pub const MAX_EVOLVE_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
/// Default execution timeout in seconds.
pub const DEFAULT_EVOLVE_TIMEOUT_SECS: u64 = 300;
/// Maximum allowed execution timeout in seconds.
pub const MAX_EVOLVE_TIMEOUT_SECS: u64 = 3600;
/// Maximum time to wait for pipe capture after the child exits or is killed.
const PIPE_DRAIN_GRACE: Duration = Duration::from_millis(500);

/// Resolution source for an explicitly provided executable path.
const SOURCE_OVERRIDE: &str = "override";
/// Resolution source for an executable discovered through `PATH`.
const SOURCE_PATH: &str = "path";

/// Environment variables forwarded to the child process when present.
const fn allowed_env_vars() -> &'static [&'static str] {
    &[
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "NO_COLOR",
        "OPENAI_BASE_URL",
        "HERMES_MODEL",
        "EVOLUTION_LOCAL_MODEL",
    ]
}

/// Configuration for one bridge invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveBridgeConfig {
    /// Explicit executable path or a path supplied through the environment.
    pub binary_override: Option<PathBuf>,
    /// Hermes home directory exported as `HERMES_HOME`.
    pub hermes_home: PathBuf,
    /// Optional checkout directory exported when present.
    pub agent_repo: Option<PathBuf>,
    /// Maximum runtime before the child process is terminated.
    pub timeout: Duration,
    /// Maximum captured bytes for each output stream.
    pub max_output_bytes: usize,
    /// Additional ambient environment variable names forwarded on explicit opt-in.
    ///
    /// Defaults to empty so ambient credentials are never inherited. Names must
    /// be non-empty, contain no NUL bytes, and contain no `=` separators.
    pub forward_env: Vec<String>,
}

impl EvolveBridgeConfig {
    /// Create a configuration with default timeout and output bounds.
    pub fn new(hermes_home: PathBuf) -> Self {
        Self {
            binary_override: None,
            hermes_home,
            agent_repo: None,
            timeout: Duration::from_secs(DEFAULT_EVOLVE_TIMEOUT_SECS),
            max_output_bytes: MAX_EVOLVE_OUTPUT_BYTES,
            forward_env: Vec::new(),
        }
    }
}

/// Supported subcommands for the external executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvolveSubcommand {
    /// Print version metadata.
    Version,
    /// Verify and summarize the embedded continuation manifest.
    Continuation,
    /// Validate a skill document or target suite.
    Validate {
        /// Skill document or target suite JSON file to validate.
        file: PathBuf,
        /// Optional maximum skill size in characters.
        max_skill_size: Option<usize>,
    },
    /// Run a verification target.
    Verify {
        /// Verification subcommand to run.
        command: String,
        /// Additional arguments forwarded to the verification subcommand.
        args: Vec<String>,
    },
    /// Inspect a saved run directory.
    Report {
        /// Directory containing saved run artifacts.
        run_dir: PathBuf,
    },
    /// Run the skill workflow.
    Skill {
        /// Skill name, directory path, or `SKILL.md` path.
        skill: String,
        /// Optional hermes-agent repository path used for skill discovery.
        hermes_path: Option<PathBuf>,
        /// Golden dataset path or output path for generated datasets.
        dataset: Option<PathBuf>,
        /// Model identifier for the optimizer role.
        optimizer_model: Option<String>,
        /// Model identifier for the evaluation role.
        eval_model: Option<String>,
        /// Directory receiving run artifacts.
        output_dir: Option<PathBuf>,
        /// Validate setup and return without running the optimizer.
        dry_run: bool,
        /// Overwrite the source skill after a significant improvement.
        apply: bool,
        /// Maximum optimization iterations.
        max_iterations: Option<usize>,
        /// Additional arguments forwarded verbatim.
        extra_args: Vec<String>,
    },
}

impl EvolveSubcommand {
    /// Validate structural invariants that argument construction cannot express.
    pub fn validate(&self) -> HermesResult<()> {
        if let Self::Verify { command, .. } = self
            && command.trim().is_empty()
        {
            return Err(HermesError::Validation(
                "evolve verify command must not be empty".to_owned(),
            ));
        }
        Ok(())
    }

    /// Build the strict argument array for this subcommand.
    ///
    /// When `json` is true, `--json` is placed before the subcommand. Callers
    /// should invoke [`Self::validate`] (or use [`run_evolve`]) so empty
    /// `verify` commands are rejected.
    pub fn to_args(&self, json: bool) -> Vec<String> {
        let mut args = Vec::new();
        if json {
            args.push("--json".to_owned());
        }
        match self {
            Self::Version => args.push("version".to_owned()),
            Self::Continuation => args.push("continuation".to_owned()),
            Self::Validate {
                file,
                max_skill_size,
            } => {
                args.push("validate".to_owned());
                args.push("--file".to_owned());
                args.push(path_argument(file));
                if let Some(max_skill_size) = max_skill_size {
                    args.push("--max-skill-size".to_owned());
                    args.push(max_skill_size.to_string());
                }
            }
            Self::Verify {
                command,
                args: extra,
            } => {
                args.push("verify".to_owned());
                args.push(command.clone());
                args.extend(extra.iter().cloned());
            }
            Self::Report { run_dir } => {
                args.push("report".to_owned());
                args.push("--run-dir".to_owned());
                args.push(path_argument(run_dir));
            }
            Self::Skill {
                skill,
                hermes_path,
                dataset,
                optimizer_model,
                eval_model,
                output_dir,
                dry_run,
                apply,
                max_iterations,
                extra_args,
            } => {
                args.push("skill".to_owned());
                args.push("--skill".to_owned());
                args.push(skill.clone());
                if let Some(path) = hermes_path {
                    args.push("--hermes-path".to_owned());
                    args.push(path_argument(path));
                }
                if let Some(path) = dataset {
                    args.push("--dataset".to_owned());
                    args.push(path_argument(path));
                }
                if let Some(model) = optimizer_model {
                    args.push("--optimizer-model".to_owned());
                    args.push(model.clone());
                }
                if let Some(model) = eval_model {
                    args.push("--eval-model".to_owned());
                    args.push(model.clone());
                }
                if let Some(path) = output_dir {
                    args.push("--output-dir".to_owned());
                    args.push(path_argument(path));
                }
                if *dry_run {
                    args.push("--dry-run".to_owned());
                }
                if *apply {
                    args.push("--apply".to_owned());
                }
                if let Some(max_iterations) = max_iterations {
                    args.push("--max-iterations".to_owned());
                    args.push(max_iterations.to_string());
                }
                args.extend(extra_args.iter().cloned());
            }
        }
        args
    }
}

/// Resolved executable location and how it was selected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveBinaryInfo {
    /// Resolved executable path.
    pub path: PathBuf,
    /// Resolution mechanism (`"override"` or `"path"`).
    pub source: &'static str,
}

/// Captured outcome of one bridge invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvolveRunOutcome {
    /// Process exit status code (`-1` when unavailable).
    pub exit_code: i32,
    /// Captured standard output text.
    pub stdout: String,
    /// Captured standard error text.
    pub stderr: String,
    /// Whether either stream exceeded the configured capture limit.
    pub truncated: bool,
}

fn path_argument(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn has_nul(value: &OsStr) -> bool {
    value.as_encoded_bytes().contains(&0)
}

#[cfg(unix)]
fn executable_mode(metadata: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;

    metadata.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
const fn executable_mode(_metadata: &std::fs::Metadata) -> bool {
    true
}

fn is_regular_executable(metadata: &std::fs::Metadata) -> bool {
    metadata.is_file() && executable_mode(metadata)
}

fn resolve_override_binary(path: &Path) -> HermesResult<EvolveBinaryInfo> {
    let raw = path.as_os_str();
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "evolve binary path must not be empty".to_owned(),
        ));
    }
    if has_nul(raw) {
        return Err(HermesError::Security(
            "evolve binary path must not contain NUL bytes".to_owned(),
        ));
    }
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let display = path.display();
            return Err(HermesError::NotFound(format!(
                "evolve binary not found: {display}"
            )));
        }
        Err(error) => return Err(HermesError::Io(error)),
    };
    if metadata.file_type().is_symlink() {
        let display = path.display();
        return Err(HermesError::Security(format!(
            "refusing symlink evolve binary: {display}"
        )));
    }
    if !metadata.is_file() {
        let display = path.display();
        return Err(HermesError::Security(format!(
            "evolve binary must be a regular file: {display}"
        )));
    }
    if !executable_mode(&metadata) {
        let display = path.display();
        return Err(HermesError::Validation(format!(
            "evolve binary is not executable: {display}"
        )));
    }
    Ok(EvolveBinaryInfo {
        path: path.to_path_buf(),
        source: SOURCE_OVERRIDE,
    })
}

fn search_path_binary(path_var: &OsStr) -> HermesResult<EvolveBinaryInfo> {
    for directory in std::env::split_paths(path_var) {
        if directory.as_os_str().is_empty() || has_nul(directory.as_os_str()) {
            continue;
        }
        let candidate = directory.join(DEFAULT_EVOLVE_BIN_NAME);
        if has_nul(candidate.as_os_str()) {
            continue;
        }
        let Ok(metadata) = std::fs::metadata(&candidate) else {
            continue;
        };
        if is_regular_executable(&metadata) {
            return Ok(EvolveBinaryInfo {
                path: candidate,
                source: SOURCE_PATH,
            });
        }
    }
    Err(HermesError::NotFound(format!(
        "evolve binary '{DEFAULT_EVOLVE_BIN_NAME}' not found in PATH"
    )))
}

/// Resolve the external binary from an explicit override or `PATH`.
///
/// Explicit overrides reject empty paths, NUL bytes, symlinks, missing paths,
/// non-regular files, and non-executable files. `PATH` searches skip empty or
/// NUL-containing entries and select the first regular executable file.
pub fn resolve_evolve_binary(
    override_path: Option<&Path>,
    path_var: Option<&OsStr>,
) -> HermesResult<EvolveBinaryInfo> {
    if let Some(path) = override_path {
        return resolve_override_binary(path);
    }
    let Some(path_var) = path_var else {
        return Err(HermesError::NotFound(format!(
            "evolve binary '{DEFAULT_EVOLVE_BIN_NAME}' not found: PATH is unset"
        )));
    };
    search_path_binary(path_var)
}

fn clamped_timeout(timeout: Duration) -> Duration {
    timeout.clamp(
        Duration::from_secs(1),
        Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS),
    )
}

fn resolve_binary_from_env<F>(
    config: &EvolveBridgeConfig,
    env_lookup: &F,
) -> HermesResult<EvolveBinaryInfo>
where
    F: Fn(&str) -> Option<OsString>,
{
    let override_path = config.binary_override.clone().or_else(|| {
        env_lookup(EVOLVE_BIN_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    });
    let path_var = env_lookup("PATH");
    resolve_evolve_binary(override_path.as_deref(), path_var.as_deref())
}

fn configure_command<F>(command: &mut Command, config: &EvolveBridgeConfig, env_lookup: &F)
where
    F: Fn(&str) -> Option<OsString>,
{
    command.env_clear();
    for &name in allowed_env_vars() {
        if let Some(value) = env_lookup(name) {
            command.env(name, value);
        }
    }
    for name in &config.forward_env {
        if let Some(value) = env_lookup(name) {
            command.env(name, value);
        }
    }
    command.env("HERMES_HOME", &config.hermes_home);
    if let Some(checkout) = &config.agent_repo {
        command.env("HERMES_AGENT_REPO", checkout);
    }
}

fn reject_nul_argument(argument: &str) -> HermesResult<()> {
    if argument.contains('\0') {
        return Err(HermesError::Validation(
            "evolve arguments must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

fn validate_forward_env(names: &[String]) -> HermesResult<()> {
    for name in names {
        if name.contains('\0') {
            return Err(HermesError::Validation(
                "forward_env variable names must not contain NUL bytes".to_owned(),
            ));
        }
        if name.trim().is_empty() {
            return Err(HermesError::Validation(
                "forward_env variable names must not be empty".to_owned(),
            ));
        }
        if name.contains('=') {
            return Err(HermesError::Validation(
                "forward_env variable names must not contain '='".to_owned(),
            ));
        }
    }
    Ok(())
}

enum CaptureEvent {
    Data(Vec<u8>),
    Finished { truncated: bool },
    Failed(std::io::Error),
}

type CaptureReceiver = Receiver<CaptureEvent>;

fn capture_stream<R>(mut reader: R, limit: usize, sender: &mpsc::Sender<CaptureEvent>)
where
    R: Read,
{
    let mut buffer = [0_u8; 8192];
    let mut captured = 0_usize;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => {
                let _ = sender.send(CaptureEvent::Finished { truncated: false });
                return;
            }
            Ok(read_bytes) => {
                let remaining = limit.saturating_sub(captured);
                let keep = read_bytes.min(remaining);
                if keep > 0
                    && sender
                        .send(CaptureEvent::Data(buffer[..keep].to_vec()))
                        .is_err()
                {
                    return;
                }
                captured = captured.saturating_add(keep);
                if read_bytes > remaining {
                    let _ = sender.send(CaptureEvent::Finished { truncated: true });
                    return;
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => {
                let _ = sender.send(CaptureEvent::Failed(error));
                return;
            }
        }
    }
}

fn spawn_capture<R>(reader: R, limit: usize, name: &str) -> std::io::Result<CaptureReceiver>
where
    R: Read + Send + 'static,
{
    let (sender, receiver) = mpsc::channel();
    let _ = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || capture_stream(reader, limit, &sender))?;
    Ok(receiver)
}

fn capture_disconnected_error() -> HermesError {
    HermesError::Io(std::io::Error::other(
        "evolve output reader terminated unexpectedly",
    ))
}

fn drain_capture(
    receiver: Option<CaptureReceiver>,
    deadline: Instant,
) -> HermesResult<(Vec<u8>, bool)> {
    let Some(receiver) = receiver else {
        return Ok((Vec::new(), false));
    };
    let mut bytes = Vec::new();
    let truncated = false;
    loop {
        let event = match receiver.try_recv() {
            Ok(event) => event,
            Err(TryRecvError::Empty) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Ok((bytes, truncated));
                }
                match receiver.recv_timeout(remaining) {
                    Ok(event) => event,
                    Err(RecvTimeoutError::Timeout) => return Ok((bytes, truncated)),
                    Err(RecvTimeoutError::Disconnected) => {
                        return Err(capture_disconnected_error());
                    }
                }
            }
            Err(TryRecvError::Disconnected) => return Err(capture_disconnected_error()),
        };
        match event {
            CaptureEvent::Data(chunk) => bytes.extend(chunk),
            CaptureEvent::Finished {
                truncated: stream_truncated,
            } => return Ok((bytes, truncated || stream_truncated)),
            CaptureEvent::Failed(error) => return Err(HermesError::Io(error)),
        }
    }
}

fn wait_with_timeout(child: &mut Child, timeout: Duration) -> HermesResult<ExitStatus> {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let seconds = timeout.as_secs();
                    return Err(HermesError::Timeout(format!(
                        "evolve timed out after {seconds}s"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        }
    }
}

fn run_evolve_with_env<F>(
    config: &EvolveBridgeConfig,
    subcommand: &EvolveSubcommand,
    json: bool,
    env_lookup: &F,
) -> HermesResult<EvolveRunOutcome>
where
    F: Fn(&str) -> Option<OsString>,
{
    subcommand.validate()?;
    let args = subcommand.to_args(json);
    for argument in &args {
        reject_nul_argument(argument)?;
    }
    if has_nul(config.hermes_home.as_os_str()) {
        return Err(HermesError::Validation(
            "HERMES_HOME must not contain NUL bytes".to_owned(),
        ));
    }
    if let Some(checkout) = &config.agent_repo
        && has_nul(checkout.as_os_str())
    {
        return Err(HermesError::Validation(
            "HERMES_AGENT_REPO must not contain NUL bytes".to_owned(),
        ));
    }
    validate_forward_env(&config.forward_env)?;
    let timeout = clamped_timeout(config.timeout);
    let max_output_bytes = config.max_output_bytes.min(MAX_EVOLVE_OUTPUT_BYTES);
    let binary = resolve_binary_from_env(config, env_lookup)?;

    let mut command = Command::new(&binary.path);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_command(&mut command, config, env_lookup);

    let mut child = command.spawn()?;
    let stdout_reader = match child.stdout.take() {
        Some(pipe) => match spawn_capture(pipe, max_output_bytes, "evolve-stdout") {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        },
        None => None,
    };
    let stderr_reader = match child.stderr.take() {
        Some(pipe) => match spawn_capture(pipe, max_output_bytes, "evolve-stderr") {
            Ok(handle) => Some(handle),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(HermesError::Io(error));
            }
        },
        None => None,
    };
    let status = wait_with_timeout(&mut child, timeout)?;
    let drain_deadline = Instant::now() + PIPE_DRAIN_GRACE;
    let (stdout_bytes, stdout_truncated) = drain_capture(stdout_reader, drain_deadline)?;
    let (stderr_bytes, stderr_truncated) = drain_capture(stderr_reader, drain_deadline)?;
    let exit_code = status.code().unwrap_or(-1);
    Ok(EvolveRunOutcome {
        exit_code,
        stdout: String::from_utf8_lossy(&stdout_bytes).into_owned(),
        stderr: String::from_utf8_lossy(&stderr_bytes).into_owned(),
        truncated: stdout_truncated || stderr_truncated,
    })
}

/// Run the resolved `evolve` binary with a strict argument array.
///
/// Arguments are rejected when they contain NUL bytes, the timeout is clamped
/// to `1..=MAX_EVOLVE_TIMEOUT_SECS`, the environment is cleared and rebuilt
/// from an explicit non-secret allowlist plus explicit `forward_env` opt-ins,
/// `HERMES_HOME`, and optional `HERMES_AGENT_REPO`, and each output stream is
/// captured with a bounded limit and bounded post-exit drain grace.
pub fn run_evolve(
    config: &EvolveBridgeConfig,
    subcommand: &EvolveSubcommand,
    json: bool,
) -> HermesResult<EvolveRunOutcome> {
    run_evolve_with_env(config, subcommand, json, &|name: &str| {
        std::env::var_os(name)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    #[cfg(unix)]
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use hermes_core::HermesError;
    use tempfile::tempdir;

    use super::{
        EvolveBridgeConfig, EvolveSubcommand, MAX_EVOLVE_TIMEOUT_SECS, allowed_env_vars,
        clamped_timeout, resolve_evolve_binary, run_evolve_with_env,
    };

    #[cfg(unix)]
    use super::{
        DEFAULT_EVOLVE_BIN_NAME, EVOLVE_BIN_ENV, EvolveRunOutcome, MAX_EVOLVE_OUTPUT_BYTES,
        run_evolve,
    };

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[cfg(unix)]
    fn write_script(path: &Path, body: &str) {
        use std::io::Write;
        use std::os::unix::fs::PermissionsExt;

        let tmp = path.with_extension("tmp");
        let mut file = std::fs::File::create(&tmp).unwrap();
        file.write_all(body.as_bytes()).unwrap();
        file.sync_all().unwrap();
        drop(file);
        let mut permissions = std::fs::metadata(&tmp).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&tmp, permissions).unwrap();
        std::fs::rename(&tmp, path).unwrap();
    }

    #[cfg(unix)]
    fn retry_executable_busy<T>(
        mut run: impl FnMut() -> hermes_core::HermesResult<T>,
    ) -> hermes_core::HermesResult<T> {
        match run() {
            Err(HermesError::Io(error))
                if error.kind() == std::io::ErrorKind::ExecutableFileBusy =>
            {
                run()
            }
            result => result,
        }
    }

    #[cfg(unix)]
    fn run_stub(
        config: &EvolveBridgeConfig,
        subcommand: &EvolveSubcommand,
        json: bool,
        env: &[(&str, &str)],
    ) -> hermes_core::HermesResult<EvolveRunOutcome> {
        let lookup: BTreeMap<String, OsString> = env
            .iter()
            .map(|(key, value)| ((*key).to_owned(), OsString::from(value)))
            .collect();
        retry_executable_busy(|| {
            run_evolve_with_env(config, subcommand, json, &|name| lookup.get(name).cloned())
        })
    }

    #[test]
    fn builds_argument_arrays_without_json() {
        assert_eq!(EvolveSubcommand::Version.to_args(false), argv(&["version"]));
        assert_eq!(
            EvolveSubcommand::Continuation.to_args(false),
            argv(&["continuation"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("SKILL.md"),
                max_skill_size: None,
            }
            .to_args(false),
            argv(&["validate", "--file", "SKILL.md"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("suite.json"),
                max_skill_size: Some(4096),
            }
            .to_args(false),
            argv(&[
                "validate",
                "--file",
                "suite.json",
                "--max-skill-size",
                "4096",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: Vec::new(),
            }
            .to_args(false),
            argv(&["verify", "workload-reach"])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: vec!["--host".to_owned(), "example.invalid".to_owned()],
            }
            .to_args(false),
            argv(&["verify", "workload-reach", "--host", "example.invalid"])
        );
        assert_eq!(
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("run"),
            }
            .to_args(false),
            argv(&["report", "--run-dir", "run"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: None,
                eval_model: None,
                output_dir: None,
                dry_run: false,
                apply: false,
                max_iterations: None,
                extra_args: Vec::new(),
            }
            .to_args(false),
            argv(&["skill", "--skill", "review"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: Some(PathBuf::from("repo")),
                dataset: Some(PathBuf::from("set.jsonl")),
                optimizer_model: Some("opt-model".to_owned()),
                eval_model: Some("eval-model".to_owned()),
                output_dir: Some(PathBuf::from("runs")),
                dry_run: true,
                apply: true,
                max_iterations: Some(3),
                extra_args: vec!["--extra".to_owned(), "value".to_owned()],
            }
            .to_args(false),
            argv(&[
                "skill",
                "--skill",
                "review",
                "--hermes-path",
                "repo",
                "--dataset",
                "set.jsonl",
                "--optimizer-model",
                "opt-model",
                "--eval-model",
                "eval-model",
                "--output-dir",
                "runs",
                "--dry-run",
                "--apply",
                "--max-iterations",
                "3",
                "--extra",
                "value",
            ])
        );
    }

    #[test]
    fn places_json_before_every_subcommand() {
        assert_eq!(
            EvolveSubcommand::Version.to_args(true),
            argv(&["--json", "version"])
        );
        assert_eq!(
            EvolveSubcommand::Continuation.to_args(true),
            argv(&["--json", "continuation"])
        );
        assert_eq!(
            EvolveSubcommand::Validate {
                file: PathBuf::from("suite.json"),
                max_skill_size: Some(2048),
            }
            .to_args(true),
            argv(&[
                "--json",
                "validate",
                "--file",
                "suite.json",
                "--max-skill-size",
                "2048",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Verify {
                command: "workload-reach".to_owned(),
                args: vec!["--host".to_owned(), "example.invalid".to_owned()],
            }
            .to_args(true),
            argv(&[
                "--json",
                "verify",
                "workload-reach",
                "--host",
                "example.invalid",
            ])
        );
        assert_eq!(
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("run"),
            }
            .to_args(true),
            argv(&["--json", "report", "--run-dir", "run"])
        );
        assert_eq!(
            EvolveSubcommand::Skill {
                skill: "review".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: Some("opt-model".to_owned()),
                eval_model: Some("eval-model".to_owned()),
                output_dir: None,
                dry_run: true,
                apply: false,
                max_iterations: Some(2),
                extra_args: vec!["--flag".to_owned()],
            }
            .to_args(true),
            argv(&[
                "--json",
                "skill",
                "--skill",
                "review",
                "--optimizer-model",
                "opt-model",
                "--eval-model",
                "eval-model",
                "--dry-run",
                "--max-iterations",
                "2",
                "--flag",
            ])
        );
    }

    #[test]
    fn rejects_nul_bytes_in_arguments() {
        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let bad_commands = [
            EvolveSubcommand::Validate {
                file: PathBuf::from("bad\0file"),
                max_skill_size: None,
            },
            EvolveSubcommand::Verify {
                command: "bad\0target".to_owned(),
                args: Vec::new(),
            },
            EvolveSubcommand::Report {
                run_dir: PathBuf::from("bad\0run"),
            },
            EvolveSubcommand::Skill {
                skill: "ok".to_owned(),
                hermes_path: None,
                dataset: None,
                optimizer_model: None,
                eval_model: None,
                output_dir: None,
                dry_run: false,
                apply: false,
                max_iterations: None,
                extra_args: vec!["--flag\0".to_owned()],
            },
        ];
        let env = |_: &str| -> Option<OsString> { None };
        for command in bad_commands {
            let error = run_evolve_with_env(&config, &command, false, &env).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("NUL"), "{error}");
        }
    }

    #[test]
    fn rejects_empty_or_whitespace_verify_command() {
        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let env = |_: &str| -> Option<OsString> { None };
        for command in ["", "   ", "\t\n"] {
            let error = run_evolve_with_env(
                &config,
                &EvolveSubcommand::Verify {
                    command: command.to_owned(),
                    args: vec!["--ok".to_owned()],
                },
                false,
                &env,
            )
            .unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("must not be empty"), "{error}");
        }
    }

    #[test]
    fn default_allowlist_and_forward_env_exclude_ambient_secrets() {
        let config = EvolveBridgeConfig::new(PathBuf::from("home"));
        assert_eq!(config.forward_env, Vec::<String>::new());
        let allowed = allowed_env_vars();
        assert!(!allowed.contains(&"OPENAI_API_KEY"));
        assert!(!allowed.contains(&"AWS_SECRET_ACCESS_KEY"));
        assert!(allowed.contains(&"OPENAI_BASE_URL"));
    }

    #[test]
    fn rejects_invalid_forward_env_names() {
        let mut config = EvolveBridgeConfig::new(PathBuf::from("home"));
        let env = |_: &str| -> Option<OsString> { None };
        for name in [
            String::new(),
            "   ".to_owned(),
            "BAD\0NAME".to_owned(),
            "BAD=NAME".to_owned(),
        ] {
            config.forward_env = vec![name];
            let error =
                run_evolve_with_env(&config, &EvolveSubcommand::Version, false, &env).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
        }
    }

    #[test]
    fn clamps_timeout_bounds() {
        assert_eq!(clamped_timeout(Duration::ZERO), Duration::from_secs(1));
        assert_eq!(
            clamped_timeout(Duration::from_millis(250)),
            Duration::from_secs(1)
        );
        assert_eq!(
            clamped_timeout(Duration::from_secs(15)),
            Duration::from_secs(15)
        );
        assert_eq!(
            clamped_timeout(Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS + 1)),
            Duration::from_secs(MAX_EVOLVE_TIMEOUT_SECS)
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolves_override_and_path_executables() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nexit 0\n");

        let override_info = resolve_evolve_binary(Some(&script), None).unwrap();
        assert_eq!(override_info.path, script);
        assert_eq!(override_info.source, "override");

        let path_var = dir.path().as_os_str().to_os_string();
        let path_info = resolve_evolve_binary(None, Some(path_var.as_os_str())).unwrap();
        assert_eq!(path_info.path, script);
        assert_eq!(path_info.source, "path");

        let first = tempdir().unwrap();
        let second = tempdir().unwrap();
        std::fs::write(first.path().join(DEFAULT_EVOLVE_BIN_NAME), "#!/bin/sh\n").unwrap();
        let second_script = second.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&second_script, "#!/bin/sh\nexit 0\n");
        let joined = std::env::join_paths([first.path(), second.path()]).unwrap();
        let found = resolve_evolve_binary(None, Some(joined.as_os_str())).unwrap();
        assert_eq!(found.path, second_script);
        assert_eq!(found.source, "path");
    }

    #[cfg(unix)]
    #[test]
    fn refuses_symlink_override() {
        let dir = tempdir().unwrap();
        let target = dir.path().join("real");
        write_script(&target, "#!/bin/sh\nexit 0\n");
        let link = dir.path().join("link");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let error = resolve_evolve_binary(Some(&link), None).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn rejects_missing_empty_nonregular_and_unset_binary() {
        let dir = tempdir().unwrap();
        assert!(matches!(
            resolve_evolve_binary(Some(Path::new("")), None).unwrap_err(),
            HermesError::Validation(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(Some(&dir.path().join("missing")), None).unwrap_err(),
            HermesError::NotFound(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(Some(dir.path()), None).unwrap_err(),
            HermesError::Security(_)
        ));
        assert!(matches!(
            resolve_evolve_binary(None, None).unwrap_err(),
            HermesError::NotFound(_)
        ));
        let empty_path = OsString::from("");
        assert!(matches!(
            resolve_evolve_binary(None, Some(empty_path.as_os_str())).unwrap_err(),
            HermesError::NotFound(_)
        ));

        #[cfg(unix)]
        {
            let plain = dir.path().join("plain");
            std::fs::write(&plain, "#!/bin/sh\n").unwrap();
            assert!(matches!(
                resolve_evolve_binary(Some(&plain), None).unwrap_err(),
                HermesError::Validation(_)
            ));
            let nul = PathBuf::from("evolve\0name");
            assert!(matches!(
                resolve_evolve_binary(Some(&nul), None).unwrap_err(),
                HermesError::Security(_)
            ));
        }
    }

    #[cfg(unix)]
    #[test]
    fn public_run_evolve_executes_override_binary() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'ok:%s\\n' \"${HERMES_HOME:-}\"\n",
        );
        let home = dir.path().join("home");
        let mut config = EvolveBridgeConfig::new(home.clone());
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = MAX_EVOLVE_OUTPUT_BYTES;

        let outcome =
            retry_executable_busy(|| run_evolve(&config, &EvolveSubcommand::Version, false))
                .unwrap();
        assert_eq!(outcome.exit_code, 0);
        let home_text = home.display().to_string();
        let expected = format!("ok:{home_text}");
        let stdout = outcome.stdout.as_str();
        assert!(stdout.contains(&expected), "{stdout}");
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_exports_home_and_scrubs_unlisted_env() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\n\
             printf 'home=%s\\n' \"${HERMES_HOME:-}\"\n\
             printf 'aws=%s\\n' \"${AWS_SECRET_ACCESS_KEY:-unset}\"\n\
             printf 'allowed=%s\\n' \"${NO_COLOR:-unset}\"\n\
             printf 'repo=%s\\n' \"${HERMES_AGENT_REPO:-unset}\"\n",
        );
        let home = dir.path().join("home");
        let checkout = dir.path().join("checkout");
        let mut config = EvolveBridgeConfig::new(home.clone());
        config.binary_override = Some(script);
        config.agent_repo = Some(checkout.clone());
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[
                ("HERMES_HOME", "ignored-home"),
                ("AWS_SECRET_ACCESS_KEY", "must-not-leak"),
                ("NO_COLOR", "1"),
            ],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        let home_text = home.display().to_string();
        let checkout_text = checkout.display().to_string();
        let expected_home = format!("home={home_text}");
        let expected_repo = format!("repo={checkout_text}");
        let stdout = outcome.stdout.as_str();
        assert!(stdout.contains(&expected_home), "{stdout}");
        assert!(stdout.contains("aws=unset"), "{stdout}");
        assert!(stdout.contains("allowed=1"), "{stdout}");
        assert!(stdout.contains(&expected_repo), "{stdout}");
        assert!(!stdout.contains("must-not-leak"));
        assert!(!stdout.contains("ignored-home"));
    }

    #[cfg(unix)]
    #[test]
    fn scrubs_ambient_openai_api_key_by_default() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'openai=%s\\n' \"${OPENAI_API_KEY:-unset}\"\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("OPENAI_API_KEY", "ambient-openai-secret")],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "openai=unset\n");
        assert!(!outcome.stdout.contains("ambient-openai-secret"));
    }

    #[cfg(unix)]
    #[test]
    fn explicit_forward_env_opt_in_forwards_named_variable() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'openai=%s\\n' \"${OPENAI_API_KEY:-unset}\"\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;
        config.forward_env = vec!["OPENAI_API_KEY".to_owned()];

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("OPENAI_API_KEY", "explicit-opt-in-value")],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "openai=explicit-opt-in-value\n");
    }

    #[cfg(unix)]
    #[test]
    fn surviving_descendant_cannot_hang_output_drain() {
        use std::time::Instant;

        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\nprintf 'parent-done\\n'\n(sleep 5) &\nexit 0\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 4096;

        let started = Instant::now();
        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[("PATH", "/usr/bin:/bin")],
        )
        .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "parent-done\n");
        assert!(elapsed < Duration::from_secs(3), "drain took {elapsed:?}");
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_truncates_output_streams() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(
            &script,
            "#!/bin/sh\n\
             (\n\
               i=0\n\
               while [ \"$i\" -lt 200 ]; do printf 'O'; i=$((i + 1)); done\n\
             ) &\n\
             (\n\
               i=0\n\
               while [ \"$i\" -lt 200 ]; do printf 'E' >&2; i=$((i + 1)); done\n\
             ) &\n\
             wait\n\
             exit 0\n",
        );
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_secs(5);
        config.max_output_bytes = 64;

        let outcome = run_stub(&config, &EvolveSubcommand::Continuation, false, &[]).unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert!(outcome.truncated);
        assert_eq!(outcome.stdout, "O".repeat(64));
        assert_eq!(outcome.stderr, "E".repeat(64));

        config.max_output_bytes = 512;
        let full = run_stub(&config, &EvolveSubcommand::Continuation, false, &[]).unwrap();
        assert_eq!(full.exit_code, 0);
        assert!(!full.truncated);
        assert_eq!(full.stdout, "O".repeat(200));
        assert_eq!(full.stderr, "E".repeat(200));
    }

    #[cfg(unix)]
    #[test]
    fn live_subprocess_timeout_kills_child() {
        use std::time::Instant;

        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nwhile :; do :; done\n");
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.binary_override = Some(script);
        config.timeout = Duration::from_millis(50);
        config.max_output_bytes = 1024;

        let started = Instant::now();
        let error = run_stub(&config, &EvolveSubcommand::Version, false, &[]).unwrap_err();
        let elapsed = started.elapsed();
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        assert!(elapsed < Duration::from_secs(5), "timeout took {elapsed:?}");
    }

    #[cfg(unix)]
    #[test]
    fn resolves_override_from_environment_variable() {
        let dir = tempdir().unwrap();
        let script = dir.path().join(DEFAULT_EVOLVE_BIN_NAME);
        write_script(&script, "#!/bin/sh\nprintf 'from-env\\n'\n");
        let mut config = EvolveBridgeConfig::new(dir.path().join("home"));
        config.timeout = Duration::from_secs(5);
        let script_value = script.to_string_lossy().into_owned();

        let outcome = run_stub(
            &config,
            &EvolveSubcommand::Version,
            false,
            &[(EVOLVE_BIN_ENV, script_value.as_str())],
        )
        .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.stdout, "from-env\n");
    }
}
