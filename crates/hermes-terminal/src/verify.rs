//! Project verification recipes, loopback readiness polling, and Compose state parsing.
//!
//! Project commands are argv-only: no recipe accepts a shell string, and every
//! spawned process receives a filtered child environment built by
//! [`try_build_clean_env`](crate::bounded::try_build_clean_env). Readiness URLs
//! are restricted to explicit loopback HTTP(S) targets, and Compose output is
//! parsed from a size- and service-bounded JSON document.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::{Map, Value};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::task::{AbortHandle, JoinHandle};

use crate::bounded::{BoundedBuffer, try_build_clean_env};
use crate::process_group::{kill_optional_process_group, wait_and_cleanup_group};

/// Maximum bytes retained independently for captured `stdout` and `stderr`.
pub const MAX_VERIFY_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum number of argv entries accepted by a verify recipe.
pub const MAX_VERIFY_ARGS: usize = 64;

/// Maximum byte length of any single verify argv entry.
pub const MAX_VERIFY_ARG_BYTES: usize = 4096;

/// Maximum byte length of a verify recipe name.
pub const MAX_VERIFY_NAME_BYTES: usize = 64;

/// Minimum permitted verify recipe timeout.
pub const MIN_VERIFY_TIMEOUT: Duration = Duration::from_millis(1);

/// Maximum permitted verify recipe timeout.
pub const MAX_VERIFY_TIMEOUT: Duration = Duration::from_secs(600);

/// Maximum byte length of a readiness URL accepted by [`validate_readiness_url`].
pub const MAX_READINESS_URL_BYTES: usize = 4096;

/// Minimum readiness polling attempt count.
pub const MIN_READINESS_ATTEMPTS: u32 = 1;

/// Maximum readiness polling attempt count.
pub const MAX_READINESS_ATTEMPTS: u32 = 60;

/// Minimum delay between readiness polling attempts.
pub const MIN_READINESS_INTERVAL: Duration = Duration::from_millis(10);

/// Maximum delay between readiness polling attempts.
pub const MAX_READINESS_INTERVAL: Duration = Duration::from_secs(10);

/// Minimum timeout for one readiness probe attempt.
pub const MIN_READINESS_REQUEST_TIMEOUT: Duration = Duration::from_millis(100);

/// Maximum timeout for one readiness probe attempt.
pub const MAX_READINESS_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum accepted byte length of `docker compose ps --format json` output.
pub const MAX_COMPOSE_PS_INPUT_BYTES: usize = 256 * 1024;

/// Maximum number of Compose services accepted from one `ps` document.
pub const MAX_COMPOSE_SERVICES: usize = 128;

const READER_CHUNK_BYTES: usize = 8192;
const READER_DRAIN_GRACE: Duration = Duration::from_secs(2);
const REAP_GRACE: Duration = Duration::from_secs(2);
const MAX_READINESS_ERROR_BYTES: usize = 512;
const DEFAULT_COMPOSE_TIMEOUT: Duration = Duration::from_secs(120);

/// Ordered project verification phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VerifyPhase {
    /// Static checks and linting.
    Lint,
    /// Project tests.
    Test,
    /// Compilation or packaging.
    Build,
    /// Application start and readiness verification.
    VerifyApp,
    /// Live-state probe through `docker compose ps`.
    ComposeProbe,
}

impl VerifyPhase {
    /// Stable lowercase phase name used in reports and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lint => "lint",
            Self::Test => "test",
            Self::Build => "build",
            Self::VerifyApp => "verify-app",
            Self::ComposeProbe => "compose-probe",
        }
    }
}

/// Validated argv-only command recipe for one verification phase.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifyRecipe {
    /// Verification phase this recipe implements.
    pub phase: VerifyPhase,
    /// Stable, bounded, report-safe recipe name.
    pub name: String,
    /// Executable passed directly to [`Command::new`].
    pub program: String,
    /// Exact argv entries passed without shell interpretation.
    pub args: Vec<String>,
    /// Hard execution deadline.
    pub timeout: Duration,
}

impl fmt::Debug for VerifyRecipe {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyRecipe")
            .field("phase", &self.phase)
            .field("name", &self.name)
            .field("program", &self.program)
            .field("args_len", &self.args.len())
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl VerifyRecipe {
    /// Build and validate a verification recipe.
    pub fn new(
        phase: VerifyPhase,
        name: impl Into<String>,
        program: impl Into<String>,
        args: Vec<String>,
        timeout: Duration,
    ) -> Result<Self, VerifyError> {
        let recipe = Self {
            phase,
            name: name.into(),
            program: program.into(),
            args,
            timeout,
        };
        recipe.validate()?;
        Ok(recipe)
    }

    /// Revalidate every safety and size bound on this recipe.
    pub fn validate(&self) -> Result<(), VerifyError> {
        validate_recipe_name(&self.name)?;
        validate_recipe_program(&self.program)?;
        if self.args.len() > MAX_VERIFY_ARGS {
            return Err(VerifyError::InvalidRecipe(format!(
                "recipe exceeds the {MAX_VERIFY_ARGS}-argument limit"
            )));
        }
        for (index, arg) in self.args.iter().enumerate() {
            if arg.len() > MAX_VERIFY_ARG_BYTES {
                return Err(VerifyError::InvalidRecipe(format!(
                    "argument {index} exceeds the {MAX_VERIFY_ARG_BYTES}-byte limit"
                )));
            }
            if arg.chars().any(char::is_control) {
                return Err(VerifyError::InvalidRecipe(format!(
                    "argument {index} contains a control character"
                )));
            }
        }
        validate_recipe_env_wrapper(&self.program, &self.args)?;
        if self.timeout < MIN_VERIFY_TIMEOUT || self.timeout > MAX_VERIFY_TIMEOUT {
            return Err(VerifyError::InvalidRecipe(format!(
                "timeout must be between {MIN_VERIFY_TIMEOUT:?} and {MAX_VERIFY_TIMEOUT:?}"
            )));
        }
        Ok(())
    }
}

/// Bounded result of one verification phase execution.
#[derive(Clone, PartialEq, Eq)]
pub struct VerifyPhaseResult {
    /// Phase that was executed.
    pub phase: VerifyPhase,
    /// Recipe name that was executed.
    pub name: String,
    /// Process exit code, or `-1` on timeout, signal, or missing status.
    pub exit_code: i32,
    /// Whether the process exited successfully before its deadline.
    pub success: bool,
    /// Bounded standard output.
    pub stdout: String,
    /// Bounded standard error.
    pub stderr: String,
    /// Whether either output stream exceeded its capture bound.
    pub truncated: bool,
    /// Whether the phase was killed because its deadline elapsed.
    pub timed_out: bool,
    /// Wall-clock execution duration in milliseconds.
    pub duration_ms: u64,
}

impl fmt::Debug for VerifyPhaseResult {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerifyPhaseResult")
            .field("phase", &self.phase)
            .field("name", &self.name)
            .field("exit_code", &self.exit_code)
            .field("success", &self.success)
            .field("stdout_bytes", &self.stdout.len())
            .field("stderr_bytes", &self.stderr.len())
            .field("truncated", &self.truncated)
            .field("timed_out", &self.timed_out)
            .field("duration_ms", &self.duration_ms)
            .finish()
    }
}

/// One live Compose service row extracted from `docker compose ps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComposeServiceStatus {
    /// Container name reported by Compose.
    pub name: String,
    /// Compose service name.
    pub service: String,
    /// Compose lifecycle state.
    pub state: String,
    /// Optional health string; absent or empty health is `None`.
    pub health: Option<String>,
    /// Whether the service is running, explicitly or derived from `state`.
    pub running: bool,
}

/// Bounded readiness polling configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadinessConfig {
    /// Maximum number of probe attempts (`1..=60`).
    pub max_attempts: u32,
    /// Delay between attempts (`10 ms..=10 s`).
    pub interval: Duration,
    /// Timeout applied to each individual probe (`100 ms..=10 s`).
    pub request_timeout: Duration,
}

impl ReadinessConfig {
    /// Build and validate a readiness polling configuration.
    pub fn new(
        max_attempts: u32,
        interval: Duration,
        request_timeout: Duration,
    ) -> Result<Self, VerifyError> {
        let config = Self {
            max_attempts,
            interval,
            request_timeout,
        };
        config.validate()?;
        Ok(config)
    }

    /// Revalidate every readiness bound.
    pub fn validate(&self) -> Result<(), VerifyError> {
        if !(MIN_READINESS_ATTEMPTS..=MAX_READINESS_ATTEMPTS).contains(&self.max_attempts) {
            return Err(VerifyError::InvalidReadiness(format!(
                "max_attempts must be between {MIN_READINESS_ATTEMPTS} and {MAX_READINESS_ATTEMPTS}"
            )));
        }
        if self.interval < MIN_READINESS_INTERVAL || self.interval > MAX_READINESS_INTERVAL {
            return Err(VerifyError::InvalidReadiness(format!(
                "interval must be between {MIN_READINESS_INTERVAL:?} and {MAX_READINESS_INTERVAL:?}"
            )));
        }
        if self.request_timeout < MIN_READINESS_REQUEST_TIMEOUT
            || self.request_timeout > MAX_READINESS_REQUEST_TIMEOUT
        {
            return Err(VerifyError::InvalidReadiness(format!(
                "request_timeout must be between {MIN_READINESS_REQUEST_TIMEOUT:?} and {MAX_READINESS_REQUEST_TIMEOUT:?}"
            )));
        }
        Ok(())
    }
}

impl Default for ReadinessConfig {
    fn default() -> Self {
        Self {
            max_attempts: 30,
            interval: Duration::from_millis(250),
            request_timeout: Duration::from_secs(2),
        }
    }
}

/// Verification recipe, process, readiness, and Compose parsing failures.
#[derive(Error)]
pub enum VerifyError {
    /// A recipe failed one of its safety or size checks.
    #[error("invalid verify recipe: {0}")]
    InvalidRecipe(String),
    /// A readiness configuration failed one of its bounds.
    #[error("invalid readiness configuration: {0}")]
    InvalidReadiness(String),
    /// The child environment was rejected without exposing any value.
    #[error("project command environment rejected: {0}")]
    Environment(String),
    /// The working directory was missing, a symbolic link, not a directory, or
    /// could not be canonicalized.
    #[error("invalid verify working directory: {0}")]
    WorkingDirectory(String),
    /// The child process could not be spawned.
    #[error("failed to start project command: {0}")]
    Spawn(#[source] std::io::Error),
    /// The child process could not be waited for.
    #[error("failed to wait for project command: {0}")]
    Wait(#[source] std::io::Error),
    /// Bounded output capture failed.
    #[error("failed to capture project command output: {0}")]
    Output(String),
    /// Readiness probing exhausted its attempts.
    #[error("readiness probe failed: {0}")]
    Readiness(String),
    /// Compose output was malformed, oversized, or over the service cap.
    #[error("invalid compose ps output: {0}")]
    InvalidComposeOutput(String),
}

impl fmt::Debug for VerifyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Environment(_) => formatter.write_str("VerifyError::Environment(redacted)"),
            _ => formatter
                .debug_tuple("VerifyError")
                .field(&self.to_string())
                .finish(),
        }
    }
}

/// Execute one verified argv-only recipe with a filtered environment and bounded output.
///
/// `extra_env` is caller-trusted explicit environment: callers deliberately
/// choose these entries, and [`try_build_clean_env`] validates every key and
/// value before it reaches the child. Ambient inherited secrets are always
/// stripped: `env_clear()` removes the parent environment, and only the
/// allowlist rebuilt by [`try_build_clean_env`] is installed.
///
/// On supported Unix platforms with `WNOWAIT`, the child leads a dedicated
/// process group and timeout or cleanup paths signal that whole group, so
/// descendants cannot survive the phase. On fallback Unix platforms without
/// `WNOWAIT`, `wait_and_cleanup_group` waits only on the direct child leader, so
/// same-group descendants that close stdout/stderr can survive a normal exit.
/// On non-Unix platforms there is no process-group primitive; timeout and
/// cleanup paths fall back to `kill_on_drop` and
/// [`tokio::process::Child::start_kill`], which target only the direct child.
///
/// The process-group guard stays armed until `wait_and_cleanup_group` succeeds
/// or a timed-out child is reaped within its grace period; disarming at reaping
/// prevents any later cleanup from signaling a recycled PID or PGID. Dropping
/// an armed guard aborts its reader tasks and, on Unix, kills any remaining
/// group members; on non-Unix platforms grandchildren may still survive
/// cancellation.
pub async fn run_verify_phase(
    recipe: &VerifyRecipe,
    cwd: &Path,
    extra_env: &[(&str, &str)],
) -> Result<VerifyPhaseResult, VerifyError> {
    recipe.validate()?;

    let environment: BTreeMap<String, String> = extra_env
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect();
    let clean_environment = try_build_clean_env(&environment)
        .map_err(|error| VerifyError::Environment(bounded_message(&error.to_string())))?;

    let canonical_cwd = canonical_verify_cwd(cwd)?;
    let mut command = Command::new(&recipe.program);
    command
        .args(&recipe.args)
        .current_dir(&canonical_cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .envs(clean_environment)
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);

    let mut child = command.spawn().map_err(VerifyError::Spawn)?;
    let pgid = child.id();
    let mut process_guard = ProcessGroupGuard::new(pgid);

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| VerifyError::Output("stdout pipe was not available".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| VerifyError::Output("stderr pipe was not available".to_owned()))?;
    let stdout_task = tokio::spawn(read_bounded_stream(stdout));
    let stderr_task = tokio::spawn(read_bounded_stream(stderr));
    let stdout_abort = stdout_task.abort_handle();
    let stderr_abort = stderr_task.abort_handle();
    process_guard.track_reader_aborts(stdout_abort.clone(), stderr_abort.clone());

    let started = Instant::now();
    let wait_result = tokio::time::timeout(
        recipe.timeout,
        wait_and_cleanup_group(&mut child, pgid, || {}),
    )
    .await;

    let (exit_status, wait_cleanup_succeeded) = match wait_result {
        Ok(Ok(status)) => (Some(status), true),
        Ok(Err(error)) => return Err(VerifyError::Wait(error)),
        Err(_) => {
            let live_pgid = child.id().filter(|&id| pgid == Some(id));
            kill_optional_process_group(live_pgid);
            if let Err(error) = child.start_kill() {
                tracing::debug!(%error, "failed to signal timed-out verify command");
            }
            if child.id().is_some() {
                match tokio::time::timeout(REAP_GRACE, child.wait()).await {
                    Ok(Ok(_)) => process_guard.disarm(),
                    Ok(Err(error)) => {
                        tracing::debug!(%error, "failed to reap timed-out verify command");
                    }
                    Err(_) => {
                        tracing::debug!("timed-out verify command was not reaped within grace");
                    }
                }
            } else {
                process_guard.disarm();
            }
            (None, false)
        }
    };
    let timed_out = !wait_cleanup_succeeded;

    let captures =
        match drain_reader_tasks(stdout_task, stderr_task, stdout_abort, stderr_abort).await {
            Ok(captures) => captures,
            Err(error) => {
                process_guard.kill_group();
                if timed_out {
                    tracing::debug!(%error, "verify output readers did not close after timeout");
                    ((String::new(), true), (String::new(), true))
                } else {
                    return Err(error);
                }
            }
        };

    if wait_cleanup_succeeded {
        process_guard.disarm();
    }

    let exit_code = exit_status
        .as_ref()
        .and_then(std::process::ExitStatus::code)
        .unwrap_or(-1);
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let (stdout, stdout_truncated) = captures.0;
    let (stderr, stderr_truncated) = captures.1;

    Ok(VerifyPhaseResult {
        phase: recipe.phase,
        name: recipe.name.clone(),
        exit_code,
        success: !timed_out && exit_code == 0,
        stdout,
        stderr,
        truncated: stdout_truncated || stderr_truncated,
        timed_out,
        duration_ms,
    })
}

/// Reject symbolic-link and non-directory working directories and return the
/// canonical path used for process creation.
fn canonical_verify_cwd(cwd: &Path) -> Result<PathBuf, VerifyError> {
    let metadata = std::fs::symlink_metadata(cwd).map_err(|error| {
        VerifyError::WorkingDirectory(format!("working directory is unavailable: {error}"))
    })?;
    if metadata.file_type().is_symlink() {
        return Err(VerifyError::WorkingDirectory(
            "working directory must not be a symbolic link".to_owned(),
        ));
    }
    if !metadata.is_dir() {
        return Err(VerifyError::WorkingDirectory(
            "working directory must be a directory".to_owned(),
        ));
    }
    std::fs::canonicalize(cwd).map_err(|error| {
        VerifyError::WorkingDirectory(format!(
            "working directory cannot be canonicalized: {error}"
        ))
    })
}

/// Validate a loopback-only HTTP(S) readiness URL and return its normalized form.
///
/// Only `127.0.0.1`, `localhost`, and `[::1]` with an explicit non-zero port are
/// accepted. Credentials, fragments, non-HTTP(S) schemes, whitespace, control
/// characters, and non-loopback hosts are rejected.
pub fn validate_readiness_url(raw: &str) -> Result<String, VerifyError> {
    if raw.is_empty() || raw.len() > MAX_READINESS_URL_BYTES {
        return Err(readiness_url_error(
            "URL is empty or exceeds its size bound",
        ));
    }
    if raw.chars().any(char::is_control) || raw.chars().any(char::is_whitespace) {
        return Err(readiness_url_error(
            "URL contains whitespace or control characters",
        ));
    }
    if raw.contains('#') {
        return Err(readiness_url_error("URL fragments are not allowed"));
    }
    if raw.contains('\\') {
        return Err(readiness_url_error("URL backslashes are not allowed"));
    }

    let (scheme, rest) = raw
        .split_once("://")
        .ok_or_else(|| readiness_url_error("URL is missing an HTTP(S) scheme"))?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return Err(readiness_url_error("URL scheme must be HTTP or HTTPS"));
    }
    if rest.is_empty() {
        return Err(readiness_url_error("URL authority is empty"));
    }

    let authority_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = rest
        .get(..authority_end)
        .ok_or_else(|| readiness_url_error("URL authority is not valid UTF-8"))?;
    let tail = rest
        .get(authority_end..)
        .ok_or_else(|| readiness_url_error("URL path is not valid UTF-8"))?;
    if authority.is_empty() {
        return Err(readiness_url_error("URL authority is empty"));
    }
    if authority.contains('@') {
        return Err(readiness_url_error("URL credentials are not allowed"));
    }
    if !tail.is_empty() && !tail.starts_with('/') && !tail.starts_with('?') {
        return Err(readiness_url_error("URL path is malformed"));
    }

    let (host, port) = parse_readiness_authority(authority)?;
    Ok(format!(
        "{}://{host}:{port}{tail}",
        scheme.to_ascii_lowercase()
    ))
}

/// Outcome returned by one readiness probe invocation.
///
/// A plain `bool`, `Result<(), E>`, or `Result<bool, E>` is accepted so callers
/// can use any HTTP client without adding an HTTP dependency to this crate.
pub trait ReadinessProbe {
    /// Return `None` when ready, or a failure reason to retry.
    fn readiness_failure(self) -> Option<String>;
}

impl ReadinessProbe for bool {
    fn readiness_failure(self) -> Option<String> {
        if self {
            None
        } else {
            Some("probe returned not ready".to_owned())
        }
    }
}

impl<E: fmt::Display> ReadinessProbe for Result<(), E> {
    fn readiness_failure(self) -> Option<String> {
        match self {
            Ok(()) => None,
            Err(error) => Some(error.to_string()),
        }
    }
}

impl<E: fmt::Display> ReadinessProbe for Result<bool, E> {
    fn readiness_failure(self) -> Option<String> {
        match self {
            Ok(true) => None,
            Ok(false) => Some("probe returned not ready".to_owned()),
            Err(error) => Some(error.to_string()),
        }
    }
}

/// Deterministic upper bound for one complete readiness poll.
fn readiness_wall_clock_budget(config: &ReadinessConfig) -> Duration {
    config
        .request_timeout
        .saturating_mul(config.max_attempts)
        .saturating_add(
            config
                .interval
                .saturating_mul(config.max_attempts.saturating_sub(1)),
        )
}

/// Poll a readiness probe until it succeeds or the configured attempts are exhausted.
///
/// Each invocation of `probe_fn` is bounded by [`ReadinessConfig::request_timeout`]
/// and dropped on expiry. The complete poll is also bounded by
/// `readiness_wall_clock_budget`, so probe latency and scheduling delays cannot
/// extend it past that budget. The helper returns immediately on the first
/// successful [`ReadinessProbe`] outcome and never spawns a detached task, so
/// dropping the returned future cancels the loop cleanly.
pub async fn poll_readiness_with<F, Fut, R>(
    config: &ReadinessConfig,
    mut probe_fn: F,
) -> Result<(), VerifyError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = R>,
    R: ReadinessProbe,
{
    config.validate()?;
    let deadline = tokio::time::Instant::now() + readiness_wall_clock_budget(config);
    let mut last_error = "probe was not ready".to_owned();

    for attempt in 0..config.max_attempts {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        let request_timeout = config.request_timeout.min(remaining);
        match tokio::time::timeout(request_timeout, probe_fn()).await {
            Ok(outcome) => {
                if let Some(failure) = outcome.readiness_failure() {
                    last_error = bounded_message(&failure);
                } else {
                    return Ok(());
                }
            }
            Err(_) => {
                "probe request timed out".clone_into(&mut last_error);
            }
        }

        if attempt + 1 < config.max_attempts {
            let sleep_for = config
                .interval
                .min(deadline.saturating_duration_since(tokio::time::Instant::now()));
            if sleep_for.is_zero() {
                break;
            }
            tokio::time::sleep(sleep_for).await;
        }
    }

    Err(VerifyError::Readiness(format!(
        "readiness probe failed after {} attempt(s): {last_error}",
        config.max_attempts
    )))
}

/// Parse `docker compose ps --format json` output in NDJSON or JSON-array form.
///
/// Input is capped at [`MAX_COMPOSE_PS_INPUT_BYTES`] and service count is capped
/// at [`MAX_COMPOSE_SERVICES`]. Both modern NDJSON and array-shaped output are
/// accepted; field names match ASCII-insensitively so `Name` and `name` both work.
pub fn parse_compose_ps_output(raw: &str) -> Result<Vec<ComposeServiceStatus>, VerifyError> {
    if raw.len() > MAX_COMPOSE_PS_INPUT_BYTES {
        return Err(VerifyError::InvalidComposeOutput(format!(
            "compose ps output exceeds the {MAX_COMPOSE_PS_INPUT_BYTES}-byte limit"
        )));
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.starts_with('[') {
        let values: Vec<Value> = serde_json::from_str(trimmed).map_err(|_| {
            VerifyError::InvalidComposeOutput("compose ps array is not valid JSON".to_owned())
        })?;
        if values.len() > MAX_COMPOSE_SERVICES {
            return Err(VerifyError::InvalidComposeOutput(format!(
                "compose ps contains more than {MAX_COMPOSE_SERVICES} services"
            )));
        }
        let mut services = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            let status = parse_compose_service(value).map_err(|_| {
                VerifyError::InvalidComposeOutput(format!(
                    "compose ps service entry {index} is invalid"
                ))
            })?;
            services.push(status);
        }
        return Ok(services);
    }

    if let Ok(value) = serde_json::from_str::<Value>(trimmed)
        && value.is_object()
    {
        return parse_compose_service(&value)
            .map(|status| vec![status])
            .map_err(|_| {
                VerifyError::InvalidComposeOutput(
                    "compose ps service object is missing required fields".to_owned(),
                )
            });
    }

    let mut services = Vec::new();
    for (index, line) in trimmed.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if services.len() == MAX_COMPOSE_SERVICES {
            return Err(VerifyError::InvalidComposeOutput(format!(
                "compose ps contains more than {MAX_COMPOSE_SERVICES} services"
            )));
        }
        let value: Value = serde_json::from_str(line).map_err(|_| {
            VerifyError::InvalidComposeOutput(format!(
                "compose ps line {} is not valid JSON",
                index + 1
            ))
        })?;
        let status = parse_compose_service(&value).map_err(|_| {
            VerifyError::InvalidComposeOutput(format!(
                "compose ps line {} is not a valid service object",
                index + 1
            ))
        })?;
        services.push(status);
    }
    Ok(services)
}

/// Build the argv-only live-state probe recipe for `docker compose ps`.
///
/// A supplied Compose project name is validated against Docker Compose's
/// lowercase project-name grammar before being passed as a separate argv entry.
pub fn compose_ps_recipe(project_name: Option<&str>) -> Result<VerifyRecipe, VerifyError> {
    let mut args = vec!["compose".to_owned()];
    if let Some(project_name) = project_name {
        validate_compose_project_name(project_name)?;
        args.push("-p".to_owned());
        args.push(project_name.to_owned());
    }
    for arg in ["ps", "--format", "json"] {
        args.push(arg.to_owned());
    }
    VerifyRecipe::new(
        VerifyPhase::ComposeProbe,
        "compose-probe",
        "docker",
        args,
        DEFAULT_COMPOSE_TIMEOUT,
    )
}

fn validate_recipe_name(name: &str) -> Result<(), VerifyError> {
    if name.is_empty() || name.len() > MAX_VERIFY_NAME_BYTES {
        return Err(VerifyError::InvalidRecipe(format!(
            "name must be between 1 and {MAX_VERIFY_NAME_BYTES} ASCII bytes"
        )));
    }
    if !name
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    {
        return Err(VerifyError::InvalidRecipe(
            "name may contain only ASCII letters, digits, '.', '_', and '-'".to_owned(),
        ));
    }
    Ok(())
}

fn validate_recipe_program(program: &str) -> Result<(), VerifyError> {
    if program.is_empty() || program.trim().is_empty() {
        return Err(VerifyError::InvalidRecipe(
            "program must not be empty".to_owned(),
        ));
    }
    if program.chars().any(char::is_control)
        || program.contains('\0')
        || program.contains('\r')
        || program.contains('\n')
    {
        return Err(VerifyError::InvalidRecipe(
            "program must not contain control characters, NUL, CR, or LF".to_owned(),
        ));
    }
    if program.chars().any(char::is_whitespace) {
        return Err(VerifyError::InvalidRecipe(
            "program must be one executable path, not a shell command string".to_owned(),
        ));
    }
    if is_shell_program(program) {
        return Err(VerifyError::InvalidRecipe(
            "shell programs are not allowed; pass an explicit executable and argv array".to_owned(),
        ));
    }
    if is_command_wrapper_program(program) {
        return Err(VerifyError::InvalidRecipe(
            "command-execution wrappers are not allowed; pass the target executable directly"
                .to_owned(),
        ));
    }
    Ok(())
}

const SHELL_PROGRAMS: &[&str] = &[
    "ash",
    "bash",
    "busybox",
    "cmd",
    "command",
    "cscript",
    "csh",
    "dash",
    "elvish",
    "fish",
    "ksh",
    "ksh93",
    "loksh",
    "mksh",
    "nu",
    "nushell",
    "osh",
    "pdksh",
    "posh",
    "powershell",
    "pwsh",
    "rbash",
    "sh",
    "tcsh",
    "toybox",
    "wscript",
    "xonsh",
    "yash",
    "zsh",
];

const COMMAND_WRAPPER_PROGRAMS: &[&str] = &[
    "chrt", "ionice", "nice", "nohup", "setsid", "stdbuf", "taskset", "timeout", "xargs",
];

const WINDOWS_EXECUTABLE_EXTENSIONS: &[&str] = &[
    ".bat", ".cmd", ".com", ".exe", ".js", ".jse", ".pif", ".ps1", ".scr", ".vbe", ".vbs", ".wsf",
    ".wsh",
];

/// Normalize an executable path the way command lookup does on Windows and Unix.
///
/// The basename is taken from either separator, any NTFS alternate data stream
/// suffix is removed, trailing Windows dots and recognized executable or script
/// extensions are stripped repeatedly, and ASCII case is folded so
/// `C:\Windows\System32\CMD.EXE.` and `cmd.exe:$DATA` both identify `cmd`.
fn normalized_executable_name(program: &str) -> String {
    let basename = program.rsplit(['/', '\\']).next().unwrap_or(program);
    let stream_name = basename.split(':').next().unwrap_or(basename);
    let lowercase = stream_name.to_ascii_lowercase();
    let mut executable = lowercase.as_str();
    loop {
        let trimmed = executable.trim_end_matches('.');
        let Some(stripped) = strip_windows_executable_extension(trimmed) else {
            executable = trimmed;
            break;
        };
        executable = stripped;
    }
    executable.to_owned()
}

fn strip_windows_executable_extension(name: &str) -> Option<&str> {
    WINDOWS_EXECUTABLE_EXTENSIONS
        .iter()
        .find_map(|extension| name.strip_suffix(*extension))
}

fn is_shell_program(program: &str) -> bool {
    let executable = normalized_executable_name(program);
    SHELL_PROGRAMS.contains(&executable.as_str())
}

fn is_command_wrapper_program(program: &str) -> bool {
    let executable = normalized_executable_name(program);
    COMMAND_WRAPPER_PROGRAMS.contains(&executable.as_str())
}

/// Fail closed on `env` invocations with any arguments. Callers must invoke
/// the target executable directly with `extra_env` instead of wrapping it
/// through `env` (preventing `-a`/`--argv0`, clustered `-iS`, and abbreviated
/// `--split` bypasses). Plain `env` with no arguments remains allowed so
/// callers and tests can inspect the filtered child environment.
fn validate_recipe_env_wrapper(program: &str, args: &[String]) -> Result<(), VerifyError> {
    if normalized_executable_name(program) != "env" {
        return Ok(());
    }
    if !args.is_empty() {
        return Err(VerifyError::InvalidRecipe(
            "env with arguments is not allowed; pass the target executable directly with extra_env"
                .to_owned(),
        ));
    }
    Ok(())
}

fn bounded_message(raw: &str) -> String {
    let mut bounded = String::new();
    for character in raw.chars() {
        if bounded.len() + character.len_utf8() > MAX_READINESS_ERROR_BYTES {
            break;
        }
        if character.is_control() {
            bounded.push(' ');
        } else {
            bounded.push(character);
        }
    }
    if bounded.is_empty() {
        "unspecified failure".to_owned()
    } else {
        bounded
    }
}

fn readiness_url_error(reason: &str) -> VerifyError {
    VerifyError::InvalidReadiness(format!("invalid readiness URL: {reason}"))
}

fn parse_readiness_authority(authority: &str) -> Result<(String, u16), VerifyError> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let close = after_open
            .find(']')
            .ok_or_else(|| readiness_url_error("IPv6 host is missing its closing bracket"))?;
        let host = after_open
            .get(..close)
            .ok_or_else(|| readiness_url_error("IPv6 host is malformed"))?;
        if host != "::1" {
            return Err(readiness_url_error("IPv6 host is not loopback"));
        }
        let suffix = after_open
            .get(close..)
            .and_then(|rest| rest.strip_prefix(']'))
            .ok_or_else(|| readiness_url_error("IPv6 host is malformed"))?;
        let port_text = suffix
            .strip_prefix(':')
            .ok_or_else(|| readiness_url_error("URL must include an explicit port"))?;
        let port = parse_readiness_port(port_text)?;
        return Ok(("[::1]".to_owned(), port));
    }

    if authority.contains('[') || authority.contains(']') {
        return Err(readiness_url_error("URL host brackets are malformed"));
    }
    let (host, port_text) = authority
        .rsplit_once(':')
        .ok_or_else(|| readiness_url_error("URL must include an explicit port"))?;
    if host.is_empty() || host.contains(':') {
        return Err(readiness_url_error("URL host is malformed"));
    }
    let normalized_host = match host.to_ascii_lowercase().as_str() {
        "127.0.0.1" => "127.0.0.1".to_owned(),
        "localhost" => "localhost".to_owned(),
        _ => return Err(readiness_url_error("URL host is not loopback")),
    };
    let port = parse_readiness_port(port_text)?;
    Ok((normalized_host, port))
}

fn parse_readiness_port(raw: &str) -> Result<u16, VerifyError> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(readiness_url_error("URL port must be numeric"));
    }
    let port: u16 = raw
        .parse()
        .map_err(|_| readiness_url_error("URL port is out of range"))?;
    if port == 0 {
        return Err(readiness_url_error("URL port must be non-zero"));
    }
    Ok(port)
}

fn validate_compose_project_name(name: &str) -> Result<(), VerifyError> {
    if name.is_empty() || name.len() > 63 {
        return Err(VerifyError::InvalidRecipe(
            "compose project name must be between 1 and 63 ASCII bytes".to_owned(),
        ));
    }
    let Some(first) = name.as_bytes().first() else {
        return Err(VerifyError::InvalidRecipe(
            "compose project name must not be empty".to_owned(),
        ));
    };
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return Err(VerifyError::InvalidRecipe(
            "compose project name must start with a lowercase letter or digit".to_owned(),
        ));
    }
    if !name.bytes().all(|byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'_' | b'-')
    }) {
        return Err(VerifyError::InvalidRecipe(
            "compose project name may contain only lowercase letters, digits, '_', and '-'"
                .to_owned(),
        ));
    }
    Ok(())
}

fn compose_field<'a>(object: &'a Map<String, Value>, field: &str) -> Option<&'a Value> {
    object
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(field))
        .map(|(_, value)| value)
}

fn compose_required_text(value: &Value, field: &str) -> Result<String, VerifyError> {
    let text = value.as_str().ok_or_else(|| {
        VerifyError::InvalidComposeOutput(format!("service field '{field}' must be a string"))
    })?;
    if text.is_empty() {
        return Err(VerifyError::InvalidComposeOutput(format!(
            "service field '{field}' must not be empty"
        )));
    }
    Ok(text.to_owned())
}

fn compose_required_field(object: &Map<String, Value>, field: &str) -> Result<String, VerifyError> {
    let value = compose_field(object, field).ok_or_else(|| {
        VerifyError::InvalidComposeOutput(format!("service field '{field}' is missing"))
    })?;
    compose_required_text(value, field)
}

fn compose_service_name(object: &Map<String, Value>) -> Result<String, VerifyError> {
    let value = compose_field(object, "name")
        .or_else(|| compose_field(object, "names"))
        .ok_or_else(|| {
            VerifyError::InvalidComposeOutput("service field 'name' is missing".to_owned())
        })?;
    compose_required_text(value, "name")
}

fn compose_health(object: &Map<String, Value>) -> Result<Option<String>, VerifyError> {
    match compose_field(object, "health") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(VerifyError::InvalidComposeOutput(
            "service field 'health' must be a string".to_owned(),
        )),
    }
}

fn compose_running(object: &Map<String, Value>, state: &str) -> Result<bool, VerifyError> {
    match compose_field(object, "running") {
        None | Some(Value::Null) => Ok(state.eq_ignore_ascii_case("running")),
        Some(Value::Bool(running)) => Ok(*running),
        Some(Value::String(text)) => match text.to_ascii_lowercase().as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(VerifyError::InvalidComposeOutput(
                "service field 'running' must be a boolean".to_owned(),
            )),
        },
        Some(_) => Err(VerifyError::InvalidComposeOutput(
            "service field 'running' must be a boolean".to_owned(),
        )),
    }
}

fn parse_compose_service(value: &Value) -> Result<ComposeServiceStatus, VerifyError> {
    let object = value.as_object().ok_or_else(|| {
        VerifyError::InvalidComposeOutput("service entry is not a JSON object".to_owned())
    })?;
    let name = compose_service_name(object)?;
    let service = compose_required_field(object, "service")?;
    let state = compose_required_field(object, "state")?;
    let health = compose_health(object)?;
    let running = compose_running(object, &state)?;
    Ok(ComposeServiceStatus {
        name,
        service,
        state,
        health,
        running,
    })
}

async fn read_bounded_stream<R>(mut reader: R) -> std::io::Result<(String, bool)>
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut buffer = BoundedBuffer::new(MAX_VERIFY_OUTPUT_BYTES);
    let mut chunk = [0_u8; READER_CHUNK_BYTES];
    loop {
        let read = reader.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        let Some(bytes) = chunk.get(..read) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "output reader returned an invalid byte count",
            ));
        };
        buffer.push(bytes);
    }
    let truncated = buffer.is_truncated();
    Ok((buffer.finish(), truncated))
}

async fn drain_reader_tasks(
    stdout_task: JoinHandle<std::io::Result<(String, bool)>>,
    stderr_task: JoinHandle<std::io::Result<(String, bool)>>,
    stdout_abort: AbortHandle,
    stderr_abort: AbortHandle,
) -> Result<((String, bool), (String, bool)), VerifyError> {
    let joined = async move { tokio::join!(stdout_task, stderr_task) };
    match tokio::time::timeout(READER_DRAIN_GRACE, joined).await {
        Ok((Ok(Ok(stdout)), Ok(Ok(stderr)))) => Ok((stdout, stderr)),
        Ok(_) => {
            stdout_abort.abort();
            stderr_abort.abort();
            Err(VerifyError::Output(
                "an output reader task failed or was cancelled".to_owned(),
            ))
        }
        Err(_) => {
            stdout_abort.abort();
            stderr_abort.abort();
            Err(VerifyError::Output(
                "output readers did not close after the process exited".to_owned(),
            ))
        }
    }
}

struct ProcessGroupGuard {
    pgid: Option<u32>,
    reader_aborts: Vec<AbortHandle>,
}

impl ProcessGroupGuard {
    fn new(pgid: Option<u32>) -> Self {
        Self {
            pgid,
            reader_aborts: Vec::new(),
        }
    }

    fn track_reader_aborts(&mut self, stdout: AbortHandle, stderr: AbortHandle) {
        self.reader_aborts = vec![stdout, stderr];
    }

    fn disarm(&mut self) {
        self.pgid = None;
    }

    fn kill_group(&self) {
        kill_optional_process_group(self.pgid);
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        kill_optional_process_group(self.pgid);
        for reader_abort in &self.reader_aborts {
            reader_abort.abort();
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::Cell;

    use tempfile::tempdir;

    use super::*;

    fn sample_recipe() -> VerifyRecipe {
        VerifyRecipe::new(
            VerifyPhase::Lint,
            "lint-project",
            "cargo",
            vec!["check".to_owned()],
            Duration::from_secs(30),
        )
        .expect("valid sample recipe")
    }

    #[test]
    fn recipe_validation_rejects_bad_names_and_shell_programs() {
        for name in ["", "bad name", "bad/name", "bad:name"] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Lint,
                    name,
                    "cargo",
                    Vec::new(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted recipe name {name:?}"
            );
        }
        let too_long_name = "a".repeat(MAX_VERIFY_NAME_BYTES + 1);
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Lint,
                too_long_name,
                "cargo",
                Vec::new(),
                Duration::from_secs(1),
            )
            .is_err()
        );

        for program in [
            "",
            " ",
            "cargo test",
            "bad\0program",
            "bad\nprogram",
            "sh",
            "/bin/bash",
            "/usr/bin/zsh",
            "cmd.exe",
            "C:\\Windows\\cmd.exe",
            "powershell",
            "pwsh",
            "BASH.EXE",
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Lint,
                    "lint-project",
                    program,
                    Vec::new(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted program {program:?}"
            );
        }

        let recipe = sample_recipe();
        recipe.validate().expect("sample recipe remains valid");
        assert_eq!(recipe.phase, VerifyPhase::Lint);
        assert_eq!(recipe.phase.as_str(), "lint");
    }

    #[test]
    fn recipe_validation_rejects_extended_shell_programs_and_env_wrappers() {
        for program in [
            "/bin/dash",
            "/usr/bin/ash",
            "/bin/fish",
            "ksh",
            "csh",
            "tcsh",
            "command.com",
            "busybox",
            "C:\\Windows\\System32\\WSCRIPT.EXE.",
            "toybox",
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "shell-probe",
                    program,
                    Vec::new(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted shell program {program:?}"
            );
        }

        for args in [
            vec!["sh", "-c", "true"],
            vec!["-i", "/bin/bash", "-c", "true"],
            vec!["ROW53_SAFE=1", "dash", "-c", "true"],
            vec!["-u", "ROW53_SAFE", "zsh", "-c", "true"],
        ] {
            let args: Vec<String> = args.into_iter().map(str::to_owned).collect();
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "env-probe",
                    "env",
                    args.clone(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted env shell wrapper {args:?}"
            );
        }

        let split_string_args = vec!["-S".to_owned(), "sh -c true".to_owned()];
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "env-probe",
                "env",
                split_string_args,
                Duration::from_secs(1),
            )
            .is_err(),
            "accepted env split-string wrapper"
        );
    }

    #[test]
    fn recipe_validation_rejects_command_wrappers_and_additional_shells() {
        for program in [
            "timeout",
            "/usr/bin/timeout",
            "nice",
            "ionice",
            "nohup",
            "setsid",
            "stdbuf",
            "chrt",
            "taskset",
            "xargs",
            "elvish",
            "/bin/pdksh",
            "loksh",
            "posh",
            "osh",
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "wrapper-probe",
                    program,
                    Vec::new(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted denied program {program:?}"
            );
        }
    }

    #[test]
    fn executable_normalization_rejects_windows_aliases_and_streams() {
        for (program, expected) in [
            ("cmd.exe:$DATA", "cmd"),
            ("powershell.exe::$DATA", "powershell"),
            ("cmd..exe", "cmd"),
            ("bash.ps1", "bash"),
            ("wscript.vbs", "wscript"),
            ("C:\\Windows\\System32\\cmd.exe.", "cmd"),
        ] {
            assert_eq!(
                normalized_executable_name(program),
                expected,
                "unexpected normalization for {program:?}"
            );
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "shell-alias-probe",
                    program,
                    Vec::new(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted normalized shell alias {program:?}"
            );
        }
    }

    #[test]
    fn recipe_validation_rejects_control_characters_in_arguments() {
        for argument in [
            "before\0after",
            "before\rafter",
            "before\nafter",
            "before\tafter",
            "before\u{1b}after",
            "before\u{7f}after",
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "control-probe",
                    "cargo",
                    vec![argument.to_owned()],
                    Duration::from_secs(1),
                )
                .is_err(),
                "accepted control-bearing argument {argument:?}"
            );
        }

        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "control-probe",
                "cargo",
                vec!["--message=a literal space is safe".to_owned()],
                Duration::from_secs(1),
            )
            .is_ok()
        );
    }

    #[test]
    fn recipe_debug_redacts_argument_values() {
        let recipe = VerifyRecipe::new(
            VerifyPhase::Test,
            "debug-redaction",
            "cargo",
            vec![
                "--token=super-secret-token".to_owned(),
                "second-secret-value".to_owned(),
            ],
            Duration::from_secs(30),
        )
        .expect("valid debug redaction recipe");
        let rendered = format!("{recipe:?}");
        assert!(rendered.contains("args_len: 2"));
        assert!(!rendered.contains("super-secret-token"));
        assert!(!rendered.contains("second-secret-value"));
        assert!(!rendered.contains("--token"));
        assert!(!rendered.contains("args: ["));
    }

    #[test]
    fn recipe_validation_allows_plain_env_and_rejects_env_with_arguments() {
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "env-probe",
                "env",
                Vec::new(),
                Duration::from_secs(1),
            )
            .is_ok(),
            "plain env without arguments must remain allowed"
        );
        for args in [
            vec!["-i".to_owned()],
            vec!["ROW53_SAFE_SETTING=enabled".to_owned()],
            vec!["true".to_owned()],
            vec!["--".to_owned()],
            vec![
                "-a".to_owned(),
                "arbitrary".to_owned(),
                "bash".to_owned(),
                "-c".to_owned(),
                "true".to_owned(),
            ],
            vec!["-iS".to_owned(), "sh -c true".to_owned()],
            vec!["--split=sh -c true".to_owned()],
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Test,
                    "env-probe",
                    "env",
                    args.clone(),
                    Duration::from_secs(1),
                )
                .is_err(),
                "expected env with arguments {args:?} to be rejected fail-closed"
            );
        }
    }

    #[test]
    fn recipe_validation_bounds_arguments_and_timeout() {
        let mut too_many_args = vec!["--flag".to_owned(); MAX_VERIFY_ARGS + 1];
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "test-project",
                "cargo",
                too_many_args.clone(),
                Duration::from_secs(1),
            )
            .is_err()
        );

        let oversized_arg = "a".repeat(MAX_VERIFY_ARG_BYTES + 1);
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "test-project",
                "cargo",
                vec![oversized_arg],
                Duration::from_secs(1),
            )
            .is_err()
        );

        let nul_arg = "before\0after".to_owned();
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "test-project",
                "cargo",
                vec![nul_arg],
                Duration::from_secs(1),
            )
            .is_err()
        );

        for timeout in [
            Duration::ZERO,
            MAX_VERIFY_TIMEOUT + Duration::from_millis(1),
        ] {
            assert!(
                VerifyRecipe::new(
                    VerifyPhase::Build,
                    "build-project",
                    "cargo",
                    Vec::new(),
                    timeout,
                )
                .is_err(),
                "accepted timeout {timeout:?}"
            );
        }
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Build,
                "build-project",
                "cargo",
                Vec::new(),
                MIN_VERIFY_TIMEOUT,
            )
            .is_ok()
        );
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Build,
                "build-project",
                "cargo",
                Vec::new(),
                MAX_VERIFY_TIMEOUT,
            )
            .is_ok()
        );

        too_many_args.truncate(MAX_VERIFY_ARGS);
        assert!(
            VerifyRecipe::new(
                VerifyPhase::Test,
                "test-project",
                "cargo",
                too_many_args,
                Duration::from_secs(30),
            )
            .is_ok()
        );
    }

    #[test]
    fn readiness_config_validation_enforces_bounds() {
        let ok = ReadinessConfig::new(3, MIN_READINESS_INTERVAL, MIN_READINESS_REQUEST_TIMEOUT);
        assert!(ok.is_ok());

        for (attempts, interval, request_timeout) in [
            (0, MIN_READINESS_INTERVAL, MIN_READINESS_REQUEST_TIMEOUT),
            (
                MAX_READINESS_ATTEMPTS + 1,
                MIN_READINESS_INTERVAL,
                MIN_READINESS_REQUEST_TIMEOUT,
            ),
            (
                3,
                MIN_READINESS_INTERVAL
                    .checked_sub(Duration::from_millis(1))
                    .unwrap(),
                MIN_READINESS_REQUEST_TIMEOUT,
            ),
            (
                3,
                MAX_READINESS_INTERVAL + Duration::from_millis(1),
                MIN_READINESS_REQUEST_TIMEOUT,
            ),
            (
                3,
                MIN_READINESS_INTERVAL,
                MIN_READINESS_REQUEST_TIMEOUT
                    .checked_sub(Duration::from_millis(1))
                    .unwrap(),
            ),
            (
                3,
                MIN_READINESS_INTERVAL,
                MAX_READINESS_REQUEST_TIMEOUT + Duration::from_millis(1),
            ),
        ] {
            assert!(
                ReadinessConfig::new(attempts, interval, request_timeout).is_err(),
                "accepted readiness bounds ({attempts}, {interval:?}, {request_timeout:?})"
            );
        }
    }

    #[test]
    fn readiness_url_accepts_loopback_http_targets() {
        for raw in [
            "http://127.0.0.1:8080/health",
            "http://localhost:3000/",
            "https://localhost:8443/ready?full=1",
            "http://[::1]:9000/health",
        ] {
            assert_eq!(
                validate_readiness_url(raw).expect("loopback URL should be accepted"),
                raw
            );
        }
        assert_eq!(
            validate_readiness_url("HTTP://LOCALHOST:8080/health")
                .expect("scheme and host should normalize"),
            "http://localhost:8080/health"
        );
    }

    #[test]
    fn readiness_url_rejects_external_credentialed_and_non_http_targets() {
        for raw in [
            "",
            "https://api.example.invalid/health",
            "http://169.254.169.254/latest/meta-data/",
            "http://user:pass@localhost:8080/",
            "http://user@localhost:8080/health",
            "ftp://localhost:8080/",
            "file:///etc/hosts",
            "http://localhost:8080/#fragment",
            "http://localhost:0/",
            "http://localhost:65536/",
            "http://localhost:8080/a b",
            "http://localhost:8080/a\tb",
            "http://localhost:8080/path\\evil",
            "http://127.0.0.2:8080/",
            "http://[::2]:8080/",
            "http://localhost/health",
            "http://localhost:8080\n/health",
        ] {
            assert!(
                validate_readiness_url(raw).is_err(),
                "accepted unsafe readiness URL {raw:?}"
            );
        }
    }

    #[tokio::test]
    async fn readiness_polling_succeeds_on_retry() {
        let attempts = Cell::new(0_u32);
        let config = ReadinessConfig::new(3, MIN_READINESS_INTERVAL, MIN_READINESS_REQUEST_TIMEOUT)
            .expect("valid readiness config");

        let result = poll_readiness_with(&config, || {
            let attempt = attempts.get() + 1;
            attempts.set(attempt);
            async move { attempt >= 3 }
        })
        .await;

        assert!(result.is_ok());
        assert_eq!(attempts.get(), 3);
    }

    #[tokio::test]
    async fn readiness_polling_fails_closed_after_max_attempts() {
        let attempts = Cell::new(0_u32);
        let config = ReadinessConfig::new(3, MIN_READINESS_INTERVAL, MIN_READINESS_REQUEST_TIMEOUT)
            .expect("valid readiness config");

        let result: Result<(), VerifyError> = poll_readiness_with(&config, || {
            attempts.set(attempts.get() + 1);
            async { Err::<(), VerifyError>(VerifyError::Readiness("still not ready".to_owned())) }
        })
        .await;

        assert!(matches!(result, Err(VerifyError::Readiness(_))));
        assert_eq!(attempts.get(), 3);
    }

    #[tokio::test]
    async fn readiness_polling_enforces_the_wall_clock_budget() {
        let config = ReadinessConfig::new(2, MIN_READINESS_INTERVAL, MIN_READINESS_REQUEST_TIMEOUT)
            .expect("valid readiness config");
        let budget = readiness_wall_clock_budget(&config);
        assert_eq!(
            budget,
            MIN_READINESS_REQUEST_TIMEOUT
                .saturating_mul(2)
                .saturating_add(MIN_READINESS_INTERVAL)
        );
        let started = std::time::Instant::now();

        let result = tokio::time::timeout(
            budget.saturating_add(Duration::from_millis(500)),
            poll_readiness_with(&config, || async {
                tokio::time::sleep(Duration::from_secs(30)).await;
                false
            }),
        )
        .await;

        let elapsed = started.elapsed();
        assert!(
            matches!(result, Ok(Err(VerifyError::Readiness(_)))),
            "readiness polling must fail closed within its budget"
        );
        assert!(
            elapsed <= budget.saturating_add(Duration::from_millis(500)),
            "readiness polling exceeded its wall-clock budget: {elapsed:?}"
        );
    }

    #[test]
    fn compose_ps_parses_ndjson_and_json_array() {
        let ndjson = concat!(
            "{\"Name\":\"demo-api-1\",\"Service\":\"api\",\"State\":\"running\",",
            "\"Health\":\"healthy\",\"Running\":true}\n",
            "{\"Name\":\"demo-worker-1\",\"Service\":\"worker\",\"State\":\"exited\",",
            "\"Health\":\"\",\"Running\":false}\n",
        );
        let statuses = parse_compose_ps_output(ndjson).expect("NDJSON should parse");
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[0].name, "demo-api-1");
        assert_eq!(statuses[0].service, "api");
        assert_eq!(statuses[0].state, "running");
        assert_eq!(statuses[0].health.as_deref(), Some("healthy"));
        assert!(statuses[0].running);
        assert_eq!(statuses[1].health, None);
        assert!(!statuses[1].running);

        let array = concat!(
            "[",
            "{\"name\":\"api\",\"service\":\"api\",\"state\":\"running\",",
            "\"health\":\"healthy\",\"running\":true},",
            "{\"name\":\"db\",\"service\":\"db\",\"state\":\"running\"}",
            "]",
        );
        let statuses = parse_compose_ps_output(array).expect("JSON array should parse");
        assert_eq!(statuses.len(), 2);
        assert!(statuses[0].running);
        assert!(statuses[1].running);
        assert_eq!(statuses[1].health, None);
    }

    #[test]
    fn compose_ps_rejects_malformed_oversized_and_capped_input() {
        for malformed in [
            "{not-json}",
            "[{\"name\":1}]",
            "{\"name\":\"api\"}",
            "{\"Name\":\"api\",\"Service\":\"api\",\"State\":7}",
        ] {
            assert!(
                parse_compose_ps_output(malformed).is_err(),
                "accepted malformed compose output {malformed:?}"
            );
        }

        let oversized = "x".repeat(MAX_COMPOSE_PS_INPUT_BYTES + 1);
        assert!(parse_compose_ps_output(&oversized).is_err());

        let mut capped = String::new();
        for index in 0..=MAX_COMPOSE_SERVICES {
            let line = format!(
                "{{\"Name\":\"demo-{index}\",\"Service\":\"svc-{index}\",\"State\":\"running\",\"Running\":true}}\n"
            );
            capped.push_str(&line);
        }
        assert!(parse_compose_ps_output(&capped).is_err());
    }

    #[test]
    fn compose_recipe_uses_argv_only_docker_invocation() {
        let recipe = compose_ps_recipe(Some("demo-project")).expect("valid compose recipe");
        assert_eq!(recipe.phase, VerifyPhase::ComposeProbe);
        assert_eq!(recipe.program, "docker");
        assert_eq!(
            recipe.args.join(" "),
            "compose -p demo-project ps --format json"
        );

        let recipe = compose_ps_recipe(None).expect("valid compose recipe without project");
        assert_eq!(recipe.args.join(" "), "compose ps --format json");
        assert!(compose_ps_recipe(Some("bad name")).is_err());
        assert!(compose_ps_recipe(Some("UPPER")).is_err());
    }

    #[cfg(unix)]
    const VERIFY_ENV_CHILD_MARKER: &str = "ROW53_VERIFY_ENV_CHILD";
    #[cfg(unix)]
    const VERIFY_ENV_SECRET_KEY: &str = "OPENAI_API_KEY";
    #[cfg(unix)]
    const VERIFY_ENV_SECRET_VALUE: &str = "row53-injected-value-not-a-real-key";

    #[cfg(unix)]
    #[test]
    fn verify_runner_strips_inherited_secret_environment() {
        let executable = std::env::current_exe().expect("test executable path");
        let output = std::process::Command::new(executable)
            .args([
                "--exact",
                "verify::tests::verify_runner_strips_inherited_secret_environment_child",
                "--nocapture",
            ])
            .env(VERIFY_ENV_CHILD_MARKER, "1")
            .env(VERIFY_ENV_SECRET_KEY, VERIFY_ENV_SECRET_VALUE)
            .env("ROW53_SAFE_PARENT_SETTING", "parent-value")
            .output()
            .expect("child verify environment test process");
        assert!(
            output.status.success(),
            "child verify environment test failed"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_runner_strips_inherited_secret_environment_child() {
        if std::env::var_os(VERIFY_ENV_CHILD_MARKER).is_none() {
            return;
        }
        assert!(
            std::env::var_os(VERIFY_ENV_SECRET_KEY).is_some(),
            "child process did not inherit the injected key"
        );

        let directory = tempdir().expect("temp directory");
        let recipe = VerifyRecipe::new(
            VerifyPhase::Test,
            "env-probe",
            "env",
            Vec::new(),
            Duration::from_secs(10),
        )
        .expect("valid env recipe");
        let result = run_verify_phase(
            &recipe,
            directory.path(),
            &[("ROW53_SAFE_SETTING", "enabled")],
        )
        .await
        .expect("env probe should run");

        assert!(result.success);
        assert!(result.stdout.contains("ROW53_SAFE_SETTING=enabled"));
        assert!(!result.stdout.contains(VERIFY_ENV_SECRET_KEY));
        assert!(!result.stdout.contains(VERIFY_ENV_SECRET_VALUE));
        assert!(!result.stdout.contains("ROW53_SAFE_PARENT_SETTING"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_phase_reports_timeout_and_kills_the_child() {
        let directory = tempdir().unwrap();
        let recipe = VerifyRecipe::new(
            VerifyPhase::Test,
            "timeout-probe",
            "sleep",
            vec!["5".to_owned()],
            Duration::from_millis(25),
        )
        .unwrap();
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            run_verify_phase(&recipe, directory.path(), &[]),
        )
        .await
        .expect("verify timeout test hung")
        .expect("timeout should still return a result");
        assert!(result.timed_out);
        assert_eq!(result.exit_code, -1);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn verify_phase_rejects_symlinked_and_non_directory_working_directories() {
        let directory = tempdir().expect("temp directory");
        let target = directory.path().join("target");
        std::fs::create_dir(&target).expect("create target directory");
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&target, &link).expect("create directory symlink");
        let file = directory.path().join("file");
        std::fs::write(&file, b"not a directory").expect("create regular file");
        let recipe = VerifyRecipe::new(
            VerifyPhase::Test,
            "cwd-probe",
            "env",
            Vec::new(),
            Duration::from_secs(5),
        )
        .expect("valid cwd recipe");

        for cwd in [&link, &file] {
            let result = run_verify_phase(&recipe, cwd, &[]).await;
            assert!(
                matches!(result, Err(VerifyError::WorkingDirectory(_))),
                "unsafe working directory {cwd:?} must be rejected before spawn"
            );
        }
    }
}
