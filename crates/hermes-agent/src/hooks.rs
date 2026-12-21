//! Explicitly consented, redacted argv-based shell hooks for tool interception.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, SecretScope, SessionId, ToolCall};
use hermes_security::Redactor;
use hermes_terminal::{
    build_clean_env, capture_bounded, kill_optional_process_group, wait_and_cleanup_group,
};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

use crate::interceptor::ToolInterceptor;
use hermes_tools::trait_def::ToolResult;

/// Maximum number of hooks retained by one interceptor.
pub const MAX_SHELL_HOOKS: usize = 16;
const MAX_HOOK_STDIN_BYTES: usize = 256 * 1024;
const MAX_DECISION_TEXT_BYTES: usize = 4 * 1024;
const REAP_GRACE: Duration = Duration::from_secs(2);

/// Tool lifecycle event delivered to a shell hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HookEvent {
    /// Runs before approval and tool execution.
    BeforeTool,
    /// Runs after tool execution finishes, inspecting call metadata only (not the tool result).
    AfterTool,
}

impl HookEvent {
    fn as_str(self) -> &'static str {
        match self {
            Self::BeforeTool => "before_tool",
            Self::AfterTool => "after_tool",
        }
    }
}

/// Configuration for one external shell hook.
#[derive(Debug, Clone)]
pub struct ShellHookConfig {
    /// Executable followed by its arguments; no shell wrapper is inserted.
    pub command: Vec<String>,
    /// Tool lifecycle events on which this hook runs.
    pub events: BTreeSet<HookEvent>,
    /// Process deadline in seconds, clamped to `1..=30`.
    pub timeout_secs: u64,
    /// Maximum stdout bytes, clamped to `1024..=262144`.
    pub max_output_bytes: usize,
    /// Explicit operator consent required before any process can be spawned.
    pub consented: bool,
    /// Whether `BeforeTool` operational or protocol failures block execution.
    /// `AfterTool` failures always leave the completed result unchanged and are logged without content.
    pub fail_closed: bool,
}

impl Default for ShellHookConfig {
    fn default() -> Self {
        Self {
            command: Vec::new(),
            events: BTreeSet::from([HookEvent::BeforeTool]),
            timeout_secs: 5,
            max_output_bytes: 64 * 1024,
            consented: false,
            fail_closed: true,
        }
    }
}

/// Decision returned by a shell hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookDecision {
    /// Continue tool interception or observation.
    Allow,
    /// Deny the tool call with a bounded, redacted explanation.
    Block {
        /// Safe explanation suitable for a tool error.
        reason: String,
    },
    /// Supply bounded, redacted contextual guidance to callers of [`ShellHookInterceptor::evaluate`].
    /// The [`ToolInterceptor`] adapter logs only that context was returned.
    Context {
        /// Safe contextual message; it is never logged by the interceptor.
        message: String,
    },
}

/// Runs configured hooks with clean environments and bounded, redacted I/O.
pub struct ShellHookInterceptor {
    hooks: Vec<ShellHookConfig>,
    workspace_root: PathBuf,
    secrets: Arc<SecretScope>,
}

impl ShellHookInterceptor {
    /// Validate and construct an interceptor containing at most [`MAX_SHELL_HOOKS`] hooks.
    pub fn new(
        hooks: Vec<ShellHookConfig>,
        workspace_root: impl Into<PathBuf>,
        secrets: Arc<SecretScope>,
    ) -> HermesResult<Self> {
        if hooks.len() > MAX_SHELL_HOOKS {
            return Err(HermesError::Validation(format!(
                "shell hook limit of {MAX_SHELL_HOOKS} exceeded"
            )));
        }
        for config in &hooks {
            validate_command(config)?;
        }
        let workspace_root = workspace_root.into();
        validate_workspace_root(&workspace_root)?;
        Ok(Self {
            hooks,
            workspace_root,
            secrets,
        })
    }

    /// Evaluate every hook subscribed to `event` in configuration order.
    ///
    /// The first block wins. Otherwise one context decision is retained, or allow is returned.
    /// Exit status `2` always blocks. Other failures block `BeforeTool` when `fail_closed` is true;
    /// `AfterTool` failures only emit metadata-only warnings and allow the unchanged result.
    pub async fn evaluate(
        &self,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<HookDecision> {
        for config in self.hooks_for(event) {
            if !config.consented {
                return Err(HermesError::Security(
                    "shell hook requires explicit consent".to_owned(),
                ));
            }
        }

        let mut context = None;
        for config in self.hooks_for(event) {
            match self.execute(config, event, call, session_id).await? {
                HookDecision::Allow => {}
                decision @ HookDecision::Block { .. } => return Ok(decision),
                HookDecision::Context { message } => {
                    if context.is_none() {
                        context = Some(HookDecision::Context { message });
                    }
                }
            }
        }
        Ok(context.unwrap_or(HookDecision::Allow))
    }

    fn hooks_for(&self, event: HookEvent) -> impl Iterator<Item = &ShellHookConfig> {
        self.hooks
            .iter()
            .filter(move |config| config.events.contains(&event))
    }

    async fn execute(
        &self,
        config: &ShellHookConfig,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<HookDecision> {
        let Some(payload) = self.redacted_payload(event, call, session_id)? else {
            return Ok(Self::failure(config, event, "stdin_limit"));
        };
        validate_workspace_root(&self.workspace_root)?;
        let (program, args) = config.command.split_first().ok_or_else(|| {
            HermesError::Validation("shell hook command argv must not be empty".to_owned())
        })?;
        let mut command = Command::new(program);
        command
            .args(args)
            .current_dir(&self.workspace_root)
            .env_clear()
            .envs(clean_environment())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        #[cfg(unix)]
        command.process_group(0);

        let Ok(mut child) = command.spawn() else {
            return Ok(Self::failure(config, event, "spawn"));
        };
        let mut guard = HookProcessGuard::new(child.id());
        let pipes = child.stdin.take().zip(child.stdout.take());
        let Some((stdin, stdout)) = pipes else {
            terminate_child(&mut child, &mut guard).await;
            return Ok(Self::failure(config, event, "pipes"));
        };
        let max_output_bytes = config.max_output_bytes.clamp(1024, 256 * 1024);
        let execution = tokio::time::timeout(
            Duration::from_secs(config.timeout_secs.clamp(1, 30)),
            drive_child(
                &mut child,
                &mut guard,
                stdin,
                stdout,
                &payload,
                max_output_bytes,
            ),
        )
        .await;

        let (status, output) = match execution {
            Ok(Ok(DriveOutcome::Completed(status, output))) => (status, output),
            Ok(Ok(DriveOutcome::OutputLimitExceeded)) => {
                terminate_child(&mut child, &mut guard).await;
                return Ok(Self::failure(config, event, "output_limit"));
            }
            Ok(Err(_)) => {
                terminate_child(&mut child, &mut guard).await;
                return Ok(Self::failure(config, event, "io"));
            }
            Err(_) => {
                terminate_child(&mut child, &mut guard).await;
                return Ok(Self::failure(config, event, "timeout"));
            }
        };
        let output = String::from_utf8_lossy(&output);
        if status.code() == Some(2) {
            return Ok(HookDecision::Block {
                reason: self.block_reason(&output),
            });
        }
        if !status.success() {
            return Ok(Self::failure(config, event, "exit_status"));
        }
        Ok(self.parse_success(config, event, &output))
    }

    fn redacted_payload(
        &self,
        event: HookEvent,
        call: &ToolCall,
        session_id: &SessionId,
    ) -> HermesResult<Option<Vec<u8>>> {
        let mut payload = json!({
            "event": event.as_str(),
            "session_id": session_id.as_str(),
            "tool": call.name,
            "arguments": call.arguments,
        });
        crate::engine::redact_json_value(&mut payload, Some(self.secrets.as_ref()));
        let mut writer = BoundedJsonWriter::new(MAX_HOOK_STDIN_BYTES);
        if let Err(error) = serde_json::to_writer(&mut writer, &payload) {
            if writer.exceeded {
                return Ok(None);
            }
            return Err(error.into());
        }
        Ok(Some(writer.buffer))
    }

    fn parse_success(
        &self,
        config: &ShellHookConfig,
        event: HookEvent,
        output: &str,
    ) -> HookDecision {
        let trimmed = output.trim();
        if trimmed.is_empty() {
            return HookDecision::Allow;
        }
        let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
            return Self::failure(config, event, "invalid_json");
        };
        match value.get("decision").and_then(Value::as_str) {
            Some("allow") => HookDecision::Allow,
            Some("block") => {
                let reason = value
                    .get("reason")
                    .and_then(Value::as_str)
                    .unwrap_or("shell hook blocked tool call");
                HookDecision::Block {
                    reason: self.bounded_redacted(reason),
                }
            }
            Some("context") => {
                let message = value
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("shell hook returned context");
                HookDecision::Context {
                    message: self.bounded_redacted(message),
                }
            }
            _ => Self::failure(config, event, "invalid_decision"),
        }
    }

    fn failure(config: &ShellHookConfig, event: HookEvent, kind: &'static str) -> HookDecision {
        tracing::warn!(
            event = event.as_str(),
            failure = kind,
            "shell hook failed; applying lifecycle policy"
        );
        if event == HookEvent::BeforeTool && config.fail_closed {
            HookDecision::Block {
                reason: "shell hook failed closed".to_owned(),
            }
        } else {
            HookDecision::Allow
        }
    }

    fn block_reason(&self, output: &str) -> String {
        let trimmed = output.trim();
        if trimmed.is_empty() {
            "shell hook blocked tool call (exit 2)".to_owned()
        } else {
            self.bounded_redacted(trimmed)
        }
    }

    fn bounded_redacted(&self, input: &str) -> String {
        let first_pass = Redactor::redact_text(input, Some(self.secrets.as_ref()));
        let sanitized: String = first_pass
            .chars()
            .filter(|character| !character.is_control() && !is_bidi_or_format(*character))
            .collect();
        // Second redaction pass after stripping invisible format/control
        // characters prevents split credentials (e.g. `secret\u{200B}-value`)
        // from being reassembled and leaked verbatim.
        let second_pass = Redactor::redact_text(&sanitized, Some(self.secrets.as_ref()));
        capture_bounded(second_pass.as_bytes(), MAX_DECISION_TEXT_BYTES).0
    }
}

/// Whether a character is an invisible Unicode format (`Cf`) or bidi character.
///
/// Covers the complete Unicode 16.0 General Category `Cf` set plus invisible
/// joiners/fillers so zero-width or tag characters cannot disguise hook output
/// or split a credential across the first redaction pass.
const fn is_bidi_or_format(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{115F}'..='\u{1160}'
            | '\u{17B4}'..='\u{17B5}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
            | '\u{E0020}'..='\u{E007F}'
    )
}

#[async_trait::async_trait]
impl ToolInterceptor for ShellHookInterceptor {
    async fn before_tool_call(&self, call: &ToolCall, session_id: &SessionId) -> HermesResult<()> {
        match self
            .evaluate(HookEvent::BeforeTool, call, session_id)
            .await?
        {
            HookDecision::Allow => Ok(()),
            HookDecision::Block { reason } => Err(HermesError::Security(reason)),
            HookDecision::Context { .. } => {
                tracing::info!("before-tool shell hook returned context");
                Ok(())
            }
        }
    }

    async fn after_tool_call(&self, call: &ToolCall, _result: &ToolResult, session_id: &SessionId) {
        match self.evaluate(HookEvent::AfterTool, call, session_id).await {
            Ok(HookDecision::Allow) => {}
            Ok(HookDecision::Block { .. }) => {
                tracing::warn!("after-tool shell hook requested a block; result left unchanged");
            }
            Ok(HookDecision::Context { .. }) => {
                tracing::info!("after-tool shell hook returned context");
            }
            Err(_) => {
                tracing::warn!("after-tool shell hook failed; result left unchanged");
            }
        }
    }
}

fn validate_command(config: &ShellHookConfig) -> HermesResult<()> {
    let program = config.command.first().ok_or_else(|| {
        HermesError::Validation("shell hook command argv must not be empty".to_owned())
    })?;
    if program.trim().is_empty() {
        return Err(HermesError::Validation(
            "shell hook program must not be empty".to_owned(),
        ));
    }
    // Only absolute programs are accepted: a bare or relative name would be
    // resolved through `PATH` or the process working directory, letting a
    // hostile environment shadow the operator-configured binary.
    if !Path::new(program).is_absolute() {
        return Err(HermesError::Validation(
            "shell hook program must be an absolute path".to_owned(),
        ));
    }
    if config
        .command
        .iter()
        .any(|argument| argument.contains('\0'))
    {
        return Err(HermesError::Validation(
            "shell hook command must not contain NUL bytes".to_owned(),
        ));
    }
    Ok(())
}

fn clean_environment() -> BTreeMap<String, String> {
    let mut environment: BTreeMap<String, String> = build_clean_env(&BTreeMap::new())
        .into_iter()
        .filter(|(key, _)| matches!(key.as_str(), "PATH" | "HOME" | "TMPDIR"))
        .collect();
    environment
        .entry("PATH".to_owned())
        .or_insert_with(|| "/usr/local/bin:/usr/bin:/bin".to_owned());
    environment
}

fn validate_workspace_root(path: &Path) -> HermesResult<()> {
    if path.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "shell hook workspace root must not be empty".to_owned(),
        ));
    }
    // Every component prefix from the filesystem root down is inspected with
    // `symlink_metadata` so neither the leaf nor any ancestor may traverse a
    // symlink: once each prefix is verified symlink-free, kernel resolution of
    // the full path cannot escape the operator-approved tree.
    let mut prefix = PathBuf::new();
    for component in path.components() {
        prefix.push(component.as_os_str());
        let meta = std::fs::symlink_metadata(&prefix).map_err(|error| {
            HermesError::Validation(format!(
                "shell hook workspace root could not be inspected: {}",
                error.kind()
            ))
        })?;
        if meta.file_type().is_symlink() {
            return Err(HermesError::Security(
                "shell hook workspace root must not contain symlinked components".to_owned(),
            ));
        }
        if !meta.is_dir() {
            return Err(HermesError::Validation(
                "shell hook workspace root must be a directory".to_owned(),
            ));
        }
    }
    Ok(())
}

struct BoundedJsonWriter {
    buffer: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedJsonWriter {
    const fn new(limit: usize) -> Self {
        Self {
            buffer: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl std::io::Write for BoundedJsonWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buffer.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::FileTooLarge,
                "shell hook stdin payload exceeded size limit",
            ));
        }
        self.buffer.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct HookProcessGuard {
    pgid: Option<u32>,
}

impl HookProcessGuard {
    const fn new(pgid: Option<u32>) -> Self {
        Self { pgid }
    }

    const fn pgid(&self) -> Option<u32> {
        self.pgid
    }

    fn kill_now(&mut self) {
        kill_optional_process_group(self.pgid.take());
    }

    const fn disarm(&mut self) {
        self.pgid = None;
    }
}

impl Drop for HookProcessGuard {
    fn drop(&mut self) {
        self.kill_now();
    }
}

enum DriveOutcome {
    Completed(ExitStatus, Vec<u8>),
    OutputLimitExceeded,
}

async fn drive_child(
    child: &mut Child,
    guard: &mut HookProcessGuard,
    stdin: ChildStdin,
    stdout: ChildStdout,
    payload: &[u8],
    max_output_bytes: usize,
) -> std::io::Result<DriveOutcome> {
    let write_stdin = async {
        let mut stdin = stdin;
        let write_result = stdin.write_all(payload).await;
        let shutdown_result = stdin.shutdown().await;
        drop(stdin);
        match write_result.and(shutdown_result) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
            Err(error) => Err(error),
        }
    };
    let read_stdout = async {
        let read_limit = u64::try_from(max_output_bytes.saturating_add(1)).unwrap_or(u64::MAX);
        let mut bounded_stdout = stdout.take(read_limit);
        let mut output = Vec::new();
        let read_result = bounded_stdout.read_to_end(&mut output).await;
        drop(bounded_stdout);
        read_result.map(|_| output)
    };
    let (stdin_result, stdout_result) = tokio::join!(write_stdin, read_stdout);
    let output = stdout_result?;
    if output.len() > max_output_bytes {
        return Ok(DriveOutcome::OutputLimitExceeded);
    }
    stdin_result?;
    let pgid = guard.pgid();
    let status = wait_and_cleanup_group(child, pgid, || guard.disarm()).await?;
    guard.disarm();
    Ok(DriveOutcome::Completed(status, output))
}

async fn terminate_child(child: &mut Child, guard: &mut HookProcessGuard) {
    guard.kill_now();
    if let Err(error) = child.start_kill() {
        tracing::debug!(error_kind = ?error.kind(), "failed to signal shell hook child");
    }
    guard.disarm();
    let _ = tokio::time::timeout(REAP_GRACE, child.wait()).await;
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::TempDir;

    use super::*;

    fn config(script: &str) -> ShellHookConfig {
        ShellHookConfig {
            command: vec!["/bin/sh".to_owned(), "-c".to_owned(), script.to_owned()],
            consented: true,
            ..ShellHookConfig::default()
        }
    }

    fn interceptor(
        directory: &TempDir,
        config: ShellHookConfig,
        secrets: Arc<SecretScope>,
    ) -> ShellHookInterceptor {
        ShellHookInterceptor::new(vec![config], directory.path(), secrets).unwrap()
    }

    fn call(arguments: Value) -> ToolCall {
        ToolCall {
            id: "hook-call".to_owned(),
            name: "read_file".to_owned(),
            arguments,
        }
    }

    #[tokio::test]
    async fn unconsented_hook_fails_closed_without_spawning() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            ShellHookConfig {
                consented: false,
                ..config("printf ran > hook-ran")
            },
            Arc::new(SecretScope::in_memory()),
        );
        let error = hook
            .before_tool_call(&call(json!({})), &SessionId::generate())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Security(message) if message == "shell hook requires explicit consent"
        ));
        assert!(!directory.path().join("hook-ran").exists());
    }

    #[test]
    fn empty_or_invalid_argv_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        for command in [
            Vec::new(),
            vec!["   ".to_owned()],
            vec!["/bin/sh".to_owned(), "bad\0argument".to_owned()],
            // Bare, `./`-relative, and `..`-relative programs resolve through
            // `PATH` or the working directory and must be rejected.
            vec!["sh".to_owned()],
            vec!["./hook.sh".to_owned()],
            vec!["../escape/hook".to_owned()],
        ] {
            let config = ShellHookConfig {
                command,
                consented: true,
                ..ShellHookConfig::default()
            };
            let result = ShellHookInterceptor::new(
                vec![config],
                directory.path(),
                Arc::new(SecretScope::in_memory()),
            );
            assert!(matches!(result, Err(HermesError::Validation(_))));
        }
    }

    #[tokio::test]
    async fn workspace_root_rejects_symlinked_ancestor_components_and_empty_paths() {
        let directory = tempfile::tempdir().unwrap();
        let real = directory.path().join("real");
        fs::create_dir_all(real.join("ws")).unwrap();
        let link = directory.path().join("link");
        std::os::unix::fs::symlink(&real, &link).unwrap();

        // The leaf is a real directory, but an ancestor component is a
        // symlink that resolves outside the approved tree.
        let ancestor_result = ShellHookInterceptor::new(
            vec![config("true")],
            link.join("ws"),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(
            ancestor_result,
            Err(HermesError::Security(message))
                if message.contains("symlinked components")
        ));

        // A deep descendant of a symlinked ancestor is rejected the same way.
        let deep_result = ShellHookInterceptor::new(
            vec![config("true")],
            link.join("ws").join("nested"),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(deep_result, Err(HermesError::Security(_))));

        let empty_result = ShellHookInterceptor::new(
            vec![config("true")],
            Path::new(""),
            Arc::new(SecretScope::in_memory()),
        );
        assert!(matches!(empty_result, Err(HermesError::Validation(_))));
    }

    #[tokio::test]
    async fn before_tool_allows_successful_hook() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(decision, HookDecision::Allow);
    }

    #[tokio::test]
    async fn before_tool_blocks_on_exit_two() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf denied; exit 2"),
            Arc::new(SecretScope::in_memory()),
        );
        let error = hook
            .before_tool_call(&call(json!({})), &SessionId::generate())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Security(message) if message.contains("denied")
        ));
    }

    #[tokio::test]
    async fn before_tool_blocks_on_stdout_json() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config("printf '{\"decision\":\"block\",\"reason\":\"nope\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "nope".to_owned()
            }
        );
    }

    #[tokio::test]
    async fn timeout_kills_child_and_fails_closed() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            ShellHookConfig {
                command: config("echo $$ > hook.pid; sleep 30").command,
                timeout_secs: 1,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        assert_process_terminated(directory.path()).await;
    }

    #[tokio::test]
    async fn secrets_are_redacted_before_stdin_reaches_hook() {
        const SECRET: &str = "synthetic-hook-secret-123456";
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HOOK_TEST_SECRET", SECRET).unwrap();
        let hook = interceptor(
            &directory,
            config("cat > payload.json; printf '{\"decision\":\"allow\"}'"),
            Arc::new(secrets),
        );
        hook.before_tool_call(
            &call(json!({"note": format!("prefix {SECRET} suffix")})),
            &SessionId::generate(),
        )
        .await
        .unwrap();

        let payload = fs::read_to_string(directory.path().join("payload.json")).unwrap();
        assert!(!payload.contains(SECRET));
        assert!(payload.contains("[REDACTED]"));
        let decoded: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(decoded["event"], "before_tool");
        assert_eq!(decoded["arguments"]["note"], "prefix [REDACTED] suffix");
    }

    async fn assert_pid_terminated(pid_file: &Path) {
        let pid = fs::read_to_string(pid_file).unwrap();
        for _ in 0..100 {
            let finished = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p"])
                .arg(pid.trim())
                .output()
                .is_ok_and(|output| !output.status.success());
            if finished {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("shell hook process {} remained running", pid.trim());
    }

    async fn assert_process_terminated(directory: &Path) {
        assert_pid_terminated(&directory.join("hook.pid")).await;
    }

    #[tokio::test]
    async fn pre_serialization_redaction_preserves_valid_json_for_special_chars_and_keys() {
        const QUOTED_SECRET: &str = "quoted\"secret\nline2\\slash";
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("QUOTED_SECRET", QUOTED_SECRET).unwrap();
        let hook = interceptor(
            &directory,
            config("cat > payload.json; printf '{\"decision\":\"allow\"}'"),
            Arc::new(secrets),
        );
        hook.before_tool_call(
            &call(json!({
                "note": format!("before {QUOTED_SECRET} after"),
                "password": "hunter2_secret",
                "token": "sk-1234567890123456",
            })),
            &SessionId::generate(),
        )
        .await
        .unwrap();

        let payload = fs::read_to_string(directory.path().join("payload.json")).unwrap();
        assert!(!payload.contains("quoted"));
        assert!(!payload.contains("line2"));
        assert!(!payload.contains("hunter2_secret"));
        assert!(!payload.contains("sk-1234567890123456"));
        let decoded: Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(decoded["arguments"]["note"], "before [REDACTED] after");
        assert_eq!(decoded["arguments"]["password"], "[REDACTED]");
        assert_eq!(decoded["arguments"]["token"], "[REDACTED]");
    }

    #[tokio::test]
    async fn stdin_and_output_limits_and_control_stripping_and_workspace_checks() {
        let directory = tempfile::tempdir().unwrap();

        // Reject symlink and non-directory workspace roots.
        let link = directory.path().join("ws-link");
        std::os::unix::fs::symlink(directory.path(), &link).unwrap();
        assert!(matches!(
            ShellHookInterceptor::new(
                vec![config("true")],
                &link,
                Arc::new(SecretScope::in_memory())
            ),
            Err(HermesError::Security(_))
        ));
        let file = directory.path().join("not-a-dir");
        fs::write(&file, b"x").unwrap();
        assert!(matches!(
            ShellHookInterceptor::new(
                vec![config("true")],
                &file,
                Arc::new(SecretScope::in_memory())
            ),
            Err(HermesError::Validation(_))
        ));

        // Oversized stdin fails closed without spawning the hook.
        let stdin_hook = interceptor(
            &directory,
            config("printf ran > spawned; printf '{\"decision\":\"allow\"}'"),
            Arc::new(SecretScope::in_memory()),
        );
        let huge = "a".repeat(MAX_HOOK_STDIN_BYTES + 1);
        let decision = stdin_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({ "blob": huge })),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        assert!(!directory.path().join("spawned").exists());

        // Oversized stdout triggers output_limit promptly without stalling.
        let out_hook = interceptor(
            &directory,
            ShellHookConfig {
                command: config("echo $$ > out.pid; yes aaaa").command,
                max_output_bytes: 1024,
                timeout_secs: 5,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        );
        let decision = out_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert!(matches!(decision, HookDecision::Block { .. }));
        if directory.path().join("out.pid").exists() {
            assert_pid_terminated(&directory.path().join("out.pid")).await;
        }

        // ASCII control characters (including ANSI escapes and newlines) are stripped.
        let ctrl_hook = interceptor(
            &directory,
            config(r#"printf '%s' '{"decision":"block","reason":"bad\u001b[31m\nline\tok"}'"#),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = ctrl_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "bad[31mlineok".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn hook_output_strips_unicode_bidi_and_format_characters() {
        let directory = tempfile::tempdir().unwrap();
        // The literal `\uXXXX` escapes are decoded by the hook's JSON parser,
        // so the reason carries real bidi/format characters (RLO, LRI, ZWSP,
        // Arabic letter mark) into `bounded_redacted`.
        let bidi_hook = interceptor(
            &directory,
            config(
                r#"printf '%s' '{"decision":"block","reason":"b\u202Ea\u2066d\u200Bok\u061C"}'"#,
            ),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = bidi_hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(
            decision,
            HookDecision::Block {
                reason: "badok".to_owned(),
            }
        );
    }

    #[tokio::test]
    async fn normal_exit_and_outer_cancel_clean_up_grandchild_processes() {
        let directory = tempfile::tempdir().unwrap();
        let hook = interceptor(
            &directory,
            config(
                "sleep 30 >/dev/null 2>&1 </dev/null & echo $! > grandchild.pid; printf '{\"decision\":\"allow\"}'",
            ),
            Arc::new(SecretScope::in_memory()),
        );
        let decision = hook
            .evaluate(
                HookEvent::BeforeTool,
                &call(json!({})),
                &SessionId::generate(),
            )
            .await
            .unwrap();
        assert_eq!(decision, HookDecision::Allow);
        assert_pid_terminated(&directory.path().join("grandchild.pid")).await;

        let cancel_hook = Arc::new(interceptor(
            &directory,
            ShellHookConfig {
                command: config(
                    "sleep 30 >/dev/null 2>&1 </dev/null & echo $! > cancel_gc.pid; wait",
                )
                .command,
                timeout_secs: 30,
                consented: true,
                ..ShellHookConfig::default()
            },
            Arc::new(SecretScope::in_memory()),
        ));
        let task = tokio::spawn({
            let cancel_hook = Arc::clone(&cancel_hook);
            async move {
                let _ = cancel_hook
                    .evaluate(
                        HookEvent::BeforeTool,
                        &call(json!({})),
                        &SessionId::generate(),
                    )
                    .await;
            }
        });
        let pid_file = directory.path().join("cancel_gc.pid");
        for _ in 0..100 {
            if fs::read_to_string(&pid_file).is_ok_and(|content| !content.trim().is_empty()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task.abort();
        let _ = task.await;
        assert_pid_terminated(&pid_file).await;
    }

    #[test]
    fn bounded_redacted_strips_all_cf_characters_and_redacts_reassembled_secrets() {
        let directory = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        let secret = "fixture-split-hook-secret-42";
        secrets.set("HOOK_TEST_SECRET", secret).unwrap();
        let hook = interceptor(&directory, config("true"), Arc::new(secrets));

        let ranges: &[std::ops::RangeInclusive<char>] = &[
            '\u{00AD}'..='\u{00AD}',
            '\u{034F}'..='\u{034F}',
            '\u{0600}'..='\u{0605}',
            '\u{061C}'..='\u{061C}',
            '\u{06DD}'..='\u{06DD}',
            '\u{070F}'..='\u{070F}',
            '\u{0890}'..='\u{0891}',
            '\u{08E2}'..='\u{08E2}',
            '\u{115F}'..='\u{1160}',
            '\u{17B4}'..='\u{17B5}',
            '\u{180E}'..='\u{180E}',
            '\u{200B}'..='\u{200F}',
            '\u{202A}'..='\u{202E}',
            '\u{2060}'..='\u{2064}',
            '\u{2066}'..='\u{206F}',
            '\u{3164}'..='\u{3164}',
            '\u{FEFF}'..='\u{FEFF}',
            '\u{FFA0}'..='\u{FFA0}',
            '\u{FFF9}'..='\u{FFFB}',
            '\u{110BD}'..='\u{110BD}',
            '\u{110CD}'..='\u{110CD}',
            '\u{13430}'..='\u{1343F}',
            '\u{1BCA0}'..='\u{1BCA3}',
            '\u{1D173}'..='\u{1D17A}',
            '\u{E0001}'..='\u{E0001}',
            '\u{E0020}'..='\u{E007F}',
        ];
        for range in ranges {
            for splitter in range.clone() {
                assert!(
                    is_bidi_or_format(splitter),
                    "expected format char U+{:04X}",
                    splitter as u32
                );
                let split = format!("blocked: fixture-split{splitter}-hook-secret-42");
                let rendered = hook.bounded_redacted(&split);
                assert!(
                    !rendered.contains(secret),
                    "split secret leaked for U+{:04X}: {rendered}",
                    splitter as u32
                );
                assert!(rendered.contains("[REDACTED]"), "{rendered}");
                assert!(!rendered.contains(splitter), "{rendered}");
            }
        }
    }
}
