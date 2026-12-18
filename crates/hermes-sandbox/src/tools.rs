//! Model-facing `code_execution` tool backed by the code-execution kernel.
//!
//! [`CodeExecutionTool`] implements [`hermes_tools::Tool`] with
//! `name = "code_execution"` and `toolset = "code_execution"`. It accepts a
//! `language`, `code`, optional `timeout_secs`, and optional `stdin`, enforces
//! the kernel's size limits, redacts secrets from captured streams, and
//! returns structured JSON metadata (`exit_code`, `duration_ms`,
//! `truncated`, `language`) alongside rendered output.
//!
//! Both the `language` enum in [`Tool::parameters_schema`] and request
//! validation are gated on interpreter availability: only languages whose
//! interpreter resolves to an executable regular file on the shared
//! kernel's effective `PATH` (an injected value when the kernel was built
//! with one, otherwise the ambient `PATH` read at call time) are listed and
//! accepted.
//!
//! [`CodeExecutionTool::run`] validates and executes against the shared
//! [`CodeExecutionKernel`] without a live session, while the [`Tool`]
//! implementation additionally uses the session's secret scope for output redaction.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::sync::Arc;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde_json::{Value, json};

use crate::kernel::{CodeExecutionKernel, CodeExecutionRequest, CodeLanguage, MAX_STDIN_BYTES};

/// Model-facing tool executing snippets through [`CodeExecutionKernel`].
pub struct CodeExecutionTool {
    kernel: Arc<CodeExecutionKernel>,
    description: String,
}

impl CodeExecutionTool {
    /// Create a tool backed by `kernel`.
    #[must_use]
    pub fn new(kernel: CodeExecutionKernel) -> Self {
        let description = Self::description_for_limits(kernel.limits());
        Self {
            kernel: Arc::new(kernel),
            description,
        }
    }

    /// Create a tool sharing an already-managed kernel.
    #[must_use]
    pub fn with_kernel(kernel: Arc<CodeExecutionKernel>) -> Self {
        let description = Self::description_for_limits(kernel.limits());
        Self {
            kernel,
            description,
        }
    }

    fn description_for_limits(limits: &crate::kernel::KernelLimits) -> String {
        let timeout = if limits.timeout_secs == 0 {
            "configured".to_owned()
        } else {
            format!("{}-second", limits.timeout_secs)
        };
        format!(
            "Execute a bounded code snippet (python, javascript, bash, sh, rust_script) in the sandboxed code-execution kernel and return captured stdout, stderr, and structured metadata. Limits: {timeout} timeout, max {} KiB output per stream.",
            limits.max_output_bytes / 1024
        )
    }

    /// Kernel backing this tool.
    #[must_use]
    pub fn kernel(&self) -> &CodeExecutionKernel {
        &self.kernel
    }

    /// Effective `PATH` for interpreter availability, read from the kernel
    /// so the advertised languages, tool validation, and kernel validation
    /// all gate on the exact same search list.
    fn effective_path(&self) -> Option<OsString> {
        self.kernel.effective_path()
    }

    /// Validate `args`, execute the snippet, and shape the tool result.
    ///
    /// This is the context-free core of [`Tool::execute`]; failures map to
    /// validation errors and nonzero exits to `is_error` results.
    pub async fn run(&self, args: &Value) -> HermesResult<ToolResult> {
        self.run_with_secrets(args, None).await
    }

    async fn run_with_secrets(
        &self,
        args: &Value,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
        let request = Self::parse_args(args)?;
        let path = self.effective_path();
        if !request.language.is_available_on(path.as_deref()) {
            return Err(request.language.unavailable_interpreter_error());
        }
        let output = self.kernel.execute_with_secrets(request, secrets).await?;
        let metadata = json!({
            "exit_code": output.exit_code,
            "duration_ms": output.duration_ms,
            "truncated": output.truncated,
            "language": output.language.slug(),
        });
        Ok(ToolResult {
            output: render_output(&output),
            is_error: output.exit_code != 0,
            metadata,
        })
    }

    /// Parse and validate model arguments into a kernel request.
    fn parse_args(args: &Value) -> HermesResult<CodeExecutionRequest> {
        let language_raw = args
            .get("language")
            .and_then(Value::as_str)
            .ok_or_else(|| HermesError::Validation("'language' must be a string".to_owned()))?;
        let language: CodeLanguage = language_raw.parse().map_err(HermesError::Validation)?;
        let code = args
            .get("code")
            .and_then(Value::as_str)
            .ok_or_else(|| HermesError::Validation("'code' must be a string".to_owned()))?
            .to_owned();
        if code.trim().is_empty() {
            return Err(HermesError::Validation(
                "'code' must not be empty".to_owned(),
            ));
        }
        let timeout_secs = match args.get("timeout_secs") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_u64().ok_or_else(|| {
                HermesError::Validation("'timeout_secs' must be a non-negative integer".to_owned())
            })?),
        };
        if timeout_secs == Some(0) {
            return Err(HermesError::Validation(
                "'timeout_secs' must be greater than zero".to_owned(),
            ));
        }
        let stdin = match args.get("stdin") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.is_empty() => None,
            Some(Value::String(text)) if text.len() > MAX_STDIN_BYTES => {
                return Err(HermesError::Validation(format!(
                    "'stdin' is {} bytes, exceeding the {MAX_STDIN_BYTES} byte limit",
                    text.len()
                )));
            }
            Some(Value::String(text)) => Some(text.clone()),
            Some(_) => {
                return Err(HermesError::Validation(
                    "'stdin' must be a string".to_owned(),
                ));
            }
        };
        Ok(CodeExecutionRequest {
            language,
            code,
            stdin,
            timeout_secs,
            max_output_bytes: None,
            env: BTreeMap::new(),
        })
    }
}

#[async_trait]
impl Tool for CodeExecutionTool {
    fn name(&self) -> &str {
        "code_execution"
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn toolset(&self) -> &str {
        "code_execution"
    }

    fn parameters_schema(&self) -> Value {
        let languages = available_language_slugs(self.effective_path().as_deref());
        json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": languages,
                    "description": "Snippet language. Only languages whose interpreter binary is an executable file on PATH are listed."
                },
                "code": {
                    "type": "string",
                    "description": "Snippet source code to execute."
                },
                "timeout_secs": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional execution deadline in seconds."
                },
                "stdin": {
                    "type": "string",
                    "description": "Optional standard input delivered to the snippet."
                }
            },
            "required": ["language", "code"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        self.run_with_secrets(&args, Some(ctx.secrets.as_ref()))
            .await
    }
}

/// Slugs of every [`CodeLanguage`] whose interpreter resolves to an existing
/// executable regular file on `path_value`, a `PATH`-style search list.
///
/// `None` (no `PATH` to search) fails closed and lists no languages.
fn available_language_slugs(path_value: Option<&OsStr>) -> Vec<&'static str> {
    CodeLanguage::ALL
        .iter()
        .filter(|language| language.is_available_on(path_value))
        .map(|language| language.slug())
        .collect()
}

/// Render stdout and stderr with exit-status and truncation markers without
/// losing either captured stream.
fn render_output(output: &crate::kernel::CodeExecutionOutput) -> String {
    let mut rendered = output.stdout.clone();
    if !output.stderr.is_empty() {
        if !rendered.is_empty() && !rendered.ends_with('\n') {
            rendered.push('\n');
        }
        rendered.push_str("[stderr]\n");
        rendered.push_str(&output.stderr);
    }
    if output.exit_code != 0 && rendered.trim().is_empty() {
        append_marker(&mut rendered, &format!("[exit code {}]", output.exit_code));
    }
    if output.truncated {
        append_marker(&mut rendered, "[output truncated]");
    }
    rendered
}

/// Append a marker line, preserving line separation.
fn append_marker(output: &mut String, marker: &str) {
    if !output.is_empty() && !output.ends_with('\n') {
        output.push('\n');
    }
    output.push_str(marker);
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]
mod tests {
    use super::*;
    use crate::kernel::KernelLimits;
    use tempfile::{TempDir, tempdir};

    fn tool(directory: &TempDir) -> CodeExecutionTool {
        CodeExecutionTool::new(
            CodeExecutionKernel::new(directory.path(), KernelLimits::default()).unwrap(),
        )
    }

    fn tool_with_limits(directory: &TempDir, limits: KernelLimits) -> CodeExecutionTool {
        CodeExecutionTool::new(CodeExecutionKernel::new(directory.path(), limits).unwrap())
    }

    fn tool_with_interpreter_path(
        directory: &TempDir,
        path_value: Option<&OsStr>,
    ) -> CodeExecutionTool {
        let kernel = CodeExecutionKernel::new(directory.path(), KernelLimits::default())
            .unwrap()
            .with_interpreter_path(path_value.map(OsString::from));
        CodeExecutionTool::new(kernel)
    }

    #[cfg(unix)]
    fn write_interpreter_stub(path: &std::path::Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt;

        std::fs::write(path, b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[test]
    fn tool_surface_matches_the_contract() {
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        assert_eq!(tool.name(), "code_execution");
        assert_eq!(tool.toolset(), "code_execution");
        let description = tool.description();
        assert_ne!(description, "");
        assert!(
            description.chars().all(|character| !character.is_control()),
            "{description:?}"
        );
        let schema = tool.parameters_schema();
        assert_eq!(schema["required"], json!(["language", "code"]));
        let mut languages: Vec<&str> = schema["properties"]["language"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_str)
            .map(Option::unwrap)
            .collect();
        languages.sort_unstable();
        let mut expected: Vec<&str> = CodeLanguage::ALL
            .iter()
            .filter(|language| language.is_available())
            .map(|language| language.slug())
            .collect();
        expected.sort_unstable();
        assert_eq!(languages, expected);
        assert_eq!(tool.kernel().workspace_root(), directory.path());
    }

    #[test]
    fn description_shows_default_kernel_limits() {
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        let description = tool.description();
        assert!(description.starts_with(
            "Execute a bounded code snippet (python, javascript, bash, sh, rust_script) in the sandboxed code-execution kernel and return captured stdout, stderr, and structured metadata."
        ));
        assert!(
            description.ends_with("Limits: 120-second timeout, max 256 KiB output per stream.")
        );
    }

    #[test]
    fn description_shows_custom_kernel_limits() {
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            timeout_secs: 45,
            max_output_bytes: 64 * 1024,
            ..KernelLimits::default()
        };
        let tool = tool_with_limits(&directory, limits);
        assert!(
            tool.description()
                .ends_with("Limits: 45-second timeout, max 64 KiB output per stream.")
        );
    }

    #[test]
    fn description_uses_configured_wording_for_zero_timeout() {
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            timeout_secs: 0,
            max_output_bytes: 32 * 1024,
            ..KernelLimits::default()
        };
        let tool = tool_with_limits(&directory, limits);
        let description = tool.description();
        assert!(description.contains("Limits: configured timeout, max 32 KiB output per stream."));
        assert!(!description.contains("0-second"));
    }

    #[cfg(unix)]
    #[test]
    fn schema_lists_only_languages_resolving_on_the_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        write_interpreter_stub(&bin.join("sh"), 0o755);
        // A regular file without execute permission and a directory named
        // like an interpreter must not be listed.
        write_interpreter_stub(&bin.join("node"), 0o644);
        std::fs::create_dir(bin.join("bash")).unwrap();
        let missing = directory.path().join("missing-bin");
        let path_value =
            std::env::join_paths([missing.as_os_str().to_owned(), bin.as_os_str().to_owned()])
                .unwrap();
        let tool = tool_with_interpreter_path(&directory, Some(path_value.as_os_str()));

        let schema = tool.parameters_schema();
        let languages: Vec<&str> = schema["properties"]["language"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_str)
            .map(Option::unwrap)
            .collect();
        assert_eq!(languages, vec!["python", "sh"]);
    }

    #[test]
    fn schema_lists_no_languages_when_no_interpreter_resolves_on_the_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let tool = tool_with_interpreter_path(&directory, Some(bin.as_os_str()));

        let schema = tool.parameters_schema();
        assert_eq!(schema["properties"]["language"]["enum"], json!([]));
    }

    #[tokio::test]
    async fn tool_rejects_language_missing_from_the_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let tool = tool_with_interpreter_path(&directory, Some(path_value.as_os_str()));

        let error = tool
            .run(&json!({
                "language": "javascript",
                "code": "console.log('never runs')"
            }))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("javascript"), "{message}");
        assert!(message.contains("node"), "{message}");
        assert_eq!(tool.kernel().active_session_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tool_does_not_reject_languages_resolving_only_on_the_injected_path() {
        let directory = tempdir().unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        write_interpreter_stub(&bin.join("python3"), 0o755);
        let path_value = std::env::join_paths([bin.as_os_str().to_owned()]).unwrap();
        let tool = tool_with_interpreter_path(&directory, Some(path_value.as_os_str()));

        // Python is advertised by the schema and accepted by the tool gate
        // on the injected path, so the shared kernel must not reject it as
        // unavailable; past the gate, spawn resolution uses the rebuilt
        // child environment and may still fail with an Io error.
        let schema = tool.parameters_schema();
        let languages: Vec<&str> = schema["properties"]["language"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_str)
            .map(Option::unwrap)
            .collect();
        assert!(languages.contains(&"python"), "{languages:?}");
        if let Err(HermesError::Validation(message)) = tool
            .run(&json!({"language": "python", "code": "print('ok')"}))
            .await
        {
            panic!("kernel gated on the ambient PATH instead of the injected one: {message}");
        }
    }

    #[tokio::test]
    async fn tool_runs_snippet_and_returns_structured_metadata() {
        if !CodeLanguage::Bash.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        let result = tool
            .run(&json!({
                "language": "bash",
                "code": "arr=(a b); printf 'tool-%s' \"${arr[1]}\"",
                "timeout_secs": 10
            }))
            .await
            .unwrap();
        assert!(!result.is_error);
        assert!(result.output.contains("tool-b"));
        assert_eq!(result.metadata["exit_code"], 0);
        assert_eq!(result.metadata["language"], "bash");
        assert_eq!(result.metadata["truncated"], false);
        assert!(result.metadata["duration_ms"].as_u64().is_some());
    }

    #[tokio::test]
    async fn tool_rejects_invalid_arguments() {
        let directory = tempdir().unwrap();
        let tool = tool(&directory);

        for args in [
            json!({}),
            json!({"code": "echo hi"}),
            json!({"language": "fortran", "code": "x"}),
            json!({"language": 7, "code": "x"}),
            json!({"language": "sh"}),
            json!({"language": "sh", "code": "   "}),
            json!({"language": "sh", "code": "true", "timeout_secs": 0}),
            json!({"language": "sh", "code": "true", "timeout_secs": "fast"}),
            json!({"language": "sh", "code": "true", "stdin": 42}),
        ] {
            let error = tool.run(&args).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{args}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn tool_enforces_kernel_code_size_limit() {
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            max_code_bytes: 64,
            ..KernelLimits::default()
        };
        let tool = tool_with_limits(&directory, limits);
        let error = tool
            .run(&json!({
                "language": "sh",
                "code": "a".repeat(65)
            }))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error:?}");
    }

    #[tokio::test]
    async fn tool_passes_stdin_and_reports_failures() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let tool = tool(&directory);

        let result = tool
            .run(&json!({
                "language": "sh",
                "code": "cat",
                "stdin": "payload-from-stdin"
            }))
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.output, "payload-from-stdin");

        let result = tool
            .run(&json!({
                "language": "sh",
                "code": "printf 'nope' >&2; exit 3"
            }))
            .await
            .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["exit_code"], 3);
        assert!(result.output.contains("nope"));
        assert!(result.output.contains("[stderr]"));
    }

    #[tokio::test]
    async fn tool_redacts_secret_shapes_from_captured_output() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        let result = tool
            .run(&json!({
                "language": "sh",
                "code": "printf 'token=supersecrettoolvalue'"
            }))
            .await
            .unwrap();
        assert!(result.output.contains("token=[REDACTED]"));
        assert!(!result.output.contains("supersecrettoolvalue"));
    }

    #[tokio::test]
    async fn tool_redacts_custom_session_secret_values() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("CUSTOM_SESSION_CREDENTIAL", "opaque-session-value-918273")
            .unwrap();
        let result = tool
            .run_with_secrets(
                &json!({
                    "language": "sh",
                    "code": "printf 'stdout=opaque-session-value-918273'; printf 'stderr=opaque-session-value-918273' >&2"
                }),
                Some(&secrets),
            )
            .await
            .unwrap();
        assert!(result.output.contains("stdout=[REDACTED]"));
        assert!(result.output.contains("stderr=[REDACTED]"));
        assert!(!result.output.contains("opaque-session-value-918273"));
    }

    #[tokio::test]
    async fn tool_honors_timeout_override() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let tool = tool(&directory);
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tool.run(&json!({
                "language": "sh",
                "code": "sleep 20",
                "timeout_secs": 1
            })),
        )
        .await
        .expect("tool timeout test hung")
        .unwrap();
        assert!(result.is_error);
        assert_eq!(result.metadata["exit_code"], -1);
        assert!(result.output.contains("timed out"));
    }

    #[tokio::test]
    async fn tool_renders_truncation_markers() {
        if !CodeLanguage::Sh.is_available() {
            return;
        }
        let directory = tempdir().unwrap();
        let limits = KernelLimits {
            max_output_bytes: 16,
            ..KernelLimits::default()
        };
        let tool = tool_with_limits(&directory, limits);
        let result = tool
            .run(&json!({
                "language": "sh",
                "code": "printf 'HEAD-abcdefghijklmnopqrstuvwxyz-TAIL'"
            }))
            .await
            .unwrap();
        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output.contains("truncated"));
        assert!(result.output.contains("HEAD"));
    }

    #[test]
    fn tool_rejects_oversized_stdin() {
        let ok = CodeExecutionTool::parse_args(&json!({
            "language": "sh",
            "code": "cat",
            "stdin": "x".repeat(MAX_STDIN_BYTES),
        }));
        assert!(ok.is_ok());

        let error = CodeExecutionTool::parse_args(&json!({
            "language": "sh",
            "code": "cat",
            "stdin": "x".repeat(MAX_STDIN_BYTES + 1),
        }))
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("stdin"), "{error}");
    }
}
