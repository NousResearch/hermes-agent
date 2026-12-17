//! Fail-closed read-only planning policy for agent tool calls.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use hermes_core::{HermesError, HermesResult, SessionId, ToolCall};

use crate::interceptor::ToolInterceptor;

/// System-prompt guidance for an agent operating in read-only plan mode.
pub const PLAN_MODE_SYSTEM_NOTE: &str = "Read-only plan mode is active. Inspect the workspace and research the problem, then produce a concrete implementation plan. Do not create, modify, or delete files; do not execute commands or code; do not change session, memory, skill, or task state; and do not invoke unknown or external tools.";

/// Configuration for read-only planning.
#[derive(Debug, Clone)]
pub struct PlanMode {
    /// Whether read-only tool restrictions are active.
    pub enabled: bool,
    /// Maximum allowed tool calls while active, clamped to `1..=256` by the interceptor.
    pub max_tool_calls: usize,
    /// Exact names of strictly read-only built-in tools permitted while active.
    pub allowed_read_only_tools: BTreeSet<String>,
}

impl Default for PlanMode {
    fn default() -> Self {
        let allowed_read_only_tools = [
            "read_file",
            "search_files",
            "web_search",
            "web_fetch",
            "session_search",
            "skill_view",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        Self {
            enabled: false,
            max_tool_calls: 32,
            allowed_read_only_tools,
        }
    }
}

/// Tool interceptor that denies every call outside the read-only allowlist.
#[derive(Debug)]
pub struct PlanModeInterceptor {
    mode: PlanMode,
    tool_calls: AtomicUsize,
}

impl PlanModeInterceptor {
    /// Create an interceptor, clamping its call limit to `1..=256`.
    #[must_use]
    pub fn new(mut mode: PlanMode) -> Self {
        mode.max_tool_calls = mode.max_tool_calls.clamp(1, 256);
        Self {
            mode,
            tool_calls: AtomicUsize::new(0),
        }
    }

    /// Borrow the effective planning configuration.
    #[must_use]
    pub const fn mode(&self) -> &PlanMode {
        &self.mode
    }

    /// Return the number of allowlisted calls admitted while planning was enabled.
    #[must_use]
    pub fn tool_calls(&self) -> usize {
        self.tool_calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl ToolInterceptor for PlanModeInterceptor {
    async fn before_tool_call(&self, call: &ToolCall, _session_id: &SessionId) -> HermesResult<()> {
        if !self.mode.enabled {
            return Ok(());
        }
        // Screen upstream aliases under their canonical builtin name so the
        // read-only allowlist is neither bypassed (`patch` -> `patch_file`)
        // nor widened (the alias itself is never added to the allowlist).
        let canonical = hermes_tools::canonical_tool_name(&call.name);
        if !self.mode.allowed_read_only_tools.contains(canonical) {
            return Err(HermesError::Security(
                "tool is blocked in read-only plan mode".to_owned(),
            ));
        }
        if self
            .tool_calls
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                (count < self.mode.max_tool_calls).then_some(count + 1)
            })
            .is_err()
        {
            return Err(HermesError::Security(
                "tool is blocked in read-only plan mode".to_owned(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn call(name: &str) -> ToolCall {
        ToolCall {
            id: "plan-call".to_owned(),
            name: name.to_owned(),
            arguments: json!({}),
        }
    }

    fn enabled_interceptor() -> PlanModeInterceptor {
        PlanModeInterceptor::new(PlanMode {
            enabled: true,
            ..PlanMode::default()
        })
    }

    #[tokio::test]
    async fn disabled_mode_allows_every_tool_without_counting_calls() {
        let interceptor = PlanModeInterceptor::new(PlanMode::default());
        let session_id = SessionId::generate();
        interceptor
            .before_tool_call(&call("write_file"), &session_id)
            .await
            .unwrap();
        interceptor
            .before_tool_call(&call("mcp__unknown"), &session_id)
            .await
            .unwrap();
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn enabled_mode_allows_only_strictly_read_only_builtins() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        for name in [
            "read_file",
            "search_files",
            "web_search",
            "web_fetch",
            "session_search",
            "skill_view",
        ] {
            interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap();
        }
        assert!(!interceptor.mode.allowed_read_only_tools.contains("memory"));
        assert!(!interceptor.mode.allowed_read_only_tools.contains("todo"));
        assert!(!interceptor.mode.allowed_read_only_tools.contains("skills"));
    }

    #[tokio::test]
    async fn enabled_mode_fails_closed_for_mutating_and_unknown_tools() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        for name in [
            "write_file",
            "patch_file",
            "terminal",
            "code_execution",
            "delegate_task",
            "memory",
            "todo",
            "skills",
            "mcp__read_file",
        ] {
            let error = interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message)
                        if message == "tool is blocked in read-only plan mode"
                ),
                "tool={name}"
            );
        }
        assert_eq!(interceptor.tool_calls(), 0);
    }

    #[tokio::test]
    async fn enabled_mode_evaluates_upstream_aliases_by_canonical_name() {
        let interceptor = enabled_interceptor();
        let session_id = SessionId::generate();
        // `web_extract` is read-only through its canonical `web_fetch` target,
        // and the allowlist itself is never expanded with alias names.
        interceptor
            .before_tool_call(&call("web_extract"), &session_id)
            .await
            .unwrap();
        assert!(
            !interceptor
                .mode
                .allowed_read_only_tools
                .contains("web_extract")
        );
        assert!(
            interceptor
                .mode
                .allowed_read_only_tools
                .contains("web_fetch")
        );
        for name in [
            "patch",
            "execute_code",
            "skill_manage",
            "skills_list",
            "cronjob_manage",
            "todo_list",
            "image_generate",
            "video_generate",
            "text_to_speech",
        ] {
            let error = interceptor
                .before_tool_call(&call(name), &session_id)
                .await
                .unwrap_err();
            assert!(
                matches!(
                    error,
                    HermesError::Security(message)
                        if message == "tool is blocked in read-only plan mode"
                ),
                "tool={name}"
            );
        }
        assert_eq!(interceptor.tool_calls(), 1);
    }

    #[tokio::test]
    async fn allowed_call_limit_rejects_the_next_call() {
        let interceptor = PlanModeInterceptor::new(PlanMode {
            enabled: true,
            max_tool_calls: 2,
            ..PlanMode::default()
        });
        let session_id = SessionId::generate();
        for _ in 0..2 {
            interceptor
                .before_tool_call(&call("read_file"), &session_id)
                .await
                .unwrap();
        }
        let error = interceptor
            .before_tool_call(&call("read_file"), &session_id)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert_eq!(interceptor.tool_calls(), 2);
    }

    #[test]
    fn call_limit_is_clamped_to_a_finite_range() {
        let minimum = PlanModeInterceptor::new(PlanMode {
            max_tool_calls: 0,
            ..PlanMode::default()
        });
        let maximum = PlanModeInterceptor::new(PlanMode {
            max_tool_calls: usize::MAX,
            ..PlanMode::default()
        });
        assert_eq!(minimum.mode.max_tool_calls, 1);
        assert_eq!(maximum.mode.max_tool_calls, 256);
    }
}
