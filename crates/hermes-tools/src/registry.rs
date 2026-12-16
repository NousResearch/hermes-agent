//! Deterministic registry, toolset filtering, and guarded tool execution.
//!
//! [`ToolRegistry`] stores tools by their stable names, exposes definitions in
//! sorted order for prompt-stable model calls, and applies the session approval
//! policy and secret redaction around every invocation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_core::{HermesResult, ToolsetsConfig};
use hermes_security::{ApprovalDecision, Redactor};

use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// A name-indexed collection of object-safe tools.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert or replace `tool`, keyed by its stable name.
    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        self.tools.insert(tool.name().to_owned(), tool);
    }

    /// Insert `tool` only when its stable name is not already registered.
    ///
    /// Returns `true` when inserted. Existing entries are never overwritten.
    pub fn try_register(&mut self, tool: Arc<dyn Tool>) -> bool {
        if self.tools.contains_key(tool.name()) {
            return false;
        }
        self.tools.insert(tool.name().to_owned(), tool);
        true
    }

    /// Return the tool registered under `name`, if any.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// List registered tool names in deterministic sorted order.
    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Return the number of registered tools.
    pub fn len(&self) -> usize {
        self.tools.len()
    }

    /// Return `true` when no tools are registered.
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Clone the registry while retaining only toolsets enabled by `cfg`.
    ///
    /// A tool is removed when its toolset appears in `disabled`. When `enabled`
    /// is non-empty, the toolset must also appear there. The `filesystem`
    /// toolset accepts the legacy `file` and `fs` aliases used by profile
    /// configuration.
    pub fn filtered(&self, cfg: &ToolsetsConfig) -> Self {
        let mut filtered = Self::new();
        for (name, tool) in &self.tools {
            if toolset_is_enabled(cfg, tool.toolset()) {
                filtered.tools.insert(name.clone(), Arc::clone(tool));
            }
        }
        filtered
    }

    /// Return `(name, description, parameters)` tuples in sorted name order.
    pub fn definitions(&self) -> Vec<(String, String, serde_json::Value)> {
        self.tools
            .values()
            .map(|tool| {
                (
                    tool.name().to_owned(),
                    tool.description().to_owned(),
                    tool.parameters_schema(),
                )
            })
            .collect()
    }

    /// Execute a registered tool after approval screening and with output
    /// redaction applied.
    ///
    /// An [`ApprovalDecision::Deny`] short-circuits with [`ToolError::Denied`].
    /// [`ApprovalDecision::RequireApproval`] is left for the interactive caller
    /// to resolve before invoking the registry; the registry itself has no
    /// prompt channel and therefore proceeds only for non-denied decisions.
    pub async fn execute(
        &self,
        name: &str,
        args: serde_json::Value,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        let tool = self
            .get(name)
            .ok_or_else(|| ToolError::UnknownTool(name.to_owned()))?;

        if let ApprovalDecision::Deny { reason, risk } = ctx.approval.evaluate_tool(name, &args) {
            tracing::warn!(
                tool = name,
                ?risk,
                reason = %reason,
                "tool execution denied by approval policy"
            );
            return Err(ToolError::Denied(format!(
                "tool '{name}' denied at {risk:?} risk: {reason}"
            ))
            .into());
        }

        let mut result = tool.execute(args, ctx).await?;
        result.output = Redactor::redact_text(&result.output, Some(ctx.secrets.as_ref()));
        Ok(result)
    }
}

/// Return `true` when `actual` is enabled and not disabled by `cfg`.
fn toolset_is_enabled(cfg: &ToolsetsConfig, actual: &str) -> bool {
    if cfg
        .disabled
        .iter()
        .any(|configured| toolset_matches(configured, actual))
    {
        return false;
    }
    cfg.enabled.is_empty()
        || cfg
            .enabled
            .iter()
            .any(|configured| toolset_matches(configured, actual))
}

/// Match a configured toolset name against an actual toolset, including legacy
/// aliases for the filesystem toolset.
fn toolset_matches(configured: &str, actual: &str) -> bool {
    configured.eq_ignore_ascii_case(actual)
        || (actual.eq_ignore_ascii_case("filesystem")
            && (configured.eq_ignore_ascii_case("file") || configured.eq_ignore_ascii_case("fs")))
}
