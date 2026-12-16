//! Deterministic registry, toolset filtering, and guarded tool execution.
//!
//! [`ToolRegistry`] stores tools by their stable names, exposes definitions in
//! sorted order for prompt-stable model calls, and applies the session approval
//! policy and secret redaction around every invocation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_core::{HermesResult, SecretScope, ToolsetsConfig};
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

    /// Execute a registered tool after approval screening and with redaction
    /// applied to both [`ToolResult::output`] and [`ToolResult::metadata`].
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
        let secrets = Some(ctx.secrets.as_ref());
        result.output = Redactor::redact_text(&result.output, secrets);
        redact_json_value(&mut result.metadata, secrets);
        Ok(result)
    }
}

/// Iteratively redact every string leaf and object key inside `root` without
/// risking stack overflow on deeply nested JSON values.
fn redact_json_value(root: &mut serde_json::Value, secrets: Option<&SecretScope>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            serde_json::Value::String(text) => {
                *text = Redactor::redact_text(text, secrets);
            }
            serde_json::Value::Array(items) => {
                for item in items.iter_mut() {
                    stack.push(item);
                }
            }
            serde_json::Value::Object(map) => {
                let original = std::mem::take(map);
                let mut redacted = serde_json::Map::with_capacity(original.len());
                for (key, mut value) in original {
                    if is_sensitive_json_key(&key)
                        && let serde_json::Value::String(ref mut text) = value
                        && !text.is_empty()
                    {
                        "[REDACTED]".clone_into(text);
                    }
                    redacted.insert(Redactor::redact_text(&key, secrets), value);
                }
                *map = redacted;
                for value in map.values_mut() {
                    stack.push(value);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
}

/// Match JSON object keys carrying generic credential assignments aligned with
/// `hermes_security::redact::ASSIGNMENT_KEYWORDS` while preserving counters
/// such as `token_count` and `max_tokens`.
fn is_sensitive_json_key(key: &str) -> bool {
    const KEYWORDS: &[&str] = &["password", "secret", "token", "api_key", "api-key"];
    let trimmed = key.trim();
    let lower = trimmed.to_ascii_lowercase();
    KEYWORDS.iter().any(|keyword| {
        lower.strip_suffix(keyword).is_some_and(|prefix| {
            if prefix.is_empty() {
                return true;
            }
            let Some(prev) = prefix.chars().next_back() else {
                return true;
            };
            if !prev.is_alphanumeric() {
                return true;
            }
            trimmed
                .get(prefix.len()..)
                .and_then(|tail| tail.chars().next())
                .is_some_and(|first| prev.is_ascii_lowercase() && first.is_ascii_uppercase())
        })
    })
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
