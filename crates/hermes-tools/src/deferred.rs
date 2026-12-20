//! Deferred tool discovery and invocation for large tool catalogs.
//!
//! Instead of loading every tool definition into the model context, a caller
//! keeps the full [`ToolRegistry`] inside a [`DeferredToolCatalog`] and exposes
//! only two lightweight meta-tools: [`ToolSearchTool`] discovers matching tools
//! by relevance while [`ToolCallTool`] invokes one deferred tool by name.
//!
//! [`ToolCallTool`] is fail-closed: it refuses recursive calls into the
//! meta-tools themselves (ASCII case-insensitively), refuses MCP tools unless
//! both its own policy [`ApprovalEngine`] and `ctx.approval` are in `Yolo` mode
//! so per-call interactive approval is preserved, and proceeds only when **both**
//! engines return [`ApprovalDecision::Allow`] before delegating to
//! [`ToolRegistry::execute`], which re-screens the call and redacts secrets.
//!
//! Callers constructing [`ToolCallTool`] **must** pass the real session policy
//! [`ApprovalEngine`] (never a pre-approved `Yolo` engine), because
//! `AIAgent::run_registered_tool` passes `self.yolo_approval` in `ctx.approval`
//! once the outer tool call has cleared agent-level screening. Any follow-up
//! that wires [`ToolCallTool`] into `AIAgent`'s default registry must also add
//! `"tool_call"` to `tool_name_requires_per_call_approval`,
//! `downgrade_to_oneshot`, and `is_mutating_tool` (or unwrap it in
//! `execute_with_approval` so interactive approval, interceptors, and
//! checkpoints inspect the inner tool).

#![forbid(unsafe_code)]

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use hermes_core::{ApprovalMode, HermesResult};
use hermes_security::{ApprovalDecision, ApprovalEngine};

use crate::bounded_compact_json;
use crate::registry::{ToolRegistry, canonical_tool_name};
use crate::trait_def::{Tool, ToolContext, ToolError, ToolResult};

/// Stable name of the deferred tool search meta-tool.
pub const TOOL_SEARCH_NAME: &str = "tool_search";
/// Stable name of the deferred tool invocation meta-tool.
pub const TOOL_CALL_NAME: &str = "tool_call";
/// Result count returned by `tool_search` when the model omits `limit`.
pub const DEFAULT_TOOL_SEARCH_LIMIT: usize = 10;
/// Upper bound on the number of summaries one `tool_search` call may return.
pub const MAX_TOOL_SEARCH_LIMIT: usize = 50;
/// Maximum UTF-8 byte length of a `tool_search` query before trimming.
pub const MAX_TOOL_SEARCH_QUERY_BYTES: usize = 256;
/// Maximum serialized byte size of the entire `tool_search` JSON envelope
/// (including [`TOOL_SEARCH_ENVELOPE_SLACK_BYTES`] reserved inside this cap).
pub const MAX_TOOL_SEARCH_OUTPUT_BYTES: usize = 64 * 1024;
/// Maximum UTF-8 byte length of a tool name accepted by `tool_call`.
pub const MAX_DEFERRED_TOOL_NAME_BYTES: usize = 128;

/// Maximum UTF-8 byte length of a `tool_search` toolset filter.
const MAX_TOOL_SEARCH_TOOLSET_BYTES: usize = 64;
/// Number of whitespace-separated query tokens considered for relevance.
const MAX_SEARCH_QUERY_TOKENS: usize = 8;
/// Envelope overhead (`tools`, `count`, `total_deferred`, `truncated`) reserved
/// *inside* [`MAX_TOOL_SEARCH_OUTPUT_BYTES`].
const TOOL_SEARCH_ENVELOPE_SLACK_BYTES: usize = 256;
/// Maximum serialized byte size of the `tools` array returned by
/// [`DeferredToolCatalog::search`] so the complete envelope fits within
/// [`MAX_TOOL_SEARCH_OUTPUT_BYTES`].
const MAX_TOOL_SEARCH_ARRAY_BYTES: usize =
    MAX_TOOL_SEARCH_OUTPUT_BYTES - TOOL_SEARCH_ENVELOPE_SLACK_BYTES;

/// One deferred tool as returned by [`DeferredToolCatalog::search`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeferredToolSummary {
    /// Stable registered name to pass to [`ToolCallTool`] as `name`.
    pub name: String,
    /// Logical toolset the tool belongs to (for example `core` or `mcp`).
    pub toolset: String,
    /// Concise description shown in tool definitions.
    pub description: String,
    /// JSON Schema describing the arguments the tool accepts.
    pub parameters: serde_json::Value,
}

/// A shared [`ToolRegistry`] exposed through the deferred meta-tools.
///
/// The catalog is cheap to clone and shares one registry, so callers can hand
/// the same deferred tool set to both [`ToolSearchTool`] and [`ToolCallTool`].
#[derive(Clone, Default)]
pub struct DeferredToolCatalog {
    registry: Arc<ToolRegistry>,
}

impl DeferredToolCatalog {
    /// Construct a catalog backed by `registry`.
    #[must_use]
    pub fn new(registry: Arc<ToolRegistry>) -> Self {
        Self { registry }
    }

    /// Number of tools in the backing registry, including the meta-tools
    /// themselves when they are registered.
    #[must_use]
    pub fn len(&self) -> usize {
        self.registry.len()
    }

    /// Return `true` when the backing registry holds no tools.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.registry.is_empty()
    }

    /// Backing registry shared with the meta-tools.
    #[must_use]
    pub fn registry(&self) -> &Arc<ToolRegistry> {
        &self.registry
    }

    /// Search deferred tools by relevance and return up to `limit` summaries.
    ///
    /// A `limit` of zero returns no results; any other limit is clamped to
    /// `1..=MAX_TOOL_SEARCH_LIMIT`. When `toolset` is `Some` and non-blank only
    /// tools in that toolset (ASCII case-insensitive) are considered. When
    /// `query` is `Some` and non-blank, tools are kept when they score against
    /// the query (name: 3 exact / 2 prefix / 1 substring; toolset and
    /// description: 1 each) or when every whitespace-separated query token
    /// matches one of the three fields; each matching token adds one point.
    /// Results are sorted by descending score, then ascending name, and the
    /// `tool_search`/`tool_call` meta-tools are never returned. Trailing
    /// entries are dropped when the serialized `tools` array would exceed
    /// `MAX_TOOL_SEARCH_OUTPUT_BYTES - TOOL_SEARCH_ENVELOPE_SLACK_BYTES`, so
    /// the complete `tool_search` envelope always serializes to valid JSON
    /// within [`MAX_TOOL_SEARCH_OUTPUT_BYTES`].
    #[must_use]
    pub fn search(
        &self,
        query: Option<&str>,
        toolset: Option<&str>,
        limit: usize,
    ) -> Vec<DeferredToolSummary> {
        self.search_with_truncation(query, toolset, limit).0
    }

    /// Number of tools discoverable through `tool_search`, excluding the
    /// deferred meta-tools themselves.
    fn deferred_tool_count(&self) -> usize {
        self.registry
            .names()
            .iter()
            .filter(|name| !is_deferred_meta_tool_name(name))
            .count()
    }

    /// Run [`DeferredToolCatalog::search`] and also report whether matching
    /// tools exist beyond the returned entries.
    fn search_with_truncation(
        &self,
        query: Option<&str>,
        toolset: Option<&str>,
        limit: usize,
    ) -> (Vec<DeferredToolSummary>, bool) {
        if limit == 0 {
            return (Vec::new(), self.has_matching_tool(query, toolset));
        }
        let matched = self.matching_summaries(query, toolset);
        let total_matched = matched.len();
        let limit = limit.min(MAX_TOOL_SEARCH_LIMIT);
        let selected = enforce_output_budget(matched.into_iter().take(limit).collect());
        let truncated = total_matched > selected.len();
        (selected, truncated)
    }

    /// Return `true` when at least one non-meta tool matches `query` and
    /// `toolset`, without building schemas, summaries, or sorting.
    fn has_matching_tool(&self, query: Option<&str>, toolset: Option<&str>) -> bool {
        let query = query.map(str::trim).filter(|value| !value.is_empty());
        let toolset = toolset.map(str::trim).filter(|value| !value.is_empty());
        if query.is_none() && toolset.is_none() {
            return self.deferred_tool_count() > 0;
        }
        for name in self.registry.names() {
            if is_deferred_meta_tool_name(&name) {
                continue;
            }
            let Some(tool) = self.registry.get(&name) else {
                continue;
            };
            if let Some(toolset) = toolset
                && !tool.toolset().eq_ignore_ascii_case(toolset)
            {
                continue;
            }
            let matches_query = match query {
                None => true,
                Some(query) => {
                    search_relevance(tool.name(), tool.toolset(), tool.description(), query)
                        .is_some()
                }
            };
            if matches_query {
                return true;
            }
        }
        false
    }

    /// Filter, score, and sort the deferred tools without applying any limit.
    fn matching_summaries(
        &self,
        query: Option<&str>,
        toolset: Option<&str>,
    ) -> Vec<DeferredToolSummary> {
        let query = query.map(str::trim).filter(|value| !value.is_empty());
        let toolset = toolset.map(str::trim).filter(|value| !value.is_empty());
        let mut scored: Vec<(usize, DeferredToolSummary)> = Vec::new();
        for name in self.registry.names() {
            if is_deferred_meta_tool_name(&name) {
                continue;
            }
            let Some(tool) = self.registry.get(&name) else {
                continue;
            };
            if let Some(toolset) = toolset
                && !tool.toolset().eq_ignore_ascii_case(toolset)
            {
                continue;
            }
            let relevance = match query {
                None => Some(0),
                Some(query) => {
                    search_relevance(tool.name(), tool.toolset(), tool.description(), query)
                }
            };
            if let Some(score) = relevance {
                scored.push((
                    score,
                    DeferredToolSummary {
                        name: tool.name().to_owned(),
                        toolset: tool.toolset().to_owned(),
                        description: tool.description().to_owned(),
                        parameters: tool.parameters_schema(),
                    },
                ));
            }
        }
        scored.sort_by(|left, right| {
            right
                .0
                .cmp(&left.0)
                .then_with(|| left.1.name.cmp(&right.1.name))
        });
        scored.into_iter().map(|(_, summary)| summary).collect()
    }
}

/// Meta-tool that searches the deferred catalog for matching tools.
pub struct ToolSearchTool {
    catalog: Arc<DeferredToolCatalog>,
}

impl ToolSearchTool {
    /// Construct a `tool_search` meta-tool over `catalog`.
    #[must_use]
    pub fn new(catalog: Arc<DeferredToolCatalog>) -> Self {
        Self { catalog }
    }
}

#[async_trait::async_trait]
impl Tool for ToolSearchTool {
    fn name(&self) -> &str {
        TOOL_SEARCH_NAME
    }

    fn description(&self) -> &str {
        "Search deferred tools by keyword, toolset, or description and return \
        summaries with parameter schemas for tool_call."
    }

    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": MAX_TOOL_SEARCH_QUERY_BYTES},
                "toolset": {"type": "string", "maxLength": MAX_TOOL_SEARCH_TOOLSET_BYTES},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_TOOL_SEARCH_LIMIT}
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        let request = parse_tool_search_args(&args)?;
        let (results, truncated) = self.catalog.search_with_truncation(
            request.query.as_deref(),
            request.toolset.as_deref(),
            request.limit,
        );
        let count = results.len();
        let total_deferred = self.catalog.deferred_tool_count();
        let envelope = json!({
            "tools": results,
            "count": count,
            "total_deferred": total_deferred,
            "truncated": truncated,
        });
        let output = bounded_compact_json(
            &envelope,
            MAX_TOOL_SEARCH_OUTPUT_BYTES,
            "tool_search result",
        )?;
        Ok(ToolResult {
            output,
            is_error: false,
            metadata: json!({
                "count": count,
                "total_deferred": total_deferred,
                "truncated": truncated,
            }),
        })
    }
}

/// Meta-tool that invokes one deferred tool discovered through
/// [`ToolSearchTool`].
///
/// Callers **must** pass the real session policy [`ApprovalEngine`] (not a
/// pre-approved `Yolo` engine), because `AIAgent::run_registered_tool` supplies
/// `self.yolo_approval` in `ctx.approval`. Both `self.approval` and
/// `ctx.approval` must evaluate to [`ApprovalDecision::Allow`] (and both must
/// be in `ApprovalMode::Yolo` for MCP tools) before the inner tool runs.
///
/// Wiring [`ToolCallTool`] into `AIAgent`'s default registry also requires
/// adding `"tool_call"` to `tool_name_requires_per_call_approval`,
/// `downgrade_to_oneshot`, and `is_mutating_tool` (or unwrapping it in
/// `execute_with_approval` so interactive approval, interceptors, and
/// checkpoints inspect the inner tool).
pub struct ToolCallTool {
    catalog: Arc<DeferredToolCatalog>,
    approval: ApprovalEngine,
}

impl ToolCallTool {
    /// Construct a `tool_call` meta-tool over `catalog` gated by the caller's
    /// real session policy `approval` engine.
    #[must_use]
    pub fn new(catalog: Arc<DeferredToolCatalog>, approval: ApprovalEngine) -> Self {
        Self { catalog, approval }
    }
}

#[async_trait::async_trait]
impl Tool for ToolCallTool {
    fn name(&self) -> &str {
        TOOL_CALL_NAME
    }

    fn description(&self) -> &str {
        "Invoke one deferred tool by name with a JSON arguments object after \
        the approval policy explicitly allows the call."
    }

    fn toolset(&self) -> &str {
        "core"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "required": ["name"],
            "properties": {
                "name": {"type": "string", "maxLength": MAX_DEFERRED_TOOL_NAME_BYTES},
                "arguments": {"type": "object"}
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let (name, arguments) = parse_tool_call_args(&args)?;
        let policy_name = self.catalog.registry().policy_name(&name);
        if is_deferred_meta_tool_name(&name) || is_deferred_meta_tool_name(policy_name) {
            return Err(ToolError::InvalidArguments(
                "tool_call cannot recursively invoke deferred-tool meta-tools".to_owned(),
            )
            .into());
        }
        let Some(tool) = self.catalog.registry().get(&name) else {
            return Err(ToolError::UnknownTool(name).into());
        };
        let is_mcp = tool.toolset().eq_ignore_ascii_case("mcp")
            || name.starts_with("mcp__")
            || tool.name().starts_with("mcp__")
            || policy_name.starts_with("mcp__");
        if is_mcp
            && (self.approval.mode() != ApprovalMode::Yolo
                || ctx.approval.mode() != ApprovalMode::Yolo)
        {
            return Err(ToolError::Denied(
                "MCP tools must be invoked directly for interactive approval".to_owned(),
            )
            .into());
        }
        ensure_allowed(&self.approval, policy_name, &arguments)?;
        ensure_allowed(&ctx.approval, policy_name, &arguments)?;
        self.catalog.registry().execute(&name, arguments, ctx).await
    }
}

/// Fail closed unless `engine` explicitly returns [`ApprovalDecision::Allow`].
fn ensure_allowed(
    engine: &ApprovalEngine,
    policy_name: &str,
    arguments: &Value,
) -> HermesResult<()> {
    match engine.evaluate_tool(policy_name, arguments) {
        ApprovalDecision::Allow => Ok(()),
        ApprovalDecision::RequireApproval { reason, .. } => Err(ToolError::Denied(format!(
            "tool '{policy_name}' requires interactive approval and cannot be invoked through tool_call: {reason}"
        ))
        .into()),
        ApprovalDecision::Deny { reason, risk } => Err(ToolError::Denied(format!(
            "tool '{policy_name}' denied at {risk:?} risk: {reason}"
        ))
        .into()),
    }
}

/// Return `true` when `name` or its canonical alias is one of the deferred
/// meta-tools (ASCII case-insensitive), which must never appear in search
/// results or be invoked through `tool_call`.
fn is_deferred_meta_tool_name(name: &str) -> bool {
    let canonical = canonical_tool_name(name);
    name.eq_ignore_ascii_case(TOOL_SEARCH_NAME)
        || name.eq_ignore_ascii_case(TOOL_CALL_NAME)
        || canonical.eq_ignore_ascii_case(TOOL_SEARCH_NAME)
        || canonical.eq_ignore_ascii_case(TOOL_CALL_NAME)
}

/// Score one deferred tool against `query`, returning `None` when the tool
/// should be dropped from the results.
///
/// ASCII case-insensitive matching awards 3 points for an exact name match,
/// 2 for a name prefix, and 1 for a name, toolset, or description substring.
/// Each of the first [`MAX_SEARCH_QUERY_TOKENS`] whitespace-separated query
/// tokens matching any field adds one point; a tool is kept when its score is
/// positive or every token matches.
fn search_relevance(name: &str, toolset: &str, description: &str, query: &str) -> Option<usize> {
    let query = query.to_ascii_lowercase();
    let name = name.to_ascii_lowercase();
    let toolset = toolset.to_ascii_lowercase();
    let description = description.to_ascii_lowercase();
    let mut score = 0;
    if name == query {
        score += 3;
    } else if name.starts_with(&query) {
        score += 2;
    } else if name.contains(&query) {
        score += 1;
    }
    if toolset.contains(&query) {
        score += 1;
    }
    if description.contains(&query) {
        score += 1;
    }
    let mut every_token_matches = true;
    for token in query.split_whitespace().take(MAX_SEARCH_QUERY_TOKENS) {
        if name.contains(token) || toolset.contains(token) || description.contains(token) {
            score += 1;
        } else {
            every_token_matches = false;
        }
    }
    (score > 0 || every_token_matches).then_some(score)
}

/// Drop trailing summaries so the serialized JSON array stays within
/// [`MAX_TOOL_SEARCH_ARRAY_BYTES`], leaving [`TOOL_SEARCH_ENVELOPE_SLACK_BYTES`]
/// inside [`MAX_TOOL_SEARCH_OUTPUT_BYTES`] for the enclosing envelope.
///
/// Each summary is serialized via [`bounded_compact_json`] capped at the
/// remaining array budget so an oversized single schema stops before full
/// allocation.
fn enforce_output_budget(summaries: Vec<DeferredToolSummary>) -> Vec<DeferredToolSummary> {
    let mut used = 2_usize;
    let mut kept = Vec::with_capacity(summaries.len());
    for summary in summaries {
        let separator = usize::from(!kept.is_empty());
        let entry_budget = MAX_TOOL_SEARCH_ARRAY_BYTES
            .saturating_sub(used)
            .saturating_sub(separator);
        let Ok(encoded) = bounded_compact_json(&summary, entry_budget, "tool_search entry") else {
            break;
        };
        let cost = encoded.len().saturating_add(separator);
        if used.saturating_add(cost) > MAX_TOOL_SEARCH_ARRAY_BYTES {
            break;
        }
        used = used.saturating_add(cost);
        kept.push(summary);
    }
    kept
}

/// Validated arguments for one `tool_search` invocation.
struct ToolSearchRequest {
    query: Option<String>,
    toolset: Option<String>,
    limit: usize,
}

/// Validate `tool_search` arguments: a JSON object accepting only `query`,
/// `toolset`, and `limit`, with bounded control-character-free strings and an
/// integer limit in `1..=MAX_TOOL_SEARCH_LIMIT`.
fn parse_tool_search_args(args: &Value) -> HermesResult<ToolSearchRequest> {
    let object = args.as_object().ok_or_else(|| {
        ToolError::InvalidArguments("tool_search arguments must be a JSON object".to_owned())
    })?;
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "query" | "toolset" | "limit"))
    {
        return Err(ToolError::InvalidArguments(
            "tool_search arguments contain an unknown field".to_owned(),
        )
        .into());
    }
    let query = parse_search_filter("query", object, MAX_TOOL_SEARCH_QUERY_BYTES)?;
    let toolset = parse_search_filter("toolset", object, MAX_TOOL_SEARCH_TOOLSET_BYTES)?;
    let limit = match object.get("limit") {
        None | Some(Value::Null) => DEFAULT_TOOL_SEARCH_LIMIT,
        Some(value) => {
            let raw = value
                .as_u64()
                .filter(|limit| (1..=MAX_TOOL_SEARCH_LIMIT as u64).contains(limit))
                .ok_or_else(|| {
                    ToolError::InvalidArguments(format!(
                        "tool_search 'limit' must be an integer between 1 and {MAX_TOOL_SEARCH_LIMIT}"
                    ))
                })?;
            usize::try_from(raw).map_err(|_| {
                ToolError::InvalidArguments(format!(
                    "tool_search 'limit' must be an integer between 1 and {MAX_TOOL_SEARCH_LIMIT}"
                ))
            })?
        }
    };
    Ok(ToolSearchRequest {
        query,
        toolset,
        limit,
    })
}

/// Read one optional string filter from a `tool_search` argument object,
/// rejecting non-strings, oversized values, and control characters.
///
/// A missing, null, or blank filter is treated as absent.
fn parse_search_filter(
    field: &str,
    object: &serde_json::Map<String, Value>,
    max_bytes: usize,
) -> HermesResult<Option<String>> {
    let raw = match object.get(field) {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value.as_str().ok_or_else(|| {
            ToolError::InvalidArguments(format!("tool_search '{field}' must be a string"))
        })?,
    };
    if raw.len() > max_bytes {
        return Err(ToolError::InvalidArguments(format!(
            "tool_search '{field}' must not exceed {max_bytes} bytes"
        ))
        .into());
    }
    if raw.chars().any(char::is_control) {
        return Err(ToolError::InvalidArguments(format!(
            "tool_search '{field}' must not contain control characters"
        ))
        .into());
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_owned()))
    }
}

/// Validate `tool_call` arguments: a JSON object accepting only `name` and
/// `arguments`, with a required bounded control-character-free tool name and
/// an optional JSON-object `arguments` defaulting to `{}` when omitted or
/// null.
fn parse_tool_call_args(args: &Value) -> HermesResult<(String, Value)> {
    let object = args.as_object().ok_or_else(|| {
        ToolError::InvalidArguments("tool_call arguments must be a JSON object".to_owned())
    })?;
    if object
        .keys()
        .any(|key| !matches!(key.as_str(), "name" | "arguments"))
    {
        return Err(ToolError::InvalidArguments(
            "tool_call arguments contain an unknown field".to_owned(),
        )
        .into());
    }
    let raw_name = match object.get("name") {
        Some(value) => value.as_str().ok_or_else(|| {
            ToolError::InvalidArguments("tool_call 'name' must be a string".to_owned())
        })?,
        None => {
            return Err(ToolError::InvalidArguments(
                "tool_call requires a 'name' argument".to_owned(),
            )
            .into());
        }
    };
    validate_deferred_tool_name(raw_name)?;
    let arguments = match object.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(value) => {
            if !value.is_object() {
                return Err(ToolError::InvalidArguments(
                    "tool_call 'arguments' must be a JSON object".to_owned(),
                )
                .into());
            }
            value.clone()
        }
    };
    Ok((raw_name.to_owned(), arguments))
}

/// Validate a `tool_call` tool name: non-empty, at most
/// [`MAX_DEFERRED_TOOL_NAME_BYTES`] bytes, and free of whitespace and control
/// characters.
fn validate_deferred_tool_name(raw: &str) -> HermesResult<()> {
    if raw.trim().is_empty() {
        return Err(
            ToolError::InvalidArguments("tool_call 'name' must not be empty".to_owned()).into(),
        );
    }
    if raw.len() > MAX_DEFERRED_TOOL_NAME_BYTES {
        return Err(ToolError::InvalidArguments(format!(
            "tool_call 'name' must not exceed {MAX_DEFERRED_TOOL_NAME_BYTES} bytes"
        ))
        .into());
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(ToolError::InvalidArguments(
            "tool_call 'name' must not contain whitespace or control characters".to_owned(),
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_core::{ApprovalConfig, HermesError, HermesHome, SecretScope, SessionId};
    use hermes_security::PathPolicy;
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
    use tempfile::TempDir;

    use super::*;

    const TEST_SECRET: &str = "synthetic-deferred-search-secret-7f3a";

    struct ProbeTool {
        tool_name: String,
        toolset: String,
        description: String,
        invocations: AtomicUsize,
    }

    impl ProbeTool {
        fn new(tool_name: &str, toolset: &str, description: &str) -> Arc<Self> {
            Arc::new(Self {
                tool_name: tool_name.to_owned(),
                toolset: toolset.to_owned(),
                description: description.to_owned(),
                invocations: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait::async_trait]
    impl Tool for ProbeTool {
        fn name(&self) -> &str {
            &self.tool_name
        }

        fn description(&self) -> &str {
            &self.description
        }

        fn toolset(&self) -> &str {
            &self.toolset
        }

        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }

        async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
            self.invocations.fetch_add(1, Ordering::SeqCst);
            Ok(ToolResult::ok(format!(
                "{} saw {args} and leaked {TEST_SECRET}",
                self.tool_name
            )))
        }
    }

    fn approval_engine(mode: ApprovalMode) -> ApprovalEngine {
        ApprovalEngine::new(ApprovalConfig {
            mode,
            ..ApprovalConfig::default()
        })
        .unwrap()
    }

    fn context(root: &Path, mode: ApprovalMode) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        let mut secrets = SecretScope::in_memory();
        secrets.set("DEFERRED_TEST_SECRET", TEST_SECRET).unwrap();
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: PathPolicy::new(root).unwrap(),
            approval: approval_engine(mode),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
            session_id: SessionId::generate(),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    fn catalog_with(tools: Vec<Arc<ProbeTool>>) -> Arc<DeferredToolCatalog> {
        let mut registry = ToolRegistry::new();
        for tool in tools {
            registry.register(tool);
        }
        Arc::new(DeferredToolCatalog::new(Arc::new(registry)))
    }

    #[test]
    fn search_ranks_relevance_filters_toolsets_and_excludes_meta_tools() {
        let catalog = catalog_with(vec![
            ProbeTool::new(
                "todo",
                "planning",
                "Add, list, toggle, or clear checklist items",
            ),
            ProbeTool::new(
                "todo_search",
                "planning",
                "Search checklists matching a keyword",
            ),
            ProbeTool::new("cronjob", "cron", "Manage scheduled jobs and timers"),
            ProbeTool::new("memory", "memory", "Store durable agent and user memories"),
            ProbeTool::new(
                "tool_call",
                "core",
                "Meta tool that must never be discoverable",
            ),
            ProbeTool::new(
                "tool_search",
                "core",
                "Meta tool that must never be discoverable",
            ),
        ]);
        assert_eq!(catalog.len(), 6);
        assert!(!catalog.is_empty());
        assert_eq!(catalog.registry().len(), 6);
        assert_eq!(catalog.deferred_tool_count(), 4);

        // No query: every non-meta tool in deterministic name order.
        let unfiltered = catalog.search(None, None, 10);
        let names: Vec<&str> = unfiltered
            .iter()
            .map(|summary| summary.name.as_str())
            .collect();
        assert_eq!(names, ["cronjob", "memory", "todo", "todo_search"]);

        // Exact name outranks a name prefix.
        let ranked = catalog.search(Some("todo"), None, 10);
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].name, "todo");
        assert_eq!(ranked[1].name, "todo_search");
        assert_eq!(ranked[0].toolset, "planning");
        assert_eq!(
            ranked[0].description,
            "Add, list, toggle, or clear checklist items"
        );
        assert_eq!(
            ranked[0].parameters,
            json!({"type": "object", "properties": {}})
        );

        // Multi-word token queries: matching every token outranks partial.
        let token_ranked = catalog.search(Some("checklist items"), None, 10);
        assert_eq!(token_ranked[0].name, "todo");
        assert_eq!(token_ranked[1].name, "todo_search");

        // Toolset filter is ASCII case-insensitive.
        for toolset in ["cron", "CRON"] {
            let filtered = catalog.search(None, Some(toolset), 10);
            assert_eq!(filtered.len(), 1, "toolset={toolset}");
            assert_eq!(filtered[0].name, "cronjob");
        }

        // Limit truncation, clamping, and the zero special case.
        let first_two = catalog.search(None, None, 2);
        let limited: Vec<&str> = first_two
            .iter()
            .map(|summary| summary.name.as_str())
            .collect();
        assert_eq!(limited, ["cronjob", "memory"]);
        assert_eq!(catalog.search(None, None, 500).len(), 4);
        assert!(catalog.search(None, None, 0).is_empty());

        // An empty catalog returns no results.
        let empty = DeferredToolCatalog::new(Arc::new(ToolRegistry::new()));
        assert!(empty.is_empty());
        assert!(empty.search(None, None, 10).is_empty());
    }

    #[test]
    fn search_truncates_to_output_budget_and_keeps_valid_json() {
        let mut tools = Vec::new();
        for idx in 0..60 {
            tools.push(ProbeTool::new(
                &format!("big_tool_{idx:02}"),
                "bulk",
                &"x".repeat(2048),
            ));
        }
        let catalog = catalog_with(tools);
        let results = catalog.search(None, None, 50);
        assert!(!results.is_empty());
        assert!(
            results.len() < 50,
            "byte budget did not truncate: {}",
            results.len()
        );
        let encoded = serde_json::to_vec(&results).unwrap();
        assert!(encoded.len() <= MAX_TOOL_SEARCH_OUTPUT_BYTES);
        assert_eq!(results[0].name, "big_tool_00");
        assert_eq!(catalog.search(None, None, 50).len(), results.len());

        // A single summary larger than the whole budget yields an empty,
        // still-valid JSON array.
        let huge = catalog_with(vec![ProbeTool::new(
            "huge_tool",
            "bulk",
            &"y".repeat(MAX_TOOL_SEARCH_OUTPUT_BYTES + 1024),
        )]);
        assert!(huge.search(None, None, 10).is_empty());
    }

    #[tokio::test]
    async fn tool_search_validates_arguments_and_reports_counts() {
        let catalog = catalog_with(vec![
            ProbeTool::new("todo", "planning", "Checklist items"),
            ProbeTool::new("memory", "memory", "Store durable agent memories"),
        ]);
        let tool = ToolSearchTool::new(catalog);
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path(), ApprovalMode::Yolo);

        let long_query = "q".repeat(MAX_TOOL_SEARCH_QUERY_BYTES + 1);
        let long_toolset = "t".repeat(MAX_TOOL_SEARCH_TOOLSET_BYTES + 1);
        for bad in [
            json!("not-an-object"),
            json!([1, 2]),
            json!({"unknown": true}),
            json!({"query": 5}),
            json!({"query": long_query}),
            json!({"query": "bad\nquery"}),
            json!({"toolset": 5}),
            json!({"toolset": long_toolset}),
            json!({"toolset": "cron\n"}),
            json!({"limit": 0}),
            json!({"limit": MAX_TOOL_SEARCH_LIMIT + 1}),
            json!({"limit": 1.5}),
            json!({"limit": "5"}),
            json!({"limit": true}),
            json!({"limit": -1}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{bad}: {error}");
        }

        let result = tool
            .execute(json!({"query": "checklist", "limit": 5}), &ctx)
            .await
            .unwrap();
        let value: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(value["count"], 1);
        assert_eq!(value["tools"][0]["name"], "todo");
        assert_eq!(value["total_deferred"], 2);
        assert_eq!(value["truncated"], false);
        assert_eq!(result.metadata["count"], 1);
        assert_eq!(result.metadata["truncated"], false);

        // Omitted limit and blank query fall back to their defaults.
        let defaults = tool.execute(json!({}), &ctx).await.unwrap();
        let default_value: Value = serde_json::from_str(&defaults.output).unwrap();
        assert_eq!(default_value["count"], 2);
        let blank = tool.execute(json!({"query": "   "}), &ctx).await.unwrap();
        let blank_value: Value = serde_json::from_str(&blank.output).unwrap();
        assert_eq!(blank_value["count"], 2);

        // A limit below the match count reports truncation.
        let truncated = tool.execute(json!({"limit": 1}), &ctx).await.unwrap();
        let truncated_value: Value = serde_json::from_str(&truncated.output).unwrap();
        assert_eq!(truncated_value["count"], 1);
        assert_eq!(truncated_value["tools"][0]["name"], "memory");
        assert_eq!(truncated_value["truncated"], true);
        assert_eq!(truncated.metadata["truncated"], true);
    }

    #[tokio::test]
    async fn tool_call_resolves_alias_executes_allowed_tool_and_redacts_secrets() {
        let todo = ProbeTool::new("todo", "planning", "Checklist items");
        let catalog = catalog_with(vec![todo.clone()]);
        let tool = ToolCallTool::new(catalog, approval_engine(ApprovalMode::Safe));
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path(), ApprovalMode::Safe);

        // Low-risk tools evaluate to Allow even in Safe mode.
        let result = tool.execute(json!({"name": "todo"}), &ctx).await.unwrap();
        assert_eq!(todo.invocations.load(Ordering::SeqCst), 1);
        assert!(result.output.contains("todo saw {}"));
        assert!(result.output.contains("[REDACTED]"));
        assert!(!result.output.contains(TEST_SECRET));

        // Canonical upstream aliases resolve to the registered builtin.
        let aliased = tool
            .execute(
                json!({"name": "todo_list", "arguments": {"text": "first"}}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(todo.invocations.load(Ordering::SeqCst), 2);
        assert!(aliased.output.contains("todo saw {\"text\":\"first\"}"));

        // Omitted and null arguments both default to an empty object.
        tool.execute(json!({"name": "todo", "arguments": null}), &ctx)
            .await
            .unwrap();
        assert_eq!(todo.invocations.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn tool_call_fails_closed_on_require_approval_and_deny() {
        let patch_file = ProbeTool::new("patch_file", "filesystem", "Patch file contents");
        let code_execution = ProbeTool::new("code_execution", "terminal", "Run code snippets");
        let catalog = catalog_with(vec![patch_file.clone(), code_execution.clone()]);
        let tool = ToolCallTool::new(catalog, approval_engine(ApprovalMode::Safe));
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path(), ApprovalMode::Safe);

        // Medium-risk tools return RequireApproval in Safe mode and must not
        // be smuggled past the interactive approval gate.
        let require_err = tool
            .execute(
                json!({"name": "patch_file", "arguments": {"path": "a.txt"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(require_err.to_string().contains("interactive approval"));
        assert!(require_err.to_string().contains("patch_file"));
        assert_eq!(patch_file.invocations.load(Ordering::SeqCst), 0);

        // High-risk tools return Deny in Safe mode.
        let deny_err = tool
            .execute(
                json!({"name": "code_execution", "arguments": {"code": "1+1", "language": "python"}}),
                &ctx,
            )
            .await
            .unwrap_err();
        assert!(deny_err.to_string().contains("denied"));
        assert!(deny_err.to_string().contains("code_execution"));
        assert_eq!(code_execution.invocations.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn tool_call_rejects_recursion_and_malformed_arguments() {
        let todo = ProbeTool::new("todo", "planning", "Checklist items");
        let catalog = catalog_with(vec![todo.clone()]);
        let tool = ToolCallTool::new(catalog, approval_engine(ApprovalMode::Yolo));
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path(), ApprovalMode::Yolo);

        for args in [
            json!({"name": "tool_call"}),
            json!({"name": "tool_search"}),
            json!({"name": "TOOL_CALL"}),
            json!({"name": "Tool_Search"}),
        ] {
            let error = tool.execute(args.clone(), &ctx).await.unwrap_err();
            assert!(error.to_string().contains("recursively"), "{args}: {error}");
        }

        let long_name = "a".repeat(MAX_DEFERRED_TOOL_NAME_BYTES + 1);
        for bad in [
            json!("not-an-object"),
            json!({}),
            json!({"name": 5}),
            json!({"name": ""}),
            json!({"name": "   "}),
            json!({"name": "bad\nname"}),
            json!({"name": " padded "}),
            json!({"name": long_name}),
            json!({"name": "todo", "unknown": 1}),
            json!({"name": "todo", "arguments": "not-an-object"}),
            json!({"name": "todo", "arguments": [1, 2]}),
            json!({"name": "missing_tool"}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{bad}: {error}");
        }
        // Distinct validation messages confirm which check fired.
        assert!(
            tool.execute(json!({"name": ""}), &ctx)
                .await
                .unwrap_err()
                .to_string()
                .contains("must not be empty")
        );
        assert!(
            tool.execute(json!({"name": "bad\nname"}), &ctx)
                .await
                .unwrap_err()
                .to_string()
                .contains("whitespace or control")
        );
        assert!(
            tool.execute(json!({"name": "todo", "unknown": 1}), &ctx)
                .await
                .unwrap_err()
                .to_string()
                .contains("unknown field")
        );
        assert!(
            tool.execute(json!({"name": "todo", "arguments": [1]}), &ctx)
                .await
                .unwrap_err()
                .to_string()
                .contains("must be a JSON object")
        );
        assert!(
            tool.execute(json!({"name": "missing_tool"}), &ctx)
                .await
                .unwrap_err()
                .to_string()
                .contains("unknown tool")
        );
        assert_eq!(todo.invocations.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn tool_call_gates_mcp_tools_behind_direct_invocation() {
        let namespaced = ProbeTool::new("mcp__fleet__health", "mcp", "Read fleet health");
        let unnamespaced = ProbeTool::new("fleet_health", "mcp", "Read fleet health again");
        let catalog = catalog_with(vec![namespaced.clone(), unnamespaced.clone()]);
        let safe_tool =
            ToolCallTool::new(Arc::clone(&catalog), approval_engine(ApprovalMode::Safe));
        let yolo_tool = ToolCallTool::new(catalog, approval_engine(ApprovalMode::Yolo));
        let directory = TempDir::new().unwrap();

        // Outside Yolo mode, MCP tools are denied through tool_call whether
        // they are recognized by toolset or by their mcp__ name prefix.
        let safe = context(directory.path(), ApprovalMode::Safe);
        for name in ["mcp__fleet__health", "fleet_health"] {
            let error = safe_tool
                .execute(json!({"name": name}), &safe)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("MCP tools"), "{name}: {error}");
            assert!(error.to_string().contains("interactive approval"));
        }
        assert_eq!(namespaced.invocations.load(Ordering::SeqCst), 0);
        assert_eq!(unnamespaced.invocations.load(Ordering::SeqCst), 0);

        // Yolo mode on both engines auto-approves the unrecognized MCP tool.
        let yolo = context(directory.path(), ApprovalMode::Yolo);
        let allowed = yolo_tool
            .execute(json!({"name": "mcp__fleet__health"}), &yolo)
            .await
            .unwrap();
        assert_eq!(namespaced.invocations.load(Ordering::SeqCst), 1);
        assert!(allowed.output.contains("[REDACTED]"));
        assert!(!allowed.output.contains(TEST_SECRET));
    }

    #[tokio::test]
    async fn tool_call_enforces_both_policy_and_context_engines() {
        let terminal = ProbeTool::new("terminal", "terminal", "Run shell command");
        let code_execution = ProbeTool::new("code_execution", "terminal", "Run code");
        let patch_file = ProbeTool::new("patch_file", "filesystem", "Patch file");
        let skills = ProbeTool::new("skills", "skills", "Manage skills");
        let mcp_upper = ProbeTool::new("fleet_status", "MCP", "Check fleet status");
        let probes = vec![
            terminal.clone(),
            code_execution.clone(),
            patch_file.clone(),
            skills.clone(),
            mcp_upper.clone(),
        ];
        let catalog = catalog_with(probes.clone());
        let directory = TempDir::new().unwrap();

        // Real policy engine in Safe mode blocks even when ctx.approval is Yolo.
        let safe_tool =
            ToolCallTool::new(Arc::clone(&catalog), approval_engine(ApprovalMode::Safe));
        let yolo_ctx = context(directory.path(), ApprovalMode::Yolo);
        let calls = [
            json!({"name": "terminal", "arguments": {"command": "touch out.txt"}}),
            json!({"name": "terminal", "arguments": {"command": "rm -rf /"}}),
            json!({"name": "execute_code", "arguments": {"code": "1+1"}}),
            json!({"name": "patch", "arguments": {"path": "a.txt"}}),
            json!({"name": "skill_manage", "arguments": {"action": "create"}}),
            json!({"name": "fleet_status"}),
        ];
        for call in &calls {
            let err = safe_tool
                .execute(call.clone(), &yolo_ctx)
                .await
                .unwrap_err();
            assert!(matches!(&err, HermesError::Tool(_)), "{call}: {err}");
        }
        let mcp_err = safe_tool
            .execute(json!({"name": "fleet_status"}), &yolo_ctx)
            .await
            .unwrap_err();
        assert!(mcp_err.to_string().contains("MCP tools"), "{mcp_err}");

        // Symmetric intersection: Yolo policy engine still fails when ctx is Safe.
        let yolo_tool = ToolCallTool::new(catalog, approval_engine(ApprovalMode::Yolo));
        let safe_ctx = context(directory.path(), ApprovalMode::Safe);
        for call in &calls {
            let err = yolo_tool
                .execute(call.clone(), &safe_ctx)
                .await
                .unwrap_err();
            assert!(matches!(&err, HermesError::Tool(_)), "{call}: {err}");
        }
        for probe in &probes {
            assert_eq!(
                probe.invocations.load(Ordering::SeqCst),
                0,
                "probe {} was invoked despite policy gate",
                probe.tool_name
            );
        }
    }

    #[tokio::test]
    async fn unknown_field_errors_do_not_echo_control_sequences_and_envelope_is_capped() {
        let mut tools = Vec::new();
        for idx in 0..50 {
            tools.push(ProbeTool::new(
                &format!("schema_tool_{idx:02}"),
                "bulk",
                &"z".repeat(2048),
            ));
        }
        let catalog = catalog_with(tools);
        let search = ToolSearchTool::new(Arc::clone(&catalog));
        let call = ToolCallTool::new(Arc::clone(&catalog), approval_engine(ApprovalMode::Yolo));
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path(), ApprovalMode::Yolo);

        let search_err = search
            .execute(json!({"bad\x1b[31mkey": 1}), &ctx)
            .await
            .unwrap_err();
        assert!(!search_err.to_string().contains('\x1b'));
        assert!(search_err.to_string().contains("unknown field"));

        let call_err = call
            .execute(json!({"name": "schema_tool_00", "bad\x1b[31mkey": 1}), &ctx)
            .await
            .unwrap_err();
        assert!(!call_err.to_string().contains('\x1b'));
        assert!(call_err.to_string().contains("unknown field"));

        let result = search.execute(json!({"limit": 50}), &ctx).await.unwrap();
        assert!(
            result.output.len() <= MAX_TOOL_SEARCH_OUTPUT_BYTES,
            "envelope len {} exceeded {}",
            result.output.len(),
            MAX_TOOL_SEARCH_OUTPUT_BYTES
        );
        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(parsed["truncated"], true);
        assert_eq!(result.metadata["truncated"], true);

        // limit == 0 short-circuits without returning summaries while tracking truncation.
        let (none, truncated) = catalog.search_with_truncation(None, None, 0);
        assert_eq!(none.len(), 0);
        assert!(truncated);
        let empty = DeferredToolCatalog::new(Arc::new(ToolRegistry::new()));
        let (empty_res, empty_trunc) = empty.search_with_truncation(None, None, 0);
        assert_eq!(empty_res.len(), 0);
        assert!(!empty_trunc);
    }
}
