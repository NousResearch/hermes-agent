//! Deterministic error-surface descriptors for failed turns and auth errors.
//!
//! This module ports the upstream error-surface classifier: it folds a failed
//! turn result or a structured auth error into a small JSON descriptor that
//! the presentation layer can render without re-deriving layer, retry, or
//! billing context. Every output field is derived from the inputs alone, so
//! repeated evaluation of the same inputs is byte-identical.

#![forbid(unsafe_code)]

use serde::Deserialize;
use serde_json::{Map, Number, Value};

// ------------------------------------------------------------------- layers

/// Failure originated at the model provider.
pub const LAYER_PROVIDER: &str = "provider";
/// Failure originated at a configured custom endpoint.
pub const LAYER_ENDPOINT: &str = "endpoint";
/// Failure originated while streaming a provider response.
pub const LAYER_STREAMING: &str = "streaming";
/// Failure originated from authentication.
pub const LAYER_AUTH: &str = "auth";
/// Failure originated from account billing limits.
pub const LAYER_BILLING: &str = "billing";
/// Failure originated at the agent gateway.
pub const LAYER_GATEWAY: &str = "gateway";
/// Failure originated from local disk exhaustion.
pub const LAYER_DISK: &str = "disk";

/// Maximum size of any surfaced text, enforced on UTF-8 character boundaries.
pub const MAX_SURFACE_TEXT_BYTES: usize = 16_384;
/// Maximum nesting depth accepted for a `usage_limit` descriptor.
pub const MAX_USAGE_LIMIT_DEPTH: usize = 16;
/// Maximum node count accepted for a `usage_limit` descriptor.
pub const MAX_USAGE_LIMIT_NODES: usize = 512;
/// Maximum aggregate string bytes accepted for a projected `usage_limit`.
pub const MAX_USAGE_LIMIT_BYTES: usize = 64 * 1024;

/// Disk-full markers inherited from the storage error classification.
const DISK_FULL_MARKERS: &[&str] = &[
    "no space left on device",
    "not enough space",
    "database or disk is full",
    "disk full",
    "full disk",
    "enospc",
    "disk quota exceeded",
];

/// Stream-drop fragments used to detect a dropped provider stream.
const STREAM_DROP_FRAGMENTS: &[&str] = &[
    "stream connection",
    "peer closed connection",
    "incomplete chunked read",
    "connection broken",
    "stream ended prematurely",
    "sse",
    "mid-stream",
];

/// Failure reasons that are never retryable on their own.
const NON_RETRYABLE_REASONS: &[&str] = &[
    "auth",
    "auth_permanent",
    "billing",
    "billing_unverified",
    "content_policy_blocked",
    "provider_policy_blocked",
    "data_policy_denied",
    "model_not_found",
    "format_error",
    "ssl_cert_verification",
    "context_overflow",
    "interpreter_shutdown",
    "upstream_blocked",
    "region_blocked",
    "guardrail_blocked",
    "reasoning_configuration",
];

// ----------------------------------------------------------------- metadata

/// Static metadata describing a provider slug.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderMeta {
    /// Human-facing label for the provider.
    pub label: String,
    /// Authentication kind used by the provider (`oauth` or `api_key`).
    pub auth_kind: &'static str,
    /// Environment variable carrying the provider API key, when it uses one.
    pub api_key_env: Option<&'static str>,
}

/// Resolve provider metadata for `provider`.
///
/// Canonical slugs return their built-in catalog entry; any other slug falls
/// back to `api_key` authentication with the slug itself as its label.
#[must_use]
pub fn provider_meta(provider: &str) -> ProviderMeta {
    let (label, auth_kind, api_key_env) = match provider {
        "nous" => ("Nous Portal", "oauth", None),
        "copilot" => ("GitHub Copilot", "oauth", None),
        "openai-codex" => ("OpenAI Codex", "oauth", None),
        "openrouter" => ("OpenRouter", "api_key", Some("OPENROUTER_API_KEY")),
        "anthropic" => ("Anthropic", "api_key", Some("ANTHROPIC_API_KEY")),
        "openai" => ("OpenAI", "api_key", Some("OPENAI_API_KEY")),
        "mistral" => ("Mistral", "api_key", Some("MISTRAL_API_KEY")),
        "groq" => ("Groq", "api_key", Some("GROQ_API_KEY")),
        "together" => ("Together", "api_key", Some("TOGETHER_API_KEY")),
        "xai" => ("xAI", "api_key", Some("XAI_API_KEY")),
        slug => (slug, "api_key", None),
    };
    ProviderMeta {
        label: label.to_owned(),
        auth_kind,
        api_key_env,
    }
}

/// Return the authentication kind used by `provider`.
#[must_use]
pub fn auth_kind(provider: &str) -> &'static str {
    provider_meta(provider).auth_kind
}

/// Return the human-facing label for `provider`.
#[must_use]
pub fn provider_label(provider: &str) -> String {
    provider_meta(provider).label
}

// --------------------------------------------------------------- predicates

/// Return whether `text` matches a known disk-full marker.
///
/// The comparison is case-insensitive and bounded to the surface-text cap, so
/// oversized inputs are scanned as a prefix rather than in full.
#[must_use]
pub fn is_disk_full_message(text: &str) -> bool {
    let end = capped_boundary(text);
    let lowered = text[..end].to_lowercase();
    DISK_FULL_MARKERS
        .iter()
        .any(|marker| lowered.contains(marker))
}

/// Return whether `model` names a provider free-tier model.
#[must_use]
pub fn is_free_model(model: &str) -> bool {
    model.trim().ends_with(":free")
}

/// Return whether `provider` names a local or custom endpoint.
#[must_use]
fn is_custom_endpoint(provider: &str) -> bool {
    matches!(
        provider,
        "custom" | "local" | "llama.cpp" | "llamacpp" | "ollama" | "lmstudio" | "vllm"
    ) || provider.starts_with("custom:")
}

/// Return whether `error_text` matches a known stream-drop fragment.
///
/// The comparison is ASCII case-insensitive over the already-capped text.
#[must_use]
fn looks_like_stream_drop(error_text: &str) -> bool {
    let lowered = error_text.to_ascii_lowercase();
    STREAM_DROP_FRAGMENTS
        .iter()
        .any(|fragment| lowered.contains(fragment))
}

/// Return whether `url` is a safe `https://` URL.
///
/// Safe URLs use the `https://` scheme, carry no control characters, and
/// embed no credentials in their authority; anything else is rejected so a
/// forged plan payload cannot smuggle a link into the descriptor.
#[must_use]
fn is_safe_https_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    if url.len() > MAX_SURFACE_TEXT_BYTES
        || url.chars().any(|c| c.is_control() || c.is_whitespace())
    {
        return false;
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    !authority.is_empty() && !authority.contains('@') && !authority.contains('\\')
}

// ------------------------------------------------------------- auth surface

/// Structured auth error to classify into an error surface.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct AuthErrorInput {
    /// Machine-readable error code, for example `invalid_provider`.
    pub code: String,
    /// Provider slug reported by the failing auth attempt, if any.
    #[serde(default)]
    pub provider: String,
    /// Human-readable error message.
    #[serde(default)]
    pub message: String,
    /// Whether the auth attempt itself considered the error transient.
    #[serde(default)]
    pub retryable: Option<bool>,
    /// Whether recovering requires an explicit re-login.
    #[serde(default)]
    pub relogin_required: bool,
    /// HTTP status reported by the auth attempt, if any.
    #[serde(default)]
    pub status_code: Option<u16>,
    /// Seconds after which the auth attempt may be retried, if known.
    #[serde(default)]
    pub retry_after: Option<f64>,
}

/// Classify an auth error into an error-surface descriptor.
///
/// Invalid providers produce a provider-layer surface carrying the raw
/// message. Rate-limited attempts produce a retryable provider surface with an
/// optional `resets_at` computed from `now_unix_secs` plus `retry_after` when
/// both are finite and the delay is positive. Transient attempts
/// (`temporarily_unavailable`, or retryable without a required re-login) map
/// empty, `temporarily_unavailable`, and `upstream_blocked` codes to
/// `overloaded`; every other failure is a permanent auth error.
pub fn build_auth_error_surface(
    err: &AuthErrorInput,
    provider: &str,
    model: &str,
    now_unix_secs: Option<f64>,
) -> Value {
    let auth_code = err.code.trim();
    if auth_code == "invalid_provider" {
        let mut surface = base_map(LAYER_PROVIDER, "invalid_provider", false, "", model);
        surface.insert(
            "message".to_owned(),
            Value::String(capped_owned(&err.message)),
        );
        return Value::Object(surface);
    }
    let resolved = resolve_auth_provider(err, provider);
    if is_rate_limited_auth(err) {
        let mut surface = base_map(LAYER_PROVIDER, "rate_limit", true, &resolved, model);
        if let Some(resets_at) = auth_resets_at(err, now_unix_secs) {
            surface.insert("resets_at".to_owned(), resets_at);
        }
        return Value::Object(surface);
    }
    if auth_code == "temporarily_unavailable"
        || (err.retryable == Some(true) && !err.relogin_required)
    {
        let code = transient_auth_code(auth_code);
        return Value::Object(base_map(LAYER_PROVIDER, code, true, &resolved, model));
    }
    Value::Object(base_map(
        LAYER_AUTH,
        "auth_permanent",
        false,
        &resolved,
        model,
    ))
}

/// Resolve the provider slug an auth surface should carry.
///
/// An explicitly reported provider wins unless it is empty or the `auto`
/// sentinel, in which case the ambient `provider` argument is used; the
/// ambient sentinel itself resolves to an empty (omitted) provider. The
/// resolved slug is trimmed and lowercased, and `no_provider_configured`
/// always resolves to an empty provider.
fn resolve_auth_provider(err: &AuthErrorInput, provider: &str) -> String {
    if err.code.trim() == "no_provider_configured" {
        return String::new();
    }
    let reported = err.provider.trim().to_lowercase();
    if reported.is_empty() || reported == "auto" {
        let ambient = provider.trim().to_lowercase();
        if ambient == "auto" {
            String::new()
        } else {
            ambient
        }
    } else {
        reported
    }
}

/// Return whether the auth error reports a rate limit.
///
/// Only the upstream `codex_rate_limited` and `model_rate_limited` codes count,
/// and only when the error does not require an explicit re-login.
fn is_rate_limited_auth(err: &AuthErrorInput) -> bool {
    !err.relogin_required && matches!(err.code.trim(), "codex_rate_limited" | "model_rate_limited")
}

/// Compute the `resets_at` value for a rate-limited auth surface.
fn auth_resets_at(err: &AuthErrorInput, now_unix_secs: Option<f64>) -> Option<Value> {
    let now = now_unix_secs.filter(|now| now.is_finite())?;
    let retry_after = err
        .retry_after
        .filter(|delay| delay.is_finite() && *delay > 0.0)?;
    Number::from_f64(now + retry_after).map(Value::Number)
}

/// Map transient auth codes onto their surfaced representation.
fn transient_auth_code(code: &str) -> &str {
    match code {
        "" | "temporarily_unavailable" | "upstream_blocked" => "overloaded",
        other => other,
    }
}

// ------------------------------------------------------------ turn results

/// Classify a failed turn `result` into an error-surface descriptor.
///
/// Returns `None` when the result is not an object or carries neither an error
/// nor a failure reason. Disk-full errors take precedence over every other
/// classification, followed by billing blocks, free-tier notices, and primary
/// auth failures; an empty failure reason falls back to stream-drop heuristics
/// on the error text, and a known reason is classified through the layer
/// table. A data-policy denial surfaces at the provider layer and marks free
/// models with `free_model`. Any surface is finally tightened by side-effect
/// evidence: when tools may already have run, retries are suppressed and the
/// reset hint is dropped.
pub fn build_error_surface_from_result(
    result: &Value,
    provider: &str,
    model: &str,
) -> Option<Value> {
    let object = result.as_object()?;
    let error_text = stringified(object.get("error"));
    let reason = stringified(object.get("failure_reason")).trim().to_owned();
    if error_text.is_empty() && reason.is_empty() {
        return None;
    }
    let mut surface = classify_result(object, &error_text, &reason, provider, model);
    apply_effect_evidence(object, &mut surface);
    Some(Value::Object(surface))
}

/// Apply the upstream precedence order to a failed turn result.
fn classify_result(
    result: &Map<String, Value>,
    error_text: &str,
    reason: &str,
    provider: &str,
    model: &str,
) -> Map<String, Value> {
    if !error_text.is_empty() && is_disk_full_message(error_text) {
        return base_map(LAYER_DISK, "disk_full", false, provider, model);
    }
    if json_truthy(result.get("billing_block"))
        || matches!(reason, "billing" | "billing_unverified")
    {
        return billing_surface(result, reason, provider, model);
    }
    if let Some(surface) = free_tier_surface(result.get("free_tier"), provider, model) {
        return surface;
    }
    if matches!(reason, "auth" | "auth_permanent")
        && let Some(primary) = primary_auth_provider(result.get("primary_auth_failure"))
    {
        return base_map(LAYER_AUTH, "auth", false, primary, "");
    }
    if reason.is_empty() {
        return if looks_like_stream_drop(error_text) {
            base_map(LAYER_STREAMING, "stream_drop", true, provider, model)
        } else {
            base_map(LAYER_PROVIDER, "unknown", true, provider, model)
        };
    }
    classified_surface(result, error_text, reason, provider, model)
}

/// Build the billing-layer surface, preferring a usage-window notice.
fn billing_surface(
    result: &Map<String, Value>,
    reason: &str,
    provider: &str,
    model: &str,
) -> Map<String, Value> {
    let window_message = result
        .get("usage_window_message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty());
    let Some(message) = window_message else {
        let code = if reason.is_empty() { "billing" } else { reason };
        return base_map(LAYER_BILLING, code, false, provider, model);
    };
    let mut surface = base_map(LAYER_BILLING, "usage_window", true, provider, model);
    surface.insert("message".to_owned(), Value::String(capped_owned(message)));
    if let Some(limit) = result.get("usage_limit").and_then(project_usage_limit) {
        surface.insert("usage_limit".to_owned(), limit);
    }
    with_limit_details(result, &mut surface);
    surface
}

/// Build the free-tier surface when `free_tier` carries a non-empty kind.
fn free_tier_surface(
    free_tier: Option<&Value>,
    provider: &str,
    model: &str,
) -> Option<Map<String, Value>> {
    let free_tier = free_tier?.as_object()?;
    let kind = free_tier
        .get("kind")
        .and_then(Value::as_str)
        .filter(|kind| !kind.is_empty())?;
    let kind = capped_owned(kind);
    let retryable = matches!(kind.as_str(), "rate_limited" | "at_capacity" | "outage");
    let mut surface = base_map(
        LAYER_PROVIDER,
        &format!("free_tier_{kind}"),
        retryable,
        provider,
        model,
    );
    if let Some(message) = free_tier
        .get("message")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty())
    {
        surface.insert("message".to_owned(), Value::String(capped_owned(message)));
    }
    Some(surface)
}

/// Extract the provider of a primary auth failure, when well-formed.
fn primary_auth_provider(primary: Option<&Value>) -> Option<&str> {
    let primary = primary?.as_object()?;
    primary
        .get("provider")
        .and_then(Value::as_str)
        .filter(|provider| !provider.is_empty())
}

/// Classify a known failure reason into its layer and retry posture.
fn classified_surface(
    result: &Map<String, Value>,
    error_text: &str,
    reason: &str,
    provider: &str,
    model: &str,
) -> Map<String, Value> {
    let retryable = match result.get("failure_retryable") {
        Some(Value::Bool(explicit)) => *explicit,
        _ => !NON_RETRYABLE_REASONS.contains(&reason),
    };
    let mut surface = base_map(
        reason_layer(reason, provider, error_text),
        reason,
        retryable,
        provider,
        model,
    );
    if reason == "invalid_provider" && !error_text.is_empty() {
        surface.insert("message".to_owned(), Value::String(error_text.to_owned()));
    }
    if reason == "data_policy_denied" && is_free_model(model) {
        surface.insert("free_model".to_owned(), Value::Bool(true));
    }
    if surface.get("auth_kind").and_then(Value::as_str) == Some("api_key")
        && result.get("auth_kind").and_then(Value::as_str) == Some("oauth")
    {
        surface.insert("auth_kind".to_owned(), Value::String("oauth".to_owned()));
        surface.remove("api_key_env");
    }
    with_limit_details(result, &mut surface);
    surface
}

/// Resolve the layer for a classified failure reason.
fn reason_layer(reason: &str, provider: &str, error_text: &str) -> &'static str {
    match reason {
        "auth" | "auth_permanent" => LAYER_AUTH,
        "billing" | "billing_unverified" => LAYER_BILLING,
        "loop_error"
        | "interpreter_shutdown"
        | "session_busy"
        | "gateway_connection"
        | "host_error"
        | "workspace_unavailable"
        | "launch_credentials_unavailable" => LAYER_GATEWAY,
        "local_runtime_unavailable" => LAYER_ENDPOINT,
        "truncated" | "empty_response" | "invalid_response" | "context_overflow"
        | "data_policy_denied" => LAYER_PROVIDER,
        "timeout" | "ssl_cert_verification" if is_custom_endpoint(provider) => LAYER_ENDPOINT,
        _ if looks_like_stream_drop(error_text) => LAYER_STREAMING,
        _ => LAYER_PROVIDER,
    }
}

/// Apply free-plan limit and reset enrichment to a classified surface.
fn with_limit_details(result: &Map<String, Value>, surface: &mut Map<String, Value>) {
    if surface.get("code").and_then(Value::as_str) == Some("rate_limit")
        && let Some(plan) = result.get("free_plan_limit").and_then(Value::as_object)
    {
        surface.insert(
            "code".to_owned(),
            Value::String("free_plan_limit".to_owned()),
        );
        let org_id = match plan.get("org_id") {
            None | Some(Value::Null | Value::Object(_) | Value::Array(_)) => Value::Null,
            Some(Value::Bool(flag)) => Value::Bool(*flag),
            Some(Value::Number(number)) => Value::Number(number.clone()),
            Some(Value::String(text)) => Value::String(capped_owned(text)),
        };
        surface.insert("org_id".to_owned(), org_id);
        if let Some(Value::String(url)) = plan.get("billing_url")
            && is_safe_https_url(url)
        {
            surface.insert("billing_url".to_owned(), Value::String(url.clone()));
        }
    }
    if let Some(resets_at) = result.get("failure_resets_at").and_then(finite_number)
        && let Some(number) = Number::from_f64(resets_at)
    {
        surface.insert("resets_at".to_owned(), Value::Number(number));
    }
}

/// Suppress retries when tools may already have run in the failed turn.
fn apply_effect_evidence(result: &Map<String, Value>, surface: &mut Map<String, Value>) {
    if result.get("tools_may_have_run") == Some(&Value::Bool(true)) {
        surface.insert("retryable".to_owned(), Value::Bool(false));
        surface.insert("tools_may_have_run".to_owned(), Value::Bool(true));
        surface.remove("resets_at");
    }
}

// ---------------------------------------------------------------- builders

/// Build the shared error-surface fields.
///
/// Provider and model fields are omitted when empty; an auth-layer surface
/// additionally carries the provider's authentication kind and, for API-key
/// providers, the environment variable holding the key.
fn base_map(
    layer: &str,
    code: &str,
    retryable: bool,
    provider: &str,
    model: &str,
) -> Map<String, Value> {
    let mut surface = Map::new();
    surface.insert("layer".to_owned(), Value::String(layer.to_owned()));
    surface.insert("code".to_owned(), Value::String(capped_owned(code)));
    surface.insert("retryable".to_owned(), Value::Bool(retryable));
    if !provider.is_empty() {
        let capped_provider = capped_owned(provider);
        let meta = provider_meta(&capped_provider);
        surface.insert("provider".to_owned(), Value::String(capped_provider));
        surface.insert(
            "provider_label".to_owned(),
            Value::String(capped_owned(&meta.label)),
        );
        if layer == LAYER_AUTH {
            surface.insert(
                "auth_kind".to_owned(),
                Value::String(meta.auth_kind.to_owned()),
            );
            if let Some(api_key_env) = meta.api_key_env {
                surface.insert(
                    "api_key_env".to_owned(),
                    Value::String(api_key_env.to_owned()),
                );
            }
        }
    }
    if !model.is_empty() {
        surface.insert("model".to_owned(), Value::String(capped_owned(model)));
    }
    surface
}

// ----------------------------------------------------------------- helpers

/// Validate and project a `usage_limit` descriptor for surfacing.
///
/// Returns `None` when `value` is not an object, exceeds the depth or node
/// budgets, or its string values exceed the aggregate
/// [`MAX_USAGE_LIMIT_BYTES`] budget. Every projected string value and object
/// key is capped to [`MAX_SURFACE_TEXT_BYTES`] before allocation.
#[must_use]
pub fn project_usage_limit(value: &Value) -> Option<Value> {
    if !value.is_object() {
        return None;
    }
    let mut nodes = 0_usize;
    let mut bytes = 0_usize;
    project_usage_value(value, 1, &mut nodes, &mut bytes)
}

/// Recursively project one usage-limit node within the depth, node, and byte
/// budgets.
fn project_usage_value(
    value: &Value,
    depth: usize,
    nodes: &mut usize,
    bytes: &mut usize,
) -> Option<Value> {
    if depth > MAX_USAGE_LIMIT_DEPTH {
        return None;
    }
    *nodes = nodes.saturating_add(1);
    if *nodes > MAX_USAGE_LIMIT_NODES {
        return None;
    }
    match value {
        Value::Null => Some(Value::Null),
        Value::Bool(flag) => Some(Value::Bool(*flag)),
        Value::Number(number) => Some(Value::Number(number.clone())),
        Value::String(text) => project_usage_string(text, bytes).map(Value::String),
        Value::Array(items) => {
            let mut projected = Vec::new();
            for item in items {
                projected.push(project_usage_value(item, depth + 1, nodes, bytes)?);
            }
            Some(Value::Array(projected))
        }
        Value::Object(fields) => {
            let mut projected = Map::new();
            for (key, child) in fields {
                let projected_child = project_usage_value(child, depth + 1, nodes, bytes)?;
                projected.insert(capped_owned(key), projected_child);
            }
            Some(Value::Object(projected))
        }
    }
}

/// Cap one projected string value and charge its bytes to the aggregate budget.
fn project_usage_string(text: &str, bytes: &mut usize) -> Option<String> {
    let end = capped_boundary(text);
    let capped = &text[..end];
    *bytes = bytes.saturating_add(capped.len());
    if *bytes > MAX_USAGE_LIMIT_BYTES {
        return None;
    }
    Some(capped.to_owned())
}

/// Extract a finite JSON number, rejecting booleans and non-numbers.
fn finite_number(value: &Value) -> Option<f64> {
    value
        .as_number()
        .and_then(Number::as_f64)
        .filter(|number| number.is_finite())
}

/// Mirror upstream JSON truthiness for optional result fields.
fn json_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => !number.as_f64().is_some_and(|value| value == 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(fields)) => !fields.is_empty(),
    }
}

/// Fixed-budget JSON writer that stops serialization at the surface-text cap.
struct BoundedSurfaceWriter {
    bytes: Vec<u8>,
    limit: usize,
}

impl BoundedSurfaceWriter {
    fn new(limit: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(limit.min(1024)),
            limit,
        }
    }
}

impl std::io::Write for BoundedSurfaceWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let remaining = self.limit.saturating_sub(self.bytes.len());
        if remaining == 0 && !buf.is_empty() {
            return Err(std::io::Error::other("error surface text limit exceeded"));
        }
        let take = remaining.min(buf.len());
        self.bytes.extend_from_slice(&buf[..take]);
        if take < buf.len() {
            return Err(std::io::Error::other("error surface text limit exceeded"));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Stringify an optional result field, treating null and absence as empty.
///
/// The result is bounded to [`MAX_SURFACE_TEXT_BYTES`] before allocation:
/// strings are sliced first and non-string values are serialized through a
/// capped writer that aborts once the budget would be exceeded.
fn stringified(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text[..capped_boundary(text)].to_owned(),
        Some(other) => {
            let mut writer = BoundedSurfaceWriter::new(MAX_SURFACE_TEXT_BYTES);
            let _ = serde_json::to_writer(&mut writer, other);
            let text = match std::str::from_utf8(&writer.bytes) {
                Ok(text) => text,
                Err(error) => {
                    let prefix = &writer.bytes[..error.valid_up_to()];
                    std::str::from_utf8(prefix).unwrap_or_default()
                }
            };
            capped_owned(text)
        }
    }
}

/// Return the largest byte offset at or below the text cap on a char boundary.
fn capped_boundary(text: &str) -> usize {
    if text.len() <= MAX_SURFACE_TEXT_BYTES {
        return text.len();
    }
    let mut end = MAX_SURFACE_TEXT_BYTES;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Clone the prefix of `text` within the surface-text budget.
fn capped_owned(text: &str) -> String {
    text[..capped_boundary(text)].to_owned()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn layer_and_bound_constants_match_upstream() {
        assert_eq!(LAYER_PROVIDER, "provider");
        assert_eq!(LAYER_ENDPOINT, "endpoint");
        assert_eq!(LAYER_STREAMING, "streaming");
        assert_eq!(LAYER_AUTH, "auth");
        assert_eq!(LAYER_BILLING, "billing");
        assert_eq!(LAYER_GATEWAY, "gateway");
        assert_eq!(LAYER_DISK, "disk");
        assert_eq!(MAX_SURFACE_TEXT_BYTES, 16_384);
        assert_eq!(MAX_USAGE_LIMIT_DEPTH, 16);
        assert_eq!(MAX_USAGE_LIMIT_NODES, 512);
        assert_eq!(MAX_USAGE_LIMIT_BYTES, 65_536);
    }

    #[test]
    fn disk_full_detection_covers_every_marker_case_insensitively() {
        for marker in DISK_FULL_MARKERS {
            assert!(is_disk_full_message(marker), "{marker}");
            assert!(is_disk_full_message(&marker.to_uppercase()), "{marker}");
            assert!(
                is_disk_full_message(&format!("prefix failure: {marker}")),
                "{marker}"
            );
        }
        assert!(!is_disk_full_message("plain transient failure"));
        assert!(!is_disk_full_message(""));
    }

    #[test]
    fn disk_full_scan_is_bounded_to_the_text_cap() {
        let filler = "x".repeat(MAX_SURFACE_TEXT_BYTES);
        assert!(is_disk_full_message(&format!(
            "no space left on device after {filler}"
        )));
        assert!(!is_disk_full_message(&format!(
            "{filler} no space left on device"
        )));
    }

    #[test]
    fn disk_full_scan_cap_lands_on_utf8_boundaries() {
        let filler = "\u{20ac}".repeat(6_000);
        assert!(is_disk_full_message(&format!(
            "no space left on device {filler}"
        )));
        assert!(!is_disk_full_message(&format!(
            "{filler} no space left on device"
        )));
    }

    #[test]
    fn free_model_detection_requires_trimmed_free_suffix() {
        assert!(is_free_model("vendor/model:free"));
        assert!(is_free_model("  vendor/model:free  "));
        assert!(!is_free_model("vendor/model"));
        assert!(!is_free_model("vendor/model:free-tier"));
        assert!(!is_free_model(""));
    }

    #[test]
    fn provider_catalog_and_fallback_metadata() {
        assert_eq!(provider_label("nous"), "Nous Portal");
        assert_eq!(auth_kind("nous"), "oauth");
        assert_eq!(provider_meta("nous").api_key_env, None);
        assert_eq!(provider_label("openrouter"), "OpenRouter");
        assert_eq!(auth_kind("openrouter"), "api_key");
        assert_eq!(
            provider_meta("openrouter").api_key_env,
            Some("OPENROUTER_API_KEY")
        );
        assert_eq!(provider_label("anthropic"), "Anthropic");
        assert_eq!(provider_label("copilot"), "GitHub Copilot");
        assert_eq!(provider_label("openai-codex"), "OpenAI Codex");
        assert_eq!(auth_kind("openai-codex"), "oauth");
        assert_eq!(provider_meta("openai-codex").api_key_env, None);
        assert_eq!(provider_label("mistral"), "Mistral");
        assert_eq!(provider_label("groq"), "Groq");
        assert_eq!(provider_label("together"), "Together");
        assert_eq!(provider_label("xai"), "xAI");
        assert_eq!(provider_label("openai"), "OpenAI");
        assert_eq!(provider_meta("openai").api_key_env, Some("OPENAI_API_KEY"));
        assert_eq!(provider_label("ollama"), "ollama");
        assert_eq!(auth_kind("ollama"), "api_key");
        assert_eq!(provider_meta("ollama").api_key_env, None);
        assert_eq!(provider_label("unlisted"), "unlisted");
        assert_eq!(auth_kind("unlisted"), "api_key");
        assert_eq!(provider_meta("unlisted").api_key_env, None);
    }

    #[test]
    fn unsafe_billing_urls_are_rejected() {
        for url in [
            "javascript:alert(1)",
            "http://evil.test",
            concat!("https://user", ":pass", "@evil.test/billing"),
            "https://evil.test/\r\nSet-Cookie: x",
            "https://evil.test/\u{0}",
            "",
        ] {
            assert!(!is_safe_https_url(url), "{url:?}");
        }
        assert!(is_safe_https_url("https://billing.example.test/upgrade"));
        assert!(is_safe_https_url(
            "https://billing.example.test/upgrade?plan=pro&seat=2#fragment"
        ));
        let oversized_url = format!(
            "https://billing.example.test/{}",
            "a".repeat(MAX_SURFACE_TEXT_BYTES)
        );
        assert!(!is_safe_https_url(&oversized_url));
    }

    #[test]
    fn rate_limit_plan_enrichment_drops_unsafe_billing_urls() {
        let result = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "free_plan_limit": {
                "org_id": "org_1",
                "billing_url": "javascript:alert(1)"
            }
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "free_plan_limit",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "org_id": "org_1"
            }))
        );
        let embedded_credentials_url = concat!("https://user", ":pass", "@evil.test/billing");
        let result = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "free_plan_limit": {
                "org_id": "org_2",
                "billing_url": embedded_credentials_url
            }
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "free_plan_limit",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "org_id": "org_2"
            }))
        );
    }

    #[test]
    fn rate_limit_plan_enrichment_keeps_safe_billing_urls() {
        let result = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "free_plan_limit": {
                "billing_url": "https://billing.example.test/upgrade"
            }
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "free_plan_limit",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "org_id": null,
                "billing_url": "https://billing.example.test/upgrade"
            }))
        );
    }

    #[test]
    fn usage_limit_depth_budget_fails_closed_at_the_boundary() {
        let base = json!({"leaf": true});
        let mut nested = base.clone();
        for _ in 0..14 {
            nested = json!({ "nested": nested });
        }
        let within = nested;
        let mut nested = base;
        for _ in 0..15 {
            nested = json!({ "nested": nested });
        }
        let over = nested;

        let result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": within.clone()
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "usage_window",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": "window reached",
                "usage_limit": within
            }))
        );
        let result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": over
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "usage_window",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": "window reached"
            }))
        );
    }

    #[test]
    fn usage_limit_node_budget_fails_closed_at_the_boundary() {
        let within: Vec<i32> = (0..510).collect();
        let over: Vec<i32> = (0..511).collect();
        let result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": { "items": within.clone() }
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "usage_window",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": "window reached",
                "usage_limit": { "items": within }
            }))
        );
        let result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": { "items": over }
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "usage_window",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": "window reached"
            }))
        );
    }

    #[test]
    fn usage_limit_non_objects_are_omitted() {
        for limit in [
            json!("5h"),
            json!(5),
            json!([{"window": "5h"}]),
            json!(null),
        ] {
            let result = json!({
                "failure_reason": "billing",
                "error": "cap",
                "usage_window_message": "window reached",
                "usage_limit": limit.clone()
            });
            let surface = build_error_surface_from_result(&result, "nous", "m1");
            assert_eq!(
                surface,
                Some(json!({
                    "layer": "billing",
                    "code": "usage_window",
                    "retryable": true,
                    "provider": "nous",
                    "model": "m1",
                    "provider_label": "Nous Portal",
                    "message": "window reached"
                })),
                "{limit}"
            );
        }
    }

    #[test]
    fn oversized_error_text_is_capped_on_char_boundaries() {
        let filler = "\u{20ac}".repeat(6_000);
        let result = json!({
            "error": format!("{filler}no space left on device")
        });
        assert_eq!(
            build_error_surface_from_result(&result, "openrouter", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "unknown",
                "retryable": true,
                "provider": "openrouter",
                "model": "m1",
                "provider_label": "OpenRouter"
            }))
        );
    }

    #[test]
    fn invalid_provider_message_is_capped_to_the_boundary() {
        let message = format!("Unknown provider {}", "x".repeat(MAX_SURFACE_TEXT_BYTES));
        let result = json!({
            "failure_reason": "invalid_provider",
            "error": message
        });
        let expected_message = format!(
            "Unknown provider {}",
            "x".repeat(MAX_SURFACE_TEXT_BYTES - 17)
        );
        assert_eq!(expected_message.len(), MAX_SURFACE_TEXT_BYTES);
        assert_eq!(
            build_error_surface_from_result(&result, "", ""),
            Some(json!({
                "layer": "provider",
                "code": "invalid_provider",
                "retryable": true,
                "message": expected_message
            }))
        );
    }

    #[test]
    fn surfaced_text_fields_are_capped_to_the_budget() {
        let oversized = "x".repeat(20 * 1024);
        let capped = "x".repeat(MAX_SURFACE_TEXT_BYTES);
        assert!(oversized.len() > MAX_SURFACE_TEXT_BYTES);

        let billing = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": oversized.as_str()
        });
        assert_eq!(
            build_error_surface_from_result(&billing, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "usage_window",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": capped.as_str()
            }))
        );

        let free_tier = json!({
            "error": "busy",
            "free_tier": {
                "kind": "outage",
                "message": oversized.as_str()
            }
        });
        assert_eq!(
            build_error_surface_from_result(&free_tier, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "free_tier_outage",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "message": capped.as_str()
            }))
        );

        let generic = json!({ "error": "boom" });
        assert_eq!(
            build_error_surface_from_result(&generic, &oversized, &oversized),
            Some(json!({
                "layer": "provider",
                "code": "unknown",
                "retryable": true,
                "provider": capped.as_str(),
                "provider_label": capped.as_str(),
                "model": capped.as_str()
            }))
        );

        let plan_limit = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "free_plan_limit": {
                "org_id": oversized.as_str()
            }
        });
        assert_eq!(
            build_error_surface_from_result(&plan_limit, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "free_plan_limit",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "org_id": capped.as_str()
            }))
        );
    }

    #[test]
    fn failure_resets_at_requires_a_finite_number() {
        for resets_at in [json!(true), json!(false), json!("soon"), json!(null)] {
            let result = json!({
                "failure_reason": "rate_limit",
                "error": "429",
                "failure_resets_at": resets_at.clone()
            });
            assert_eq!(
                build_error_surface_from_result(&result, "openrouter", "m1"),
                Some(json!({
                    "layer": "provider",
                    "code": "rate_limit",
                    "retryable": true,
                    "provider": "openrouter",
                    "model": "m1",
                    "provider_label": "OpenRouter"
                })),
                "{resets_at}"
            );
        }
        let result = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "failure_resets_at": 1_797_600_500.5
        });
        assert_eq!(
            build_error_surface_from_result(&result, "openrouter", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "rate_limit",
                "retryable": true,
                "provider": "openrouter",
                "model": "m1",
                "provider_label": "OpenRouter",
                "resets_at": 1_797_600_500.5
            }))
        );
    }

    #[test]
    fn auth_resets_ignore_invalid_retry_after_and_missing_now() {
        let rate_limited = AuthErrorInput {
            code: "codex_rate_limited".to_owned(),
            provider: "nous".to_owned(),
            retry_after: Some(30.0),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&rate_limited, "nous", "m1", Some(1_000.0)),
            json!({
                "layer": "provider",
                "code": "rate_limit",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal",
                "resets_at": 1_030.0
            })
        );
        let plain = json!({
            "layer": "provider",
            "code": "rate_limit",
            "retryable": true,
            "provider": "nous",
            "model": "m1",
            "provider_label": "Nous Portal"
        });
        for retry_after in [-5.0, 0.0, f64::NAN, f64::INFINITY] {
            let mut err = rate_limited.clone();
            err.retry_after = Some(retry_after);
            assert_eq!(
                build_auth_error_surface(&err, "nous", "m1", Some(1_000.0)),
                plain,
                "{retry_after}"
            );
        }
        let mut err = rate_limited;
        err.retry_after = Some(30.0);
        assert_eq!(build_auth_error_surface(&err, "nous", "m1", None), plain);
        assert_eq!(
            build_auth_error_surface(&err, "nous", "m1", Some(f64::NAN)),
            plain
        );
        assert_eq!(
            build_auth_error_surface(&err, "nous", "m1", Some(f64::INFINITY)),
            plain
        );
    }

    #[test]
    fn auth_error_provider_resolution() {
        let auto_reported = AuthErrorInput {
            code: "token_revoked".to_owned(),
            provider: "auto".to_owned(),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&auto_reported, "openrouter", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "provider": "openrouter",
                "model": "m1",
                "provider_label": "OpenRouter",
                "auth_kind": "api_key",
                "api_key_env": "OPENROUTER_API_KEY"
            })
        );
        assert_eq!(
            build_auth_error_surface(&auto_reported, "  OpenRouter  ", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "provider": "openrouter",
                "model": "m1",
                "provider_label": "OpenRouter",
                "auth_kind": "api_key",
                "api_key_env": "OPENROUTER_API_KEY"
            })
        );
        assert_eq!(
            build_auth_error_surface(&auto_reported, "auto", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "model": "m1"
            })
        );
        let explicit_provider = AuthErrorInput {
            code: "token_revoked".to_owned(),
            provider: " OpenAI-CODEX ".to_owned(),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&explicit_provider, "openrouter", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "provider": "openai-codex",
                "model": "m1",
                "provider_label": "OpenAI Codex",
                "auth_kind": "oauth"
            })
        );
        let unconfigured = AuthErrorInput {
            code: " no_provider_configured ".to_owned(),
            provider: "nous".to_owned(),
            message: "No provider".to_owned(),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&unconfigured, "openrouter", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "model": "m1"
            })
        );
    }

    #[test]
    fn auth_rate_limit_codes_match_upstream_and_require_relogin_false() {
        let codex_rate_limited = AuthErrorInput {
            code: "codex_rate_limited".to_owned(),
            provider: "openai-codex".to_owned(),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&codex_rate_limited, "", "gpt-5", None),
            json!({
                "layer": "provider",
                "code": "rate_limit",
                "retryable": true,
                "provider": "openai-codex",
                "provider_label": "OpenAI Codex",
                "model": "gpt-5"
            })
        );
        let model_rate_limited = AuthErrorInput {
            code: "model_rate_limited".to_owned(),
            provider: "anthropic".to_owned(),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&model_rate_limited, "", "claude-sonnet", None),
            json!({
                "layer": "provider",
                "code": "rate_limit",
                "retryable": true,
                "provider": "anthropic",
                "provider_label": "Anthropic",
                "model": "claude-sonnet"
            })
        );
        let relogin_required = AuthErrorInput {
            code: "codex_rate_limited".to_owned(),
            provider: "openai-codex".to_owned(),
            relogin_required: true,
            retry_after: Some(30.0),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&relogin_required, "", "gpt-5", Some(1_700_000_000.0)),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "provider": "openai-codex",
                "provider_label": "OpenAI Codex",
                "auth_kind": "oauth",
                "model": "gpt-5"
            })
        );
        let status_429_non_rate_limit_code = AuthErrorInput {
            code: "rate_limited".to_owned(),
            provider: "openrouter".to_owned(),
            status_code: Some(429),
            ..AuthErrorInput::default()
        };
        assert_eq!(
            build_auth_error_surface(&status_429_non_rate_limit_code, "", "m1", None),
            json!({
                "layer": "auth",
                "code": "auth_permanent",
                "retryable": false,
                "provider": "openrouter",
                "provider_label": "OpenRouter",
                "auth_kind": "api_key",
                "api_key_env": "OPENROUTER_API_KEY",
                "model": "m1"
            })
        );
    }

    #[test]
    fn billing_block_truthiness_follows_json_semantics() {
        for billing_block in [
            json!({}),
            json!(null),
            json!(""),
            json!(false),
            json!(0),
            json!([]),
        ] {
            let result = json!({
                "failure_reason": "rate_limit",
                "error": "429",
                "billing_block": billing_block.clone()
            });
            assert_eq!(
                build_error_surface_from_result(&result, "nous", "m1"),
                Some(json!({
                    "layer": "provider",
                    "code": "rate_limit",
                    "retryable": true,
                    "provider": "nous",
                    "model": "m1",
                    "provider_label": "Nous Portal"
                })),
                "{billing_block}"
            );
        }
        let result = json!({
            "failure_reason": "rate_limit",
            "error": "429",
            "billing_block": {"provider": "nous"}
        });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "billing",
                "code": "rate_limit",
                "retryable": false,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal"
            }))
        );
    }

    #[test]
    fn data_policy_denials_surface_and_mark_free_models() {
        let result = json!({
            "failure_reason": "data_policy_denied",
            "error": "policy"
        });
        assert_eq!(
            build_error_surface_from_result(&result, "openrouter", "vendor/model:free"),
            Some(json!({
                "layer": "provider",
                "code": "data_policy_denied",
                "retryable": false,
                "provider": "openrouter",
                "model": "vendor/model:free",
                "provider_label": "OpenRouter",
                "free_model": true
            }))
        );
        assert_eq!(
            build_error_surface_from_result(&result, "openrouter", "vendor/model"),
            Some(json!({
                "layer": "provider",
                "code": "data_policy_denied",
                "retryable": false,
                "provider": "openrouter",
                "model": "vendor/model",
                "provider_label": "OpenRouter"
            }))
        );
    }

    #[test]
    fn non_object_and_empty_results_produce_no_surface() {
        for result in [
            json!("boom"),
            json!(null),
            json!(42),
            json!({ "completed": true }),
            json!({ "error": "", "failure_reason": "  " }),
        ] {
            assert_eq!(
                build_error_surface_from_result(&result, "openrouter", "m1"),
                None,
                "{result}"
            );
        }
    }

    #[test]
    fn usage_limit_projection_caps_nested_strings_and_aggregate_bytes() {
        let oversized = "x".repeat(MAX_SURFACE_TEXT_BYTES * 2);
        let capped = "x".repeat(MAX_SURFACE_TEXT_BYTES);
        let limit = json!({
            "window": oversized.clone(),
            "nested": {
                "label": oversized.clone(),
                "items": [oversized.clone()]
            }
        });
        let projected = project_usage_limit(&limit);
        assert_eq!(
            projected
                .as_ref()
                .and_then(|value| value.get("window"))
                .and_then(Value::as_str),
            Some(capped.as_str())
        );
        assert_eq!(
            projected
                .as_ref()
                .and_then(|value| value.get("nested"))
                .and_then(|nested| nested.get("label"))
                .and_then(Value::as_str),
            Some(capped.as_str())
        );
        assert_eq!(
            projected
                .as_ref()
                .and_then(|value| value.get("nested"))
                .and_then(|nested| nested.get("items"))
                .and_then(Value::as_array)
                .and_then(|items| items.first())
                .and_then(Value::as_str),
            Some(capped.as_str())
        );

        let result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": limit
        });
        let surface = build_error_surface_from_result(&result, "nous", "m1");
        assert_eq!(
            surface
                .as_ref()
                .and_then(|surface| surface.get("usage_limit"))
                .and_then(|limit| limit.get("window"))
                .and_then(Value::as_str),
            Some(capped.as_str())
        );

        let aggregate_limit = json!({
            "a": oversized.clone(),
            "b": oversized.clone(),
            "c": oversized.clone(),
            "d": oversized.clone(),
            "e": oversized
        });
        assert!(project_usage_limit(&aggregate_limit).is_none());
        let aggregate_result = json!({
            "failure_reason": "billing",
            "error": "cap",
            "usage_window_message": "window reached",
            "usage_limit": aggregate_limit
        });
        let aggregate_surface = build_error_surface_from_result(&aggregate_result, "nous", "m1");
        assert!(
            aggregate_surface
                .as_ref()
                .is_some_and(|surface| surface.get("usage_limit").is_none())
        );
    }

    #[test]
    fn huge_non_string_error_is_bounded_before_display() {
        let huge = json!({"blob": "z".repeat(1024 * 1024)});
        let text = stringified(Some(&huge));
        assert_eq!(text.len(), MAX_SURFACE_TEXT_BYTES);
        assert!(text.starts_with("{\"blob\":\""));
        assert!(text.is_char_boundary(text.len()));

        let huge_unicode = json!({"blob": "\u{20ac}".repeat(MAX_SURFACE_TEXT_BYTES)});
        let unicode_text = stringified(Some(&huge_unicode));
        assert!(unicode_text.len() <= MAX_SURFACE_TEXT_BYTES);
        assert!(std::str::from_utf8(unicode_text.as_bytes()).is_ok());

        let result = json!({ "error": huge });
        assert_eq!(
            build_error_surface_from_result(&result, "nous", "m1"),
            Some(json!({
                "layer": "provider",
                "code": "unknown",
                "retryable": true,
                "provider": "nous",
                "model": "m1",
                "provider_label": "Nous Portal"
            }))
        );
    }

    #[test]
    fn free_plan_org_id_rejects_non_scalar_values() {
        for (org_id, expected) in [
            (json!(true), json!(true)),
            (json!(42), json!(42)),
            (json!(null), json!(null)),
            (json!("org_1"), json!("org_1")),
        ] {
            let result = json!({
                "failure_reason": "rate_limit",
                "error": "429",
                "free_plan_limit": { "org_id": org_id }
            });
            let surface = build_error_surface_from_result(&result, "nous", "m1");
            assert_eq!(
                surface.as_ref().and_then(|surface| surface.get("org_id")),
                Some(&expected)
            );
        }

        for org_id in [json!({"nested": "secret"}), json!(["org_1", "org_2"])] {
            let result = json!({
                "failure_reason": "rate_limit",
                "error": "429",
                "free_plan_limit": { "org_id": org_id }
            });
            let surface = build_error_surface_from_result(&result, "nous", "m1");
            assert_eq!(
                surface.as_ref().and_then(|surface| surface.get("org_id")),
                Some(&Value::Null)
            );
        }
    }

    #[test]
    fn oversized_free_tier_kind_is_capped_before_formatting_code() {
        let result = json!({
            "error": "busy",
            "free_tier": {
                "kind": "x".repeat(MAX_SURFACE_TEXT_BYTES * 2),
                "message": "busy"
            }
        });
        let surface = build_error_surface_from_result(&result, "nous", "m1");
        let code = surface
            .as_ref()
            .and_then(|surface| surface.get("code"))
            .and_then(Value::as_str);
        assert_eq!(code.map(str::len), Some(MAX_SURFACE_TEXT_BYTES));
        assert!(code.is_some_and(|code| code.starts_with("free_tier_")));
    }
}
