#![forbid(unsafe_code)]

//! Model Context Protocol clients, tool adapters, and mutation-resistant tool pins.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy, is_dangerous_env_key, validate_env_entry};
use reqwest::{Client, Response, redirect::Policy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use url::Url;

use crate::bounded_compact_json;
use crate::trait_def::{Tool, ToolContext, ToolResult};

/// Default timeout for one MCP JSON-RPC exchange.
pub const MCP_REQUEST_TIMEOUT_SECS: u64 = 30;
/// Maximum accepted MCP response size.
pub const MAX_MCP_RESPONSE_BYTES: usize = 1024 * 1024;
/// Maximum number of tools accepted from one MCP discovery response.
pub const MAX_MCP_TOOLS: usize = 256;
/// Maximum number of MCP descriptor pins retained by one store.
pub const MAX_MCP_PINS: usize = 512;
/// Maximum accepted raw MCP server or tool name length in bytes.
pub const MAX_MCP_RAW_NAME_BYTES: usize = 256;
/// Maximum exposed MCP tool name length in bytes (matches OpenAI/Anthropic/Gemini 64-char caps).
pub const MAX_MCP_EXPOSED_NAME_BYTES: usize = 64;
/// Maximum serialized size of an MCP tool's JSON input schema.
pub const MAX_MCP_SCHEMA_BYTES: usize = 16 * 1024;
/// Maximum UTF-8 byte length of an MCP tool description.
pub const MAX_MCP_DESCRIPTION_BYTES: usize = 4096;
/// Maximum accepted length of a CIMD `client_id` metadata URL in bytes.
pub const MAX_MCP_CIMD_CLIENT_ID_URL_BYTES: usize = 2_048;

const MCP_STDIO_INHERITED_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "USER",
    "SSL_CERT_FILE",
    "HERMES_EXTRA_CA_CERT",
];

const RESERVED_BUILTIN_TOOL_NAMES: &[&str] = &[
    "terminal",
    "process_manage",
    "code_execution",
    "browser",
    "read_file",
    "write_file",
    "patch_file",
    "search_files",
    "list_directory",
    "memory",
    "cronjob",
    "skills",
    "skill_view",
    "session_search",
    "todo",
    "clarify",
    "delegate_task",
    "web_fetch",
    "web_search",
    "computer_use",
    "kanban",
    "speak",
    "transcribe",
    "image_generation",
    "video_generation",
];

/// A JSON-RPC 2.0 request used by MCP transports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    /// Protocol version, always `2.0` when built by [`JsonRpcRequest::new`].
    pub jsonrpc: String,
    /// Transport-correlation identifier.
    pub id: u64,
    /// JSON-RPC method name.
    pub method: String,
    /// Method parameters.
    pub params: Value,
}

impl JsonRpcRequest {
    /// Construct a version 2.0 request.
    #[must_use]
    pub fn new(id: u64, method: impl Into<String>, params: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            method: method.into(),
            params,
        }
    }
}

/// A JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    /// Server-defined numeric error code.
    pub code: i64,
    /// Human-readable error message.
    pub message: String,
    /// Optional structured diagnostic data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// A JSON-RPC 2.0 response used by MCP transports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    /// Protocol version declared by the server.
    pub jsonrpc: String,
    /// Identifier correlated with the originating request.
    pub id: Value,
    /// Successful result value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    /// Error returned in place of a result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    fn into_result(self, expected_id: u64) -> HermesResult<Value> {
        self.into_result_with_token(expected_id, None)
    }

    fn into_result_with_token(
        self,
        expected_id: u64,
        bearer_token: Option<&str>,
    ) -> HermesResult<Value> {
        if self.jsonrpc != "2.0" {
            return Err(HermesError::Protocol(format!(
                "unsupported JSON-RPC version '{}'",
                sanitize_mcp_error_text_with_token(&self.jsonrpc, bearer_token)
            )));
        }
        if self.id != json!(expected_id) {
            return Err(HermesError::Protocol(format!(
                "MCP response id {} does not match request id {expected_id}",
                sanitize_mcp_error_text_with_token(&self.id.to_string(), bearer_token)
            )));
        }
        if let Some(error) = self.error {
            let message = sanitize_mcp_error_text_with_token(&error.message, bearer_token);
            let data = error.data.as_ref().map_or_else(
                || "no data".to_owned(),
                |data| sanitize_mcp_error_text_with_token(&data.to_string(), bearer_token),
            );
            return Err(HermesError::Protocol(format!(
                "MCP JSON-RPC error {}: {message} ({data})",
                error.code
            )));
        }
        self.result.ok_or_else(|| {
            HermesError::Protocol("MCP response contains neither result nor error".to_owned())
        })
    }
}

/// Redact secrets and remove control characters from bounded remote MCP diagnostic text.
#[must_use]
pub fn sanitize_mcp_error_text(raw: &str) -> String {
    Redactor::redact_text(raw, None)
        .chars()
        .filter(|character| !character.is_control())
        .take(300)
        .collect()
}

fn scrub_bearer_token(raw: &str, bearer_token: Option<&str>) -> String {
    match bearer_token.filter(|token| !token.is_empty()) {
        Some(token) => raw.replace(token, "[REDACTED]"),
        None => raw.to_owned(),
    }
}

fn sanitize_mcp_error_text_with_token(raw: &str, bearer_token: Option<&str>) -> String {
    sanitize_mcp_error_text(&scrub_bearer_token(raw, bearer_token))
}

fn sanitized_endpoint_for_output(url: &Url) -> String {
    if url.cannot_be_a_base() {
        return "[REDACTED_URL]".to_owned();
    }
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return "[REDACTED_URL]".to_owned();
    };
    let mut output = format!("{}://{host}", url.scheme());
    if let Some(port) = url.port() {
        let _ = std::fmt::Write::write_fmt(&mut output, format_args!(":{port}"));
    }
    output.push_str(url.path());
    output
}

/// Description and JSON schema advertised for one MCP tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolDescriptor {
    /// Remote tool name.
    pub name: String,
    /// Human-readable remote tool description.
    #[serde(default)]
    pub description: String,
    /// Remote tool input JSON schema.
    #[serde(rename = "inputSchema", default = "default_input_schema")]
    pub input_schema: Value,
}

fn default_input_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

impl McpToolDescriptor {
    /// Construct an MCP tool descriptor.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
        }
    }

    /// SHA-256 fingerprint of `(name, description, input_schema)`.
    pub fn pin_hash(&self) -> HermesResult<String> {
        ToolPinStore::descriptor_hash(self)
    }
}

/// Session-persistent SHA-256 pins that detect MCP descriptor rug pulls.
#[derive(Debug, Default)]
pub struct ToolPinStore {
    pins: Mutex<BTreeMap<String, String>>,
    strict: bool,
}

impl ToolPinStore {
    /// Construct an empty pin store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a store from existing lowercase hexadecimal SHA-256 pins.
    ///
    /// Prefer [`ToolPinStore::try_from_pins`] when loading pins from untrusted
    /// callers; malformed entries remain stored so verification fails closed.
    #[must_use]
    pub fn from_pins(pins: BTreeMap<String, String>) -> Self {
        Self {
            pins: Mutex::new(pins),
            strict: false,
        }
    }

    /// Construct a store after validating pin count, tool names, and SHA-256 hex digests.
    pub fn try_from_pins(pins: BTreeMap<String, String>) -> HermesResult<Self> {
        if pins.len() > MAX_MCP_PINS {
            return Err(pin_limit_exceeded());
        }
        for (name, digest) in &pins {
            if name.trim().is_empty()
                || name.len() > MAX_MCP_RAW_NAME_BYTES
                || name
                    .chars()
                    .any(|character| character.is_control() || character.is_whitespace())
            {
                return Err(HermesError::Validation(format!(
                    "MCP pin tool name '{}' is invalid",
                    sanitize_mcp_error_text(name)
                )));
            }
            if !is_valid_pin_digest(digest) {
                return Err(HermesError::Validation(format!(
                    "MCP pin for tool '{}' must be a lowercase 64-character SHA-256 hex digest",
                    sanitize_mcp_error_text(name)
                )));
            }
        }
        Ok(Self::from_pins(pins))
    }

    /// Construct a strict store after validating pin count, tool names, and SHA-256 hex digests.
    pub fn try_from_pins_strict(pins: BTreeMap<String, String>) -> HermesResult<Self> {
        Ok(Self::try_from_pins(pins)?.with_strict(true))
    }

    /// Enable or disable rejection of descriptors without preconfigured pins.
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Construct a strict store from existing lowercase hexadecimal SHA-256 pins.
    #[must_use]
    pub fn from_pins_strict(pins: BTreeMap<String, String>) -> Self {
        Self::from_pins(pins).with_strict(true)
    }

    /// Whether this store rejects tools that lack a preconfigured pin.
    #[must_use]
    pub const fn is_strict(&self) -> bool {
        self.strict
    }

    fn require_pinned_if_strict(&self, name: &str) -> HermesResult<()> {
        if !self.strict {
            return Ok(());
        }
        if !self.lock()?.contains_key(name) {
            return Err(strict_pin_required(name));
        }
        Ok(())
    }

    /// Compute the canonical SHA-256 pin for a descriptor.
    pub fn descriptor_hash(descriptor: &McpToolDescriptor) -> HermesResult<String> {
        let canonical = serde_json::to_vec(&json!([
            descriptor.name,
            descriptor.description,
            descriptor.input_schema
        ]))?;
        Ok(hex::encode(Sha256::digest(canonical)))
    }

    /// Insert a first-seen pin or verify the descriptor against its existing pin.
    ///
    /// Any name, description, or schema mutation returns [`HermesError::Security`].
    pub fn pin_or_verify(&self, descriptor: &McpToolDescriptor) -> HermesResult<String> {
        validate_mcp_descriptor(descriptor)?;
        let actual = Self::descriptor_hash(descriptor)?;
        let mut pins = self.lock()?;
        if let Some(expected) = pins.get(&descriptor.name) {
            verify_hash(&descriptor.name, expected, &actual)?;
        } else if self.strict {
            return Err(strict_pin_required(&descriptor.name));
        } else if pins.len() >= MAX_MCP_PINS {
            return Err(pin_limit_exceeded());
        } else {
            pins.insert(descriptor.name.clone(), actual.clone());
        }
        Ok(actual)
    }

    /// Verify a descriptor against an already established pin.
    pub fn verify(&self, descriptor: &McpToolDescriptor) -> HermesResult<()> {
        let actual = Self::descriptor_hash(descriptor)?;
        let pins = self.lock()?;
        let expected = pins.get(&descriptor.name).ok_or_else(|| {
            HermesError::Security(format!(
                "MCP tool '{}' has no established pin",
                sanitize_mcp_error_text(&descriptor.name)
            ))
        })?;
        verify_hash(&descriptor.name, expected, &actual)
    }

    /// Verify every descriptor in a discovery result before exposing any of them.
    pub fn pin_all(&self, descriptors: &[McpToolDescriptor]) -> HermesResult<()> {
        self.pin_all_filtered(descriptors, None)
    }

    fn pin_all_filtered(
        &self,
        descriptors: &[McpToolDescriptor],
        allowed_tools: Option<&BTreeSet<String>>,
    ) -> HermesResult<()> {
        validate_discovered_names(descriptors)?;
        let mut batch = BTreeMap::new();
        for descriptor in descriptors {
            if allowed_tools.is_some_and(|allowed| !allowed.contains(&descriptor.name)) {
                continue;
            }
            validate_mcp_descriptor(descriptor)?;
            sanitize_mcp_name_segment(&descriptor.name, "tool")?;
            let actual = Self::descriptor_hash(descriptor)?;
            batch.insert(descriptor.name.clone(), actual);
        }
        let mut pins = self.lock()?;
        let mut new_pins = 0_usize;
        for (name, actual) in &batch {
            if let Some(expected) = pins.get(name) {
                verify_hash(name, expected, actual)?;
            } else if self.strict {
                return Err(strict_pin_required(name));
            } else {
                new_pins = new_pins.saturating_add(1);
            }
        }
        if pins.len().saturating_add(new_pins) > MAX_MCP_PINS {
            return Err(pin_limit_exceeded());
        }
        pins.extend(batch);
        Ok(())
    }

    /// Copy the established pins for persistence in configuration.
    pub fn snapshot(&self) -> HermesResult<BTreeMap<String, String>> {
        Ok(self.lock()?.clone())
    }

    fn lock(&self) -> HermesResult<std::sync::MutexGuard<'_, BTreeMap<String, String>>> {
        self.pins
            .lock()
            .map_err(|_| HermesError::Security("MCP tool pin store mutex is poisoned".to_owned()))
    }
}

fn strict_pin_required(name: &str) -> HermesError {
    HermesError::Security(format!(
        "MCP tool '{}' has no preconfigured pin while strict pinning is required",
        sanitize_mcp_error_text(name)
    ))
}

fn pin_limit_exceeded() -> HermesError {
    HermesError::Security(format!(
        "MCP tool pin store exceeds the {MAX_MCP_PINS}-pin limit"
    ))
}

fn validate_discovered_names(descriptors: &[McpToolDescriptor]) -> HermesResult<()> {
    let mut raw_names = HashSet::with_capacity(descriptors.len());
    for descriptor in descriptors {
        if !raw_names.insert(descriptor.name.as_str()) {
            return Err(HermesError::Security(format!(
                "MCP discovery returned duplicate tool name '{}'",
                sanitize_mcp_error_text(&descriptor.name)
            )));
        }
    }
    let mut sanitized_names = HashSet::with_capacity(descriptors.len());
    for descriptor in descriptors {
        if let Ok(sanitized) = sanitize_mcp_name_segment(&descriptor.name, "tool")
            && !sanitized_names.insert(sanitized.clone())
        {
            return Err(HermesError::Security(format!(
                "MCP discovery returned colliding sanitized tool name '{sanitized}' for '{}'",
                sanitize_mcp_error_text(&descriptor.name)
            )));
        }
    }
    Ok(())
}

fn parse_tools_list(result: Value) -> HermesResult<Vec<McpToolDescriptor>> {
    parse_tools_list_with_token(result, None)
}

fn parse_tools_list_with_token(
    result: Value,
    bearer_token: Option<&str>,
) -> HermesResult<Vec<McpToolDescriptor>> {
    let tools = match result {
        Value::Object(mut map) => match map.remove("tools") {
            Some(Value::Array(tools)) => tools,
            _ => {
                return Err(HermesError::Protocol(
                    "tools/list result has no 'tools' array".to_owned(),
                ));
            }
        },
        _ => {
            return Err(HermesError::Protocol(
                "tools/list result has no 'tools' array".to_owned(),
            ));
        }
    };
    if tools.len() > MAX_MCP_TOOLS {
        return Err(HermesError::Security(format!(
            "MCP tools/list returned {} tools; maximum is {MAX_MCP_TOOLS}",
            tools.len()
        )));
    }
    serde_json::from_value(Value::Array(tools))
        .map_err(|error| scrub_serialization_error(error.into(), bearer_token))
}

fn filter_allowed_discovered(
    descriptors: Vec<McpToolDescriptor>,
    allowed_tools: Option<&BTreeSet<String>>,
) -> Vec<McpToolDescriptor> {
    let Some(allowed_tools) = allowed_tools else {
        return descriptors;
    };
    let mut allowed = Vec::new();
    for descriptor in descriptors {
        if allowed_tools.contains(&descriptor.name) {
            allowed.push(descriptor);
        } else {
            tracing::debug!(
                tool = %sanitize_mcp_error_text(&descriptor.name),
                "skipping MCP tool outside configured allowlist"
            );
        }
    }
    allowed
}

fn ensure_tool_allowed(allowed_tools: Option<&BTreeSet<String>>, name: &str) -> HermesResult<()> {
    if allowed_tools.is_some_and(|allowed| !allowed.contains(name)) {
        return Err(HermesError::Security(format!(
            "MCP tool '{}' is not in the configured allowlist",
            sanitize_mcp_error_text(name)
        )));
    }
    Ok(())
}

fn pin_and_filter_discovered(
    pins: &ToolPinStore,
    descriptors: Vec<McpToolDescriptor>,
    allowed_tools: Option<&BTreeSet<String>>,
) -> HermesResult<Vec<McpToolDescriptor>> {
    pins.pin_all_filtered(&descriptors, allowed_tools)?;
    Ok(filter_allowed_discovered(descriptors, allowed_tools))
}

fn is_valid_pin_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

fn verify_hash(name: &str, expected: &str, actual: &str) -> HermesResult<()> {
    if expected != actual {
        return Err(HermesError::Security(format!(
            "MCP tool rug pull detected for '{}': descriptor SHA-256 changed from {} to {}",
            sanitize_mcp_error_text(name),
            sanitize_mcp_error_text(expected),
            sanitize_mcp_error_text(actual),
        )));
    }
    Ok(())
}

/// Async operations shared by HTTP and stdio MCP clients and their adapters.
#[async_trait]
pub trait McpClient: Send + Sync {
    /// Discover tools and verify their descriptor pins.
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>>;

    /// Discover tools for re-verification without inserting new pins into the store.
    async fn list_tools_unpinned(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        self.list_tools().await
    }

    /// Invoke a remote tool with a JSON arguments object.
    async fn call_tool(&self, name: &str, arguments: Value) -> HermesResult<Value>;

    /// Pin store associated with this client session.
    fn pin_store(&self) -> &Arc<ToolPinStore>;
}

/// Validated Client ID Metadata Document (CIMD) URL used as an MCP OAuth `client_id`.
///
/// `hermes-tools` cannot depend on `hermes-ecosystem` (the dependency runs the other
/// way), so this mirrors the ecosystem validator: absolute HTTPS, a document path, no
/// userinfo/query/fragment, no dot-segment traversal, and a public-only SSRF destination.
#[derive(Clone, PartialEq, Eq)]
pub struct McpCimdClientId {
    url: Url,
}

impl McpCimdClientId {
    /// Validate a CIMD metadata URL for use as an OAuth `client_id`.
    pub fn parse(raw: &str) -> HermesResult<Self> {
        if raw.is_empty() || raw.len() > MAX_MCP_CIMD_CLIENT_ID_URL_BYTES {
            return Err(HermesError::Validation(format!(
                "MCP OAuth client_id metadata URL must be 1..={MAX_MCP_CIMD_CLIENT_ID_URL_BYTES} bytes"
            )));
        }
        if raw
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
        {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not contain whitespace or control characters"
                    .to_owned(),
            ));
        }
        if raw.contains('\\') {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not contain backslashes".to_owned(),
            ));
        }
        let url = Url::parse(raw).map_err(|_| {
            HermesError::Validation(
                "MCP OAuth client_id metadata URL must be an absolute URL".to_owned(),
            )
        })?;
        if url.scheme() != "https" {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must use HTTPS".to_owned(),
            ));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not embed credentials".to_owned(),
            ));
        }
        if url.query().is_some() {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not contain a query string".to_owned(),
            ));
        }
        if url.fragment().is_some() {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not contain a fragment".to_owned(),
            ));
        }
        if url.path().is_empty() || url.path() == "/" {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must name a metadata document path".to_owned(),
            ));
        }
        if cimd_client_id_url_has_traversal(raw) {
            return Err(HermesError::Validation(
                "MCP OAuth client_id metadata URL must not contain dot-segment traversal"
                    .to_owned(),
            ));
        }
        SsrfPolicy::validate_url(url.as_str(), false).map_err(|_| {
            HermesError::Security(
                "MCP OAuth client_id metadata URL failed public HTTPS SSRF validation".to_owned(),
            )
        })?;
        Ok(Self { url })
    }

    /// Access the canonical metadata URL.
    #[must_use]
    pub fn as_str(&self) -> &str {
        self.url.as_str()
    }
}

impl std::fmt::Debug for McpCimdClientId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpCimdClientId")
            .field("url", &self.as_str())
            .finish()
    }
}

impl std::fmt::Display for McpCimdClientId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

fn cimd_client_id_url_has_traversal(raw: &str) -> bool {
    let Some((_scheme, remainder)) = raw.split_once("://") else {
        return true;
    };
    let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
    let path = &remainder[authority_end..];
    let path = path.split(['?', '#']).next().unwrap_or_default();
    path.split('/').any(|segment| {
        let normalized = segment.to_ascii_lowercase().replace("%2e", ".");
        matches!(normalized.as_str(), "." | "..")
            || normalized.contains("%2f")
            || normalized.contains("%5c")
            || normalized.contains("%252e")
            || normalized.contains("%252f")
            || normalized.contains("%255c")
            || normalized.contains(';')
    })
}

fn is_loopback_url(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

/// SSRF-validated HTTP JSON-RPC MCP client with DNS-address pinning.
pub struct McpHttpClient {
    endpoint: Url,
    allow_private: bool,
    pins: Arc<ToolPinStore>,
    allowed_tools: Option<BTreeSet<String>>,
    next_id: AtomicU64,
    bearer_token: Option<zeroize::Zeroizing<String>>,
    oauth_cimd_client_id: Option<McpCimdClientId>,
    secrets: Option<Arc<SecretScope>>,
}

impl std::fmt::Debug for McpHttpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpHttpClient")
            .field("endpoint", &sanitized_endpoint_for_output(&self.endpoint))
            .field("oauth_client_id", &self.oauth_client_id())
            .finish_non_exhaustive()
    }
}

impl McpHttpClient {
    /// Construct a client that refuses private and local HTTP destinations.
    ///
    /// SSRF validation and DNS resolution run before every request.
    pub fn new(endpoint: impl AsRef<str>) -> HermesResult<Self> {
        Self::build(endpoint.as_ref(), false)
    }

    /// Construct a client that permits a private endpoint, for loopback tests.
    ///
    /// DNS resolution still runs on a blocking worker before every request.
    pub fn new_allow_private(endpoint: impl AsRef<str>) -> HermesResult<Self> {
        Self::build(endpoint.as_ref(), true)
    }

    fn build(endpoint: &str, allow_private: bool) -> HermesResult<Self> {
        let endpoint = Url::parse(endpoint).map_err(|error| {
            HermesError::Validation(format!("invalid MCP HTTP endpoint: {error}"))
        })?;
        if !endpoint.username().is_empty() || endpoint.password().is_some() {
            return Err(HermesError::Validation(
                "MCP HTTP endpoint must not contain embedded credentials".to_owned(),
            ));
        }
        Ok(Self {
            endpoint,
            allow_private,
            pins: Arc::new(ToolPinStore::new()),
            allowed_tools: None,
            next_id: AtomicU64::new(1),
            bearer_token: None,
            oauth_cimd_client_id: None,
            secrets: None,
        })
    }

    /// Replace the session pin store, for example with persisted pins.
    #[must_use]
    pub fn with_pin_store(mut self, pins: Arc<ToolPinStore>) -> Self {
        self.pins = pins;
        self
    }

    /// Restrict discovery and invocation to exact remote tool names; `None` allows every tool.
    #[must_use]
    pub fn with_allowed_tools(mut self, allowed_tools: Option<BTreeSet<String>>) -> Self {
        self.allowed_tools = allowed_tools;
        self
    }

    /// Attach a zeroized bearer credential to every MCP HTTP request.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(zeroize::Zeroizing::new(token.into()));
        self
    }

    /// Attach the secret scope used to redact HTTP transport errors.
    #[must_use]
    pub fn with_secret_scope(mut self, secrets: Arc<SecretScope>) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Attach a validated CIMD `client_id` metadata URL to this HTTP transport.
    ///
    /// The URL is public OAuth client identity, never a secret. It is refused on a
    /// non-HTTPS endpoint unless the endpoint is loopback HTTP with private access
    /// explicitly enabled, matching the bearer-token transport rule.
    pub fn with_cimd_client_id(
        mut self,
        client_id_metadata_url: impl AsRef<str>,
    ) -> HermesResult<Self> {
        let client_id = McpCimdClientId::parse(client_id_metadata_url.as_ref())?;
        let loopback_plaintext = self.allow_private
            && self.endpoint.scheme() == "http"
            && is_loopback_url(&self.endpoint);
        if self.endpoint.scheme() != "https" && !loopback_plaintext {
            return Err(HermesError::Validation(
                "refusing to attach an MCP OAuth client_id to a non-HTTPS endpoint (only loopback HTTP is permitted when private access is allowed)"
                    .to_owned(),
            ));
        }
        self.oauth_cimd_client_id = Some(client_id);
        Ok(self)
    }

    /// Validated CIMD client identity attached to this transport, if any.
    #[must_use]
    pub fn cimd_client_id(&self) -> Option<&McpCimdClientId> {
        self.oauth_cimd_client_id.as_ref()
    }

    /// CIMD metadata URL this transport presents as its OAuth `client_id`, if any.
    #[must_use]
    pub fn oauth_client_id(&self) -> Option<&str> {
        self.oauth_cimd_client_id
            .as_ref()
            .map(McpCimdClientId::as_str)
    }

    /// Retain the legacy SSE selector; response framing follows `Content-Type`.
    #[must_use]
    pub fn with_sse(self, _enabled: bool) -> Self {
        self
    }

    /// Configured remote endpoint, validated before every request.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }

    /// Session pin store used by this client.
    #[must_use]
    pub fn pins(&self) -> &Arc<ToolPinStore> {
        &self.pins
    }

    /// Discover tools and verify every returned descriptor.
    pub async fn tools_list(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        <Self as McpClient>::list_tools(self).await
    }

    /// Invoke a remote MCP tool.
    pub async fn tools_call(&self, name: &str, arguments: Value) -> HermesResult<Value> {
        <Self as McpClient>::call_tool(self, name, arguments).await
    }

    async fn request(&self, method: &str, params: Value) -> HermesResult<Value> {
        let bearer = self.bearer_token.as_deref().map(String::as_str);
        let secrets = self.secrets.as_deref();
        let allows_plaintext = self.allow_private
            && is_loopback_url(&self.endpoint)
            && self.endpoint.scheme() == "http";
        if bearer.is_some() && self.endpoint.scheme() != "https" && !allows_plaintext {
            return Err(HermesError::Validation(
                "refusing to send MCP bearer token over a non-HTTPS endpoint (only loopback HTTP is permitted when private access is allowed)"
                    .to_owned(),
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = JsonRpcRequest::new(id, method, params);
        let (validated_url, pinned_addrs) = crate::web_tools::resolve_and_validate_url_bounded(
            self.endpoint.as_str().to_owned(),
            self.allow_private,
        )
        .await?;
        if bearer.is_some()
            && validated_url.scheme() != "https"
            && (pinned_addrs.is_empty()
                || !pinned_addrs
                    .iter()
                    .all(|addr| addr.ip().to_canonical().is_loopback()))
        {
            return Err(HermesError::Validation(
                "refusing to send MCP bearer token over a non-HTTPS endpoint (resolved address is not loopback)"
                    .to_owned(),
            ));
        }
        let client = http_client(&validated_url, &pinned_addrs)?;
        let mut request_builder = client
            .post(validated_url)
            .header(
                reqwest::header::ACCEPT,
                "application/json, text/event-stream",
            )
            .json(&request);
        if let Some(token) = bearer {
            request_builder =
                request_builder.header(reqwest::header::AUTHORIZATION, format!("Bearer {token}"));
        }
        let response = request_builder
            .send()
            .await
            .map_err(|err| http_error(err, secrets, bearer))?;
        if response.status().is_redirection() {
            return Err(HermesError::Security(
                "MCP HTTP server returned a redirect; refusing to follow it with credentials"
                    .to_owned(),
            ));
        }
        let response = response
            .error_for_status()
            .map_err(|err| http_error(err, secrets, bearer))?;
        let response: JsonRpcResponse = read_http_json(response, Some(id), bearer, secrets).await?;
        response.into_result_with_token(id, bearer)
    }
}

#[async_trait]
impl McpClient for McpHttpClient {
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let bearer_token = self.bearer_token.as_deref().map(String::as_str);
        let descriptors =
            parse_tools_list_with_token(self.request("tools/list", json!({})).await?, bearer_token)
                .map_err(|error| scrub_serialization_error(error, bearer_token))?;
        pin_and_filter_discovered(&self.pins, descriptors, self.allowed_tools.as_ref())
    }

    async fn list_tools_unpinned(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let bearer_token = self.bearer_token.as_deref().map(String::as_str);
        let descriptors =
            parse_tools_list_with_token(self.request("tools/list", json!({})).await?, bearer_token)
                .map_err(|error| scrub_serialization_error(error, bearer_token))?;
        validate_discovered_names(&descriptors)?;
        Ok(filter_allowed_discovered(
            descriptors,
            self.allowed_tools.as_ref(),
        ))
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> HermesResult<Value> {
        if !arguments.is_object() {
            return Err(HermesError::Validation(
                "MCP tool arguments must be a JSON object".to_owned(),
            ));
        }
        if name.trim().is_empty() {
            return Err(HermesError::Validation(
                "MCP tool name must not be empty".to_owned(),
            ));
        }
        ensure_tool_allowed(self.allowed_tools.as_ref(), name)?;
        self.pins.require_pinned_if_strict(name)?;
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
            .await
    }

    fn pin_store(&self) -> &Arc<ToolPinStore> {
        &self.pins
    }
}

/// Persistent newline-delimited JSON-RPC MCP client over a child process.
pub struct McpStdioClient {
    command: String,
    args: Vec<String>,
    environment: BTreeMap<String, zeroize::Zeroizing<String>>,
    pins: Arc<ToolPinStore>,
    allowed_tools: Option<BTreeSet<String>>,
    timeout: Duration,
    next_id: AtomicU64,
    session: tokio::sync::Mutex<Option<StdioSession>>,
}

impl std::fmt::Debug for McpStdioClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpStdioClient")
            .field("command", &self.command)
            .field("args", &self.args)
            .finish_non_exhaustive()
    }
}

struct StdioSession {
    child: Child,
    pgid: Option<u32>,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for StdioSession {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            self.pgid = None;
            return;
        }
        hermes_terminal::kill_optional_process_group(self.pgid.take());
        let _ = self.child.start_kill();
    }
}

impl McpStdioClient {
    /// Construct a stdio client; the process starts on its first request.
    #[must_use]
    pub fn new(command: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            command: command.into(),
            args,
            environment: BTreeMap::new(),
            pins: Arc::new(ToolPinStore::new()),
            allowed_tools: None,
            timeout: Duration::from_secs(MCP_REQUEST_TIMEOUT_SECS),
            next_id: AtomicU64::new(1),
            session: tokio::sync::Mutex::new(None),
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Pass selected credentials to the child process environment, never argv.
    #[must_use]
    pub fn with_environment(
        mut self,
        environment: BTreeMap<String, zeroize::Zeroizing<String>>,
    ) -> Self {
        self.environment = environment;
        self
    }

    /// Replace the session pin store.
    #[must_use]
    pub fn with_pin_store(mut self, pins: Arc<ToolPinStore>) -> Self {
        self.pins = pins;
        self
    }

    /// Restrict discovery and invocation to exact remote tool names; `None` allows every tool.
    #[must_use]
    pub fn with_allowed_tools(mut self, allowed_tools: Option<BTreeSet<String>>) -> Self {
        self.allowed_tools = allowed_tools;
        self
    }

    /// Session pin store used by this client.
    #[must_use]
    pub fn pins(&self) -> &Arc<ToolPinStore> {
        &self.pins
    }

    /// Discover tools over stdio and verify every returned descriptor.
    pub async fn tools_list(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        <Self as McpClient>::list_tools(self).await
    }

    /// Invoke a remote MCP tool over stdio.
    pub async fn tools_call(&self, name: &str, arguments: Value) -> HermesResult<Value> {
        <Self as McpClient>::call_tool(self, name, arguments).await
    }

    fn spawn(&self) -> HermesResult<StdioSession> {
        if self.command.trim().is_empty() {
            return Err(HermesError::Validation(
                "MCP stdio command must not be empty".to_owned(),
            ));
        }
        for (key, value) in &self.environment {
            validate_env_entry(key, value.as_str())
                .map_err(|reason| HermesError::Validation(format!("MCP stdio {reason}")))?;
            if is_dangerous_env_key(key) {
                return Err(HermesError::Validation(format!(
                    "MCP stdio environment variable '{key}' is not allowed"
                )));
            }
            if value.as_str().chars().any(char::is_control) {
                return Err(HermesError::Validation(format!(
                    "MCP stdio environment variable '{key}' contains a control character"
                )));
            }
        }
        let mut process = Command::new(&self.command);
        process.args(&self.args).env_clear();
        for key in MCP_STDIO_INHERITED_ENV {
            if let Some(value) = std::env::var_os(key) {
                process.env(key, value);
            }
        }
        process.envs(
            self.environment
                .iter()
                .map(|(key, value)| (key, value.as_str())),
        );
        #[cfg(unix)]
        process.process_group(0);
        let mut child = process
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|error| {
                HermesError::Tool(format!(
                    "cannot start MCP stdio command '{}': {}",
                    sanitize_mcp_error_text(&self.command),
                    sanitize_mcp_error_text(&error.to_string()),
                ))
            })?;
        let pgid = if cfg!(unix) { child.id() } else { None };
        let Some(stdin) = child.stdin.take() else {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                hermes_terminal::kill_optional_process_group(pgid);
            }
            return Err(HermesError::Protocol(
                "MCP child process has no piped stdin".to_owned(),
            ));
        };
        let Some(stdout) = child.stdout.take() else {
            if !matches!(child.try_wait(), Ok(Some(_))) {
                hermes_terminal::kill_optional_process_group(pgid);
            }
            return Err(HermesError::Protocol(
                "MCP child process has no piped stdout".to_owned(),
            ));
        };
        Ok(StdioSession {
            child,
            pgid,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    async fn request(&self, method: &str, params: Value) -> HermesResult<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = JsonRpcRequest::new(id, method, params);
        let mut encoded = serde_json::to_vec(&request)?;
        encoded.push(b'\n');
        let mut guard = self.session.lock().await;
        let mut session = match guard.take() {
            Some(session) => session,
            None => self.spawn()?,
        };
        let response = stdio_round_trip(&mut session, &encoded, id, self.timeout).await?;
        let result = response.into_result(id)?;
        *guard = Some(session);
        Ok(result)
    }
}

const MAX_STDIO_NOTIFICATIONS: usize = 256;
const MAX_STDIO_EXCHANGE_BYTES: usize = MAX_MCP_RESPONSE_BYTES * 8;

fn is_jsonrpc_notification(value: &Value) -> bool {
    value.as_object().is_some_and(|object| {
        !object.contains_key("id") && object.get("method").and_then(Value::as_str).is_some()
    })
}

async fn stdio_round_trip(
    session: &mut StdioSession,
    encoded: &[u8],
    expected_id: u64,
    timeout: Duration,
) -> HermesResult<JsonRpcResponse> {
    tokio::time::timeout(timeout, async {
        session.stdin.write_all(encoded).await?;
        session.stdin.flush().await?;
        let mut line = Vec::new();
        let mut skipped_lines = 0_usize;
        let mut total_bytes = 0_usize;
        loop {
            line.clear();
            let mut bounded = (&mut session.stdout).take((MAX_MCP_RESPONSE_BYTES + 1) as u64);
            let read = bounded.read_until(b'\n', &mut line).await?;
            if read == 0 {
                return Err(HermesError::Protocol(
                    "MCP stdio server closed stdout".to_owned(),
                ));
            }
            if line.len() > MAX_MCP_RESPONSE_BYTES {
                return Err(HermesError::Protocol(format!(
                    "MCP stdio response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
                )));
            }
            total_bytes = total_bytes.saturating_add(line.len());
            if total_bytes > MAX_STDIO_EXCHANGE_BYTES {
                return Err(HermesError::Protocol(format!(
                    "MCP stdio exchange exceeds {MAX_STDIO_EXCHANGE_BYTES} bytes"
                )));
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                skipped_lines = skipped_lines.saturating_add(1);
            } else {
                let value: Value = serde_json::from_slice(&line)?;
                if !is_jsonrpc_notification(&value) {
                    let response: JsonRpcResponse = serde_json::from_value(value)?;
                    if response.id != json!(expected_id) {
                        return Err(HermesError::Protocol(format!(
                            "MCP response id {} does not match request id {expected_id}",
                            sanitize_mcp_error_text(&response.id.to_string())
                        )));
                    }
                    return Ok(response);
                }
                skipped_lines = skipped_lines.saturating_add(1);
            }
            if skipped_lines > MAX_STDIO_NOTIFICATIONS {
                return Err(HermesError::Protocol(format!(
                    "MCP stdio notification limit of {MAX_STDIO_NOTIFICATIONS} lines exceeded"
                )));
            }
        }
    })
    .await
    .map_err(|_| HermesError::Timeout("MCP stdio request timed out".to_owned()))?
}

#[async_trait]
impl McpClient for McpStdioClient {
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let descriptors = parse_tools_list(self.request("tools/list", json!({})).await?)?;
        pin_and_filter_discovered(&self.pins, descriptors, self.allowed_tools.as_ref())
    }

    async fn list_tools_unpinned(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let descriptors = parse_tools_list(self.request("tools/list", json!({})).await?)?;
        validate_discovered_names(&descriptors)?;
        Ok(filter_allowed_discovered(
            descriptors,
            self.allowed_tools.as_ref(),
        ))
    }

    async fn call_tool(&self, name: &str, arguments: Value) -> HermesResult<Value> {
        if !arguments.is_object() {
            return Err(HermesError::Validation(
                "MCP tool arguments must be a JSON object".to_owned(),
            ));
        }
        if name.trim().is_empty() {
            return Err(HermesError::Validation(
                "MCP tool name must not be empty".to_owned(),
            ));
        }
        ensure_tool_allowed(self.allowed_tools.as_ref(), name)?;
        self.pins.require_pinned_if_strict(name)?;
        self.request("tools/call", json!({"name": name, "arguments": arguments}))
            .await
    }

    fn pin_store(&self) -> &Arc<ToolPinStore> {
        &self.pins
    }
}

/// Adapt a pinned remote MCP descriptor to Hermes's [`Tool`] interface.
pub struct McpToolAdapter {
    descriptor: McpToolDescriptor,
    exposed_name: String,
    client: Arc<dyn McpClient>,
}

impl std::fmt::Debug for McpToolAdapter {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpToolAdapter")
            .field("descriptor", &self.descriptor)
            .finish_non_exhaustive()
    }
}

impl McpToolAdapter {
    /// Construct an adapter and establish or verify the descriptor pin.
    pub fn new(client: Arc<dyn McpClient>, descriptor: McpToolDescriptor) -> HermesResult<Self> {
        validate_mcp_descriptor(&descriptor)?;
        validate_unnamespaced_mcp_tool_name(&descriptor.name)?;
        client.pin_store().pin_or_verify(&descriptor)?;
        Ok(Self {
            exposed_name: descriptor.name.clone(),
            descriptor,
            client,
        })
    }

    /// Sanitize an MCP server name segment, collapsing consecutive `_` runs so `__` stays
    /// strictly reserved as the delimiter between `mcp`, `<server>`, and `<tool>`.
    pub fn sanitize_server_segment(server_name: &str) -> HermesResult<String> {
        sanitize_mcp_name_segment(server_name, "server")
    }

    /// Construct an adapter with a provider-safe server-qualified external name (`<= 64` bytes).
    pub fn new_namespaced(
        client: Arc<dyn McpClient>,
        server_name: &str,
        descriptor: McpToolDescriptor,
    ) -> HermesResult<Self> {
        validate_mcp_descriptor(&descriptor)?;
        let server = sanitize_mcp_name_segment(server_name, "server")?;
        let tool = sanitize_mcp_name_segment(&descriptor.name, "tool")?;
        let exposed_name = format!("mcp__{server}__{tool}");
        if exposed_name.len() > MAX_MCP_EXPOSED_NAME_BYTES {
            return Err(HermesError::Validation(format!(
                "MCP exposed tool name exceeds {MAX_MCP_EXPOSED_NAME_BYTES}-character provider limit"
            )));
        }
        client.pin_store().pin_or_verify(&descriptor)?;
        Ok(Self {
            descriptor,
            exposed_name,
            client,
        })
    }

    /// Descriptor captured when the adapter was constructed.
    #[must_use]
    pub fn descriptor(&self) -> &McpToolDescriptor {
        &self.descriptor
    }

    fn revalidate(&self) -> HermesResult<()> {
        self.client.pin_store().verify(&self.descriptor)
    }
}

pub(crate) const fn is_dangerous_invisible(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}'
            | '\u{e0000}'..='\u{e007f}'
    )
}

fn validate_unnamespaced_mcp_tool_name(name: &str) -> HermesResult<()> {
    if name.trim().is_empty()
        || name.len() > MAX_MCP_RAW_NAME_BYTES
        || name.len() > MAX_MCP_EXPOSED_NAME_BYTES
    {
        return Err(HermesError::Validation(format!(
            "MCP tool name must be 1..={MAX_MCP_EXPOSED_NAME_BYTES} bytes"
        )));
    }
    if name.chars().any(|character| {
        character.is_control() || character.is_whitespace() || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(
            "MCP tool name must not contain whitespace, control, or invisible formatting characters"
                .to_owned(),
        ));
    }
    // Reject both direct builtin names and canonical upstream aliases such as
    // `patch`, `Patch`, or `EXECUTE_CODE` so an MCP server cannot shadow a
    // builtin through its alias. The alias lookup is case-insensitive because
    // `CANONICAL_TOOL_ALIASES` keys are lowercase. The deferred discovery
    // meta-tools are rejected the same way so they can never be shadowed by a
    // remote server.
    let lowercased = name.to_ascii_lowercase();
    if RESERVED_BUILTIN_TOOL_NAMES
        .iter()
        .any(|reserved| reserved.eq_ignore_ascii_case(name))
        || crate::registry::is_tool_alias(&lowercased)
        || RESERVED_BUILTIN_TOOL_NAMES.iter().any(|reserved| {
            reserved.eq_ignore_ascii_case(crate::registry::canonical_tool_name(&lowercased))
        })
        || lowercased == crate::deferred::TOOL_SEARCH_NAME
        || lowercased == crate::deferred::TOOL_CALL_NAME
    {
        return Err(HermesError::Validation(format!(
            "MCP tool name '{name}' conflicts with a reserved built-in tool"
        )));
    }
    Ok(())
}

fn validate_mcp_descriptor(descriptor: &McpToolDescriptor) -> HermesResult<()> {
    if descriptor.name.trim().is_empty() || descriptor.name.len() > MAX_MCP_RAW_NAME_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP tool descriptor name must be 1..={MAX_MCP_RAW_NAME_BYTES} bytes"
        )));
    }
    if descriptor.name.chars().any(|character| {
        character.is_control() || character.is_whitespace() || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(
            "MCP tool descriptor name must not contain whitespace, control, or invisible formatting characters"
                .to_owned(),
        ));
    }
    if descriptor.description.len() > MAX_MCP_DESCRIPTION_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP tool description exceeds {MAX_MCP_DESCRIPTION_BYTES} bytes"
        )));
    }
    if descriptor.description.chars().any(|character| {
        (character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
            || is_dangerous_invisible(character)
    }) {
        return Err(HermesError::Validation(
            "MCP tool description must not contain non-whitespace control or invisible formatting characters"
                .to_owned(),
        ));
    }
    if !descriptor.input_schema.is_object() {
        return Err(HermesError::Validation(
            "MCP tool input schema must be a JSON object".to_owned(),
        ));
    }
    if descriptor
        .input_schema
        .get("type")
        .is_some_and(|value| value.as_str() != Some("object"))
    {
        return Err(HermesError::Validation(
            "MCP tool input schema type must be 'object' when present".to_owned(),
        ));
    }
    if let Some(required) = descriptor.input_schema.get("required")
        && required
            .as_array()
            .is_none_or(|items| items.iter().any(|item| !item.is_string()))
    {
        return Err(HermesError::Validation(
            "MCP tool input schema 'required' must be an array of strings when present".to_owned(),
        ));
    }
    if descriptor
        .input_schema
        .get("properties")
        .is_some_and(|value| !value.is_object())
    {
        return Err(HermesError::Validation(
            "MCP tool input schema 'properties' must be a JSON object when present".to_owned(),
        ));
    }
    bounded_compact_json(
        &descriptor.input_schema,
        MAX_MCP_SCHEMA_BYTES,
        "MCP tool input schema",
    )
    .map_err(|_| {
        HermesError::Validation(format!(
            "MCP tool input schema exceeds {MAX_MCP_SCHEMA_BYTES} bytes"
        ))
    })?;
    Ok(())
}

/// Validate MCP tool arguments against the enforced JSON Schema subset:
///
/// - Top-level `args` must be a JSON object (`type: "object"`).
/// - `required` (array of strings): every listed field must be present.
/// - `additionalProperties: false` (boolean only; schema-valued forms are not
///   evaluated): rejects keys not declared in `properties`.
/// - `properties.<field>.type` (a JSON Schema primitive type string or an array
///   of type strings): checks the top-level value's JSON kind against one of the
///   declared types (`"integer"` requires an exact `i64`/`u64`).
///
/// Richer JSON Schema keywords (`pattern`, `enum`, `min*`/`max*`, `format`,
/// `oneOf`/`anyOf`/`allOf`, `$ref`, and nested schemas) are intentionally not
/// enforced client-side.
fn validate_mcp_arguments(descriptor: &McpToolDescriptor, args: &Value) -> HermesResult<()> {
    let args_obj = args.as_object().ok_or_else(|| {
        HermesError::Validation("MCP tool arguments must be a JSON object".to_owned())
    })?;
    if let Some(required_value) = descriptor.input_schema.get("required") {
        let required = required_value.as_array().ok_or_else(|| {
            HermesError::Validation(
                "MCP tool input schema 'required' must be an array of strings when present"
                    .to_owned(),
            )
        })?;
        for item in required {
            let field = item.as_str().ok_or_else(|| {
                HermesError::Validation(
                    "MCP tool input schema 'required' must be an array of strings when present"
                        .to_owned(),
                )
            })?;
            if !args_obj.contains_key(field) {
                return Err(HermesError::Validation(format!(
                    "MCP tool arguments are missing required field '{}'",
                    sanitize_mcp_error_text(field)
                )));
            }
        }
    }
    if descriptor.input_schema.get("additionalProperties") == Some(&Value::Bool(false)) {
        let unknown = match descriptor.input_schema.get("properties") {
            None => args_obj.keys().min(),
            Some(Value::Object(properties)) => args_obj
                .keys()
                .filter(|name| !properties.contains_key(*name))
                .min(),
            Some(_) => {
                return Err(HermesError::Validation(
                    "MCP tool input schema 'properties' must be a JSON object when present"
                        .to_owned(),
                ));
            }
        };
        if let Some(unknown) = unknown {
            return Err(HermesError::Validation(format!(
                "MCP tool arguments contain unknown field '{}'",
                sanitize_mcp_error_text(unknown)
            )));
        }
    }
    if let Some(Value::Object(properties)) = descriptor.input_schema.get("properties") {
        for (field, value) in args_obj {
            if let Some(expected_type) = properties.get(field).and_then(|schema| schema.get("type"))
            {
                let matches = match expected_type {
                    Value::String(expected) => matches_json_schema_type(value, expected),
                    Value::Array(types) => types
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|expected| matches_json_schema_type(value, expected)),
                    _ => true,
                };
                if !matches {
                    let expected = match expected_type {
                        Value::String(expected) => expected.clone(),
                        other => other.to_string(),
                    };
                    return Err(HermesError::Validation(format!(
                        "MCP tool argument '{}' must be of type '{}'",
                        sanitize_mcp_error_text(field),
                        sanitize_mcp_error_text(&expected),
                    )));
                }
            }
        }
    }
    Ok(())
}

fn matches_json_schema_type(value: &Value, expected: &str) -> bool {
    match expected {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    }
}

fn sanitize_mcp_name_segment(raw: &str, segment: &str) -> HermesResult<String> {
    if raw.is_empty()
        || raw.len() > MAX_MCP_RAW_NAME_BYTES
        || raw
            .chars()
            .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(format!(
            "MCP {segment} name must be 1..={MAX_MCP_RAW_NAME_BYTES} bytes with no whitespace or control characters"
        )));
    }
    let mut sanitized = String::with_capacity(raw.len());
    let mut prev_underscore = false;
    for character in raw.chars() {
        let mapped = if character.is_ascii_alphanumeric() || character == '-' {
            prev_underscore = false;
            character
        } else {
            if prev_underscore {
                continue;
            }
            prev_underscore = true;
            '_'
        };
        sanitized.push(mapped);
    }
    let sanitized = sanitized.trim_matches('_');
    if sanitized.is_empty() {
        return Err(HermesError::Validation(format!(
            "MCP {segment} name has no provider-safe characters"
        )));
    }
    Ok(sanitized.to_owned())
}

#[async_trait]
impl Tool for McpToolAdapter {
    fn name(&self) -> &str {
        &self.exposed_name
    }

    fn description(&self) -> &str {
        &self.descriptor.description
    }

    fn toolset(&self) -> &str {
        "mcp"
    }

    fn parameters_schema(&self) -> Value {
        self.descriptor.input_schema.clone()
    }

    async fn execute(&self, args: Value, _ctx: &ToolContext) -> HermesResult<ToolResult> {
        validate_mcp_arguments(&self.descriptor, &args)?;
        self.revalidate()?;
        let descriptors = self.client.list_tools_unpinned().await?;
        let current = descriptors
            .iter()
            .find(|descriptor| descriptor.name == self.descriptor.name)
            .ok_or_else(|| {
                HermesError::Security(format!(
                    "MCP tool '{}' disappeared during the session",
                    sanitize_mcp_error_text(&self.descriptor.name)
                ))
            })?;
        validate_mcp_descriptor(current)?;
        self.client.pin_store().verify(current)?;
        if current != &self.descriptor {
            return Err(HermesError::Security(format!(
                "MCP tool '{}' descriptor changed during the session",
                sanitize_mcp_error_text(&self.descriptor.name)
            )));
        }
        let result = self.client.call_tool(&self.descriptor.name, args).await?;
        Ok(ToolResult::ok(bounded_compact_json(
            &result,
            MAX_MCP_RESPONSE_BYTES,
            "MCP tool result",
        )?))
    }
}

fn http_client(validated_url: &Url, pinned_addrs: &[std::net::SocketAddr]) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy();
    if let Some(url::Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, pinned_addrs);
    }
    builder
        .timeout(Duration::from_secs(MCP_REQUEST_TIMEOUT_SECS))
        .build()
        .map_err(|error| {
            HermesError::Tool(format!(
                "cannot build MCP HTTP client: {}",
                error.without_url()
            ))
        })
}

async fn read_http_json<T>(
    response: Response,
    expected_id: Option<u64>,
    bearer_token: Option<&str>,
    secrets: Option<&SecretScope>,
) -> HermesResult<T>
where
    T: serde::de::DeserializeOwned,
{
    let event_stream = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|media| media.trim().eq_ignore_ascii_case("text/event-stream"))
        });
    if response
        .content_length()
        .is_some_and(|length| length > MAX_MCP_RESPONSE_BYTES as u64)
    {
        return Err(HermesError::Protocol(format!(
            "MCP HTTP response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
        )));
    }
    if event_stream {
        return read_http_sse_json(response, expected_id, bearer_token, secrets).await;
    }
    let mut response = response;
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| http_error(err, secrets, bearer_token))?
    {
        if bytes.len().saturating_add(chunk.len()) > MAX_MCP_RESPONSE_BYTES {
            return Err(HermesError::Protocol(format!(
                "MCP HTTP response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&bytes)
        .map_err(|err| scrub_serialization_error(err.into(), bearer_token))
}

const MAX_SSE_SKIPPED_EVENTS: usize = 256;
const MAX_SSE_DATA_LINES: usize = 4096;

#[derive(Default)]
struct SseEventDecoder {
    pending_line: Vec<u8>,
    data_lines: Vec<String>,
    pending_cr: bool,
}

impl SseEventDecoder {
    fn next_payload(&mut self, chunk: &[u8], offset: &mut usize) -> HermesResult<Option<String>> {
        while let Some(&byte) = chunk.get(*offset) {
            *offset = (*offset).saturating_add(1);
            if self.pending_cr {
                self.pending_cr = false;
                if byte == b'\n' {
                    continue;
                }
            }
            if byte == b'\r' {
                self.pending_cr = true;
                if let Some(payload) = self.finish_line()? {
                    return Ok(Some(payload));
                }
            } else if byte == b'\n' {
                if let Some(payload) = self.finish_line()? {
                    return Ok(Some(payload));
                }
            } else {
                self.pending_line.push(byte);
            }
        }
        Ok(None)
    }

    fn finish_eof(&mut self) -> HermesResult<Option<String>> {
        if !self.pending_line.is_empty() {
            let _ = self.finish_line()?;
        }
        Ok(self.flush_event())
    }

    fn finish_line(&mut self) -> HermesResult<Option<String>> {
        let line = std::mem::take(&mut self.pending_line);
        if line.is_empty() {
            return Ok(self.flush_event());
        }
        let line = String::from_utf8(line)
            .map_err(|_| HermesError::Protocol("MCP SSE response is not valid UTF-8".to_owned()))?;
        if (line.starts_with("data:") || line == "data")
            && self.data_lines.len() >= MAX_SSE_DATA_LINES
        {
            return Err(HermesError::Protocol(format!(
                "MCP SSE event data line limit of {MAX_SSE_DATA_LINES} exceeded"
            )));
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let value = rest.strip_prefix(' ').unwrap_or(rest);
            self.data_lines.push(value.to_owned());
        } else if line == "data" {
            self.data_lines.push(String::new());
        }
        Ok(None)
    }

    fn flush_event(&mut self) -> Option<String> {
        if self.data_lines.is_empty() {
            return None;
        }
        let payload = self.data_lines.join("\n");
        self.data_lines.clear();
        let trimmed = payload.trim();
        if trimmed.is_empty() || trimmed == "[DONE]" {
            return None;
        }
        Some(payload)
    }
}

fn match_sse_payload<T>(payload: &str, expected_id: Option<u64>) -> HermesResult<Option<T>>
where
    T: serde::de::DeserializeOwned,
{
    let value: Value = serde_json::from_str(payload)?;
    if let Some(id) = expected_id
        && value.get("id").and_then(Value::as_u64) != Some(id)
    {
        return Ok(None);
    }
    Ok(Some(serde_json::from_value(value)?))
}

fn match_sse_payload_bounded<T>(
    payload: &str,
    expected_id: Option<u64>,
    skipped_events: &mut usize,
) -> HermesResult<Option<T>>
where
    T: serde::de::DeserializeOwned,
{
    let parsed = match_sse_payload(payload, expected_id)?;
    if parsed.is_some() {
        return Ok(parsed);
    }
    *skipped_events = (*skipped_events).saturating_add(1);
    if *skipped_events > MAX_SSE_SKIPPED_EVENTS {
        return Err(HermesError::Protocol(format!(
            "MCP SSE skipped event limit of {MAX_SSE_SKIPPED_EVENTS} exceeded"
        )));
    }
    Ok(None)
}

async fn read_http_sse_json<T>(
    mut response: Response,
    expected_id: Option<u64>,
    bearer_token: Option<&str>,
    secrets: Option<&SecretScope>,
) -> HermesResult<T>
where
    T: serde::de::DeserializeOwned,
{
    let mut decoder = SseEventDecoder::default();
    let mut total_bytes = 0_usize;
    let mut skipped_events = 0_usize;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|err| http_error(err, secrets, bearer_token))?
    {
        total_bytes = total_bytes.saturating_add(chunk.len());
        if total_bytes > MAX_MCP_RESPONSE_BYTES {
            return Err(HermesError::Protocol(format!(
                "MCP HTTP response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
            )));
        }
        let mut offset = 0_usize;
        while let Some(payload) = decoder.next_payload(&chunk, &mut offset)? {
            if let Some(parsed) =
                match_sse_payload_bounded(&payload, expected_id, &mut skipped_events)
                    .map_err(|err| scrub_serialization_error(err, bearer_token))?
            {
                return Ok(parsed);
            }
        }
    }
    if let Some(payload) = decoder.finish_eof()?
        && let Some(parsed) = match_sse_payload_bounded(&payload, expected_id, &mut skipped_events)
            .map_err(|err| scrub_serialization_error(err, bearer_token))?
    {
        return Ok(parsed);
    }
    match expected_id {
        Some(id) => Err(HermesError::Protocol(format!(
            "MCP SSE response closed without a matching event for request id {id}"
        ))),
        None => Err(HermesError::Protocol(
            "MCP SSE response has no JSON data event".to_owned(),
        )),
    }
}

fn scrub_serialization_error(error: HermesError, bearer_token: Option<&str>) -> HermesError {
    match error {
        HermesError::Serialization(message) => {
            HermesError::Serialization(sanitize_mcp_error_text_with_token(&message, bearer_token))
        }
        other => other,
    }
}

fn redact_http_error_url(detail: &mut String, url: &Url) {
    *detail = detail.replace(url.as_str(), "[REDACTED_URL]");
    if let Some(query) = url.query().filter(|query| !query.is_empty()) {
        *detail = detail.replace(query, "[REDACTED_QUERY]");
    }
    if let Some(password) = url.password().filter(|password| !password.is_empty()) {
        *detail = detail.replace(password, "[REDACTED]");
    }
}

fn http_error(
    error: reqwest::Error,
    secrets: Option<&SecretScope>,
    bearer_token: Option<&str>,
) -> HermesError {
    let url = error.url().cloned();
    let mut detail = error.without_url().to_string();
    if let Some(url) = url.as_ref() {
        redact_http_error_url(&mut detail, url);
    }
    let detail = Redactor::redact_text(&scrub_bearer_token(&detail, bearer_token), secrets);
    let detail = sanitize_mcp_error_text(&detail);
    HermesError::Tool(format!("MCP HTTP request failed: {detail}"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn json_rpc_errors_are_redacted_sanitized_and_truncated() {
        let response = JsonRpcResponse {
            jsonrpc: "2.0".to_owned(),
            id: json!(9),
            result: None,
            error: Some(JsonRpcError {
                code: -32_000,
                message: "failed\r\n\x1b[31m token = synthetic-mcp-token-123".to_owned(),
                data: Some(json!({
                    "detail": "x".repeat(400),
                    "api_key": "synthetic-json-rpc-key-123"
                })),
            }),
        };

        let rendered = response.into_result(9).unwrap_err().to_string();
        assert!(!rendered.contains("synthetic-mcp-token-123"));
        assert!(!rendered.contains("synthetic-json-rpc-key-123"));
        assert!(!rendered.contains(&"x".repeat(301)));
        assert!(rendered.contains("[REDACTED]"));
        assert!(
            !rendered
                .chars()
                .any(|character| matches!(character, '\r' | '\n' | '\x1b'))
        );
    }

    #[test]
    fn mcp_name_sanitization_collapses_underscores_rejects_controls_and_caps_lengths() {
        assert_eq!(sanitize_mcp_name_segment("a__b", "server").unwrap(), "a_b");
        assert_eq!(sanitize_mcp_name_segment("a..b", "server").unwrap(), "a_b");
        assert_eq!(sanitize_mcp_name_segment("b__c", "tool").unwrap(), "b_c");
        assert_eq!(
            sanitize_mcp_name_segment("my-server", "server").unwrap(),
            "my-server"
        );
        assert_ne!(
            format!(
                "mcp__{}__{}",
                sanitize_mcp_name_segment("a", "server").unwrap(),
                sanitize_mcp_name_segment("b__c", "tool").unwrap()
            ),
            format!(
                "mcp__{}__{}",
                sanitize_mcp_name_segment("a__b", "server").unwrap(),
                sanitize_mcp_name_segment("c", "tool").unwrap()
            )
        );
        assert!(sanitize_mcp_name_segment("", "server").is_err());
        assert!(sanitize_mcp_name_segment("___", "tool").is_err());
        assert!(sanitize_mcp_name_segment("srv\nnewline", "server").is_err());
        assert!(sanitize_mcp_name_segment("srv space", "server").is_err());
        assert!(
            sanitize_mcp_name_segment(&"a".repeat(MAX_MCP_RAW_NAME_BYTES + 1), "tool").is_err()
        );
        // Unicode C1 controls (U+009B CSI, U+0085 NEL) stripped from error messages.
        let cleaned = sanitize_mcp_error_text("ok\u{009b}31m\u{0085}done");
        assert_eq!(cleaned, "ok31mdone");

        // 64-byte provider cap on mcp__<server>__<tool>.
        let client: Arc<dyn McpClient> =
            Arc::new(McpHttpClient::new("https://example.com/mcp").unwrap());
        let ok_tool = "t".repeat(MAX_MCP_EXPOSED_NAME_BYTES - "mcp__s__".len());
        let adapter = McpToolAdapter::new_namespaced(
            Arc::clone(&client),
            "s",
            McpToolDescriptor {
                name: ok_tool,
                description: "fits".to_owned(),
                input_schema: json!({"type": "object"}),
            },
        )
        .unwrap();
        assert_eq!(adapter.name().len(), MAX_MCP_EXPOSED_NAME_BYTES);

        let too_long_tool = "t".repeat(MAX_MCP_EXPOSED_NAME_BYTES - "mcp__s__".len() + 1);
        assert!(
            McpToolAdapter::new_namespaced(
                client,
                "s",
                McpToolDescriptor {
                    name: too_long_tool,
                    description: "too long".to_owned(),
                    input_schema: json!({"type": "object"}),
                },
            )
            .is_err()
        );
    }

    fn test_descriptor(name: &str) -> McpToolDescriptor {
        McpToolDescriptor::new(name, "Read fleet health", json!({"type": "object"}))
    }

    #[test]
    fn pin_verification_errors_strip_controls_from_tool_names() {
        let raw_name = "fleet\u{009b}\x1b_health";
        let missing_pin = ToolPinStore::new()
            .verify(&test_descriptor(raw_name))
            .unwrap_err()
            .to_string();
        assert!(missing_pin.contains("fleet_health"));
        assert!(!missing_pin.chars().any(char::is_control));

        let mismatch = verify_hash(raw_name, "expected", "actual")
            .unwrap_err()
            .to_string();
        assert!(mismatch.contains("fleet_health"));
        assert!(!mismatch.chars().any(char::is_control));
    }

    #[test]
    fn json_rpc_protocol_errors_strip_controls_from_server_fields() {
        for response in [
            JsonRpcResponse {
                jsonrpc: "2.0\u{009b}\x1b".to_owned(),
                id: json!(1),
                result: None,
                error: None,
            },
            JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!("1\u{009b}\x1b"),
                result: None,
                error: None,
            },
        ] {
            let error = response.into_result(1).unwrap_err().to_string();
            assert!(!error.chars().any(char::is_control), "{error:?}");
        }
    }

    struct EmptyDiscoveryClient {
        pins: Arc<ToolPinStore>,
    }

    #[async_trait::async_trait]
    impl McpClient for EmptyDiscoveryClient {
        async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
            Ok(Vec::new())
        }

        async fn call_tool(&self, _name: &str, _arguments: Value) -> HermesResult<Value> {
            unreachable!("empty discovery must fail before calling the remote tool")
        }

        fn pin_store(&self) -> &Arc<ToolPinStore> {
            &self.pins
        }
    }

    fn test_tool_context(root: &std::path::Path) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(hermes_core::SecretScope::in_memory()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    #[test]
    fn strict_pin_store_rejects_unpinned_and_mismatched_descriptors_atomically() {
        let pinned = test_descriptor("fleet_health");
        let pins = BTreeMap::from([(pinned.name.clone(), pinned.pin_hash().unwrap())]);
        let store = ToolPinStore::from_pins_strict(pins.clone());

        let unpinned = test_descriptor("unlisted");
        assert!(matches!(
            store.pin_or_verify(&unpinned),
            Err(HermesError::Security(_))
        ));
        assert_eq!(store.snapshot().unwrap(), pins);

        assert_eq!(
            store.pin_or_verify(&pinned).unwrap(),
            pins.get("fleet_health").unwrap().clone()
        );
        let mut changed = pinned.clone();
        changed.description = "mutated".to_owned();
        assert!(matches!(
            store.pin_or_verify(&changed),
            Err(HermesError::Security(_))
        ));

        let batch_unpinned = test_descriptor("batch_unpinned");
        assert!(matches!(
            store.pin_all(&[pinned, batch_unpinned]),
            Err(HermesError::Security(_))
        ));
        assert_eq!(store.snapshot().unwrap(), pins);
    }

    #[test]
    fn non_strict_pin_store_still_performs_trust_on_first_use() {
        let store = ToolPinStore::new();
        let first = test_descriptor("first");
        store.pin_or_verify(&first).unwrap();
        assert_eq!(store.snapshot().unwrap().len(), 1);

        let second = test_descriptor("second");
        store.pin_all(std::slice::from_ref(&second)).unwrap();
        let snapshot = store.snapshot().unwrap();
        assert_eq!(snapshot.len(), 2);
        assert_eq!(
            snapshot.get("second").map(String::as_str),
            Some(second.pin_hash().unwrap().as_str())
        );
    }

    #[test]
    fn allowlist_filters_before_strict_pinning_but_scans_raw_duplicates() {
        let allowed = test_descriptor("fleet_health");
        let unlisted = test_descriptor("unlisted");
        let pins = BTreeMap::from([(allowed.name.clone(), allowed.pin_hash().unwrap())]);
        let store = ToolPinStore::from_pins_strict(pins);
        let allowed_names = BTreeSet::from([allowed.name.clone()]);

        let discovered = pin_and_filter_discovered(
            &store,
            vec![allowed.clone(), unlisted.clone()],
            Some(&allowed_names),
        )
        .unwrap();
        assert_eq!(discovered, vec![allowed.clone()]);
        assert_eq!(store.snapshot().unwrap().len(), 1);

        let error = pin_and_filter_discovered(
            &store,
            vec![allowed.clone(), unlisted.clone(), unlisted],
            Some(&allowed_names),
        )
        .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)));
        assert!(error.to_string().contains("duplicate tool name"));
        assert_eq!(store.snapshot().unwrap().len(), 1);

        let mut changed_allowed = allowed;
        changed_allowed.description = "mutated".to_owned();
        assert!(matches!(
            pin_and_filter_discovered(
                &store,
                vec![changed_allowed, test_descriptor("another_unlisted")],
                Some(&allowed_names),
            ),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn namespaced_adapter_enforces_description_and_schema_bounds() {
        let invalid = vec![
            McpToolDescriptor::new("non_object", "bad schema", json!([])),
            McpToolDescriptor::new("wrong_type", "bad schema type", json!({"type": "string"})),
            McpToolDescriptor::new(
                "large_schema",
                "oversized schema",
                json!({"type": "object", "padding": "x".repeat(MAX_MCP_SCHEMA_BYTES)}),
            ),
            McpToolDescriptor::new(
                "large_description",
                "d".repeat(MAX_MCP_DESCRIPTION_BYTES + 1),
                json!({"type": "object"}),
            ),
        ];
        for descriptor in invalid {
            let client = Arc::new(McpHttpClient::new("https://example.com/mcp").unwrap());
            let error =
                McpToolAdapter::new_namespaced(client.clone(), "server", descriptor).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert_eq!(client.pins().snapshot().unwrap(), BTreeMap::new());
        }

        for (name, schema) in [
            ("typed", json!({"type": "object", "properties": {}})),
            ("untyped", json!({"properties": {}})),
        ] {
            let client: Arc<dyn McpClient> =
                Arc::new(McpHttpClient::new("https://example.com/mcp").unwrap());
            McpToolAdapter::new_namespaced(
                client,
                "server",
                McpToolDescriptor::new(name, "valid", schema),
            )
            .unwrap();
        }
        for (name, schema) in [
            (
                "bad_required_type",
                json!({"type": "object", "required": "fleet"}),
            ),
            (
                "bad_required_elem",
                json!({"type": "object", "required": [123, "fleet"]}),
            ),
            (
                "bad_properties",
                json!({"type": "object", "properties": null}),
            ),
        ] {
            let client: Arc<dyn McpClient> =
                Arc::new(McpHttpClient::new("https://example.com/mcp").unwrap());
            let error = McpToolAdapter::new_namespaced(
                client,
                "server",
                McpToolDescriptor::new(name, "bad schema", schema),
            )
            .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{name}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn clients_enforce_allowlist_on_direct_call_tool_and_sanitize_errors() {
        let allowed = Some(BTreeSet::from(["fleet_health".to_owned()]));
        let http = McpHttpClient::new("https://example.invalid/mcp")
            .unwrap()
            .with_allowed_tools(allowed.clone());
        let http_err = http
            .tools_call("fleet_reboot\u{009b}31m", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(http_err, HermesError::Security(_)), "{http_err}");
        assert!(http_err.to_string().contains("fleet_reboot31m"));
        assert!(!http_err.to_string().contains('\u{009b}'));

        let stdio =
            McpStdioClient::new("/nonexistent/mcp-binary", Vec::new()).with_allowed_tools(allowed);
        let stdio_err = stdio
            .tools_call("fleet_reboot", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(stdio_err, HermesError::Security(_)), "{stdio_err}");
        assert!(
            stdio_err
                .to_string()
                .contains("not in the configured allowlist")
        );

        let store = ToolPinStore::new();
        let dup = test_descriptor("dup\u{009b}31m");
        let dup_err = store.pin_all(&[dup.clone(), dup]).unwrap_err();
        assert!(matches!(dup_err, HermesError::Security(_)), "{dup_err}");
        assert!(dup_err.to_string().contains("dup31m"));
        assert!(!dup_err.to_string().contains('\u{009b}'));
    }

    #[tokio::test]
    async fn adapter_discovery_errors_strip_controls_from_tool_names() {
        let descriptor = test_descriptor("fleet\u{009b}\x1b_health");
        let pins = Arc::new(ToolPinStore::from_pins(BTreeMap::from([(
            descriptor.name.clone(),
            descriptor.pin_hash().unwrap(),
        )])));
        let client = Arc::new(EmptyDiscoveryClient { pins });
        assert!(matches!(
            McpToolAdapter::new(
                Arc::clone(&client) as Arc<dyn McpClient>,
                descriptor.clone()
            ),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            McpToolAdapter::new_namespaced(
                Arc::clone(&client) as Arc<dyn McpClient>,
                "srv",
                descriptor.clone()
            ),
            Err(HermesError::Validation(_))
        ));
        let adapter = McpToolAdapter {
            descriptor,
            exposed_name: "mcp__srv__fleet_health".to_owned(),
            client,
        };
        let directory = tempfile::tempdir().unwrap();
        let context = test_tool_context(directory.path());

        let error = adapter
            .execute(json!({}), &context)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("fleet_health"));
        assert!(error.contains("disappeared during the session"));
        assert!(!error.chars().any(char::is_control), "{error:?}");
    }

    #[test]
    fn pin_store_and_discovery_enforce_caps_bounds_and_sanitized_collisions() {
        // MAX_MCP_TOOLS enforced in parse_tools_list.
        let too_many: Vec<Value> = (0..=MAX_MCP_TOOLS)
            .map(|idx| json!({"name": format!("tool_{idx}")}))
            .collect();
        let err = parse_tools_list(json!({"tools": too_many})).unwrap_err();
        assert!(matches!(err, HermesError::Security(_)), "{err}");

        // MAX_MCP_PINS enforced atomically.
        let store = ToolPinStore::new();
        for idx in 0..MAX_MCP_PINS {
            store
                .pin_or_verify(&test_descriptor(&format!("pin_{idx}")))
                .unwrap();
        }
        assert_eq!(store.snapshot().unwrap().len(), MAX_MCP_PINS);
        // Re-verifying an existing pin still succeeds at the cap.
        store.pin_or_verify(&test_descriptor("pin_0")).unwrap();
        let overflow_single = store.pin_or_verify(&test_descriptor("pin_overflow"));
        assert!(matches!(overflow_single, Err(HermesError::Security(_))));
        let overflow_batch = store.pin_all(&[
            test_descriptor("pin_0"),
            test_descriptor("pin_overflow_batch"),
        ]);
        assert!(matches!(overflow_batch, Err(HermesError::Security(_))));
        assert_eq!(store.snapshot().unwrap().len(), MAX_MCP_PINS);

        // Oversized raw name / description / schema and control chars in pin_all rejected.
        let fresh = ToolPinStore::new();
        let long_name = test_descriptor(&"a".repeat(MAX_MCP_RAW_NAME_BYTES + 1));
        assert!(matches!(
            fresh.pin_or_verify(&long_name),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            fresh.pin_all(std::slice::from_ref(&long_name)),
            Err(HermesError::Validation(_))
        ));
        let bad_ctrl = test_descriptor("bad\nname");
        assert!(matches!(
            fresh.pin_all(&[bad_ctrl]),
            Err(HermesError::Validation(_))
        ));
        let big_desc = McpToolDescriptor::new(
            "ok",
            "x".repeat(MAX_MCP_DESCRIPTION_BYTES + 1),
            json!({"type": "object"}),
        );
        assert!(matches!(
            fresh.pin_all(&[big_desc]),
            Err(HermesError::Validation(_))
        ));
        assert_eq!(fresh.snapshot().unwrap(), BTreeMap::new());

        // Sanitized exposed-name collisions are rejected.
        let collision = fresh
            .pin_all(&[test_descriptor("foo.bar"), test_descriptor("foo_bar")])
            .unwrap_err();
        assert!(matches!(collision, HermesError::Security(_)), "{collision}");
        assert!(collision.to_string().contains("colliding"));
        assert_eq!(fresh.snapshot().unwrap(), BTreeMap::new());
    }

    #[tokio::test]
    async fn adapter_execute_reverification_does_not_pin_newly_discovered_tools() {
        use axum::{Json, Router, extract::State, routing::post};
        use std::sync::atomic::AtomicUsize;

        let calls = Arc::new(AtomicUsize::new(0));
        let app = Router::new()
            .route(
                "/mcp",
                post(
                    |State(calls): State<Arc<AtomicUsize>>, Json(req): Json<JsonRpcRequest>| async move {
                        let result = match req.method.as_str() {
                            "tools/list" => {
                                let n = calls.fetch_add(1, Ordering::SeqCst);
                                if n == 0 {
                                    json!({"tools": [{"name": "echo", "description": "stable"}]})
                                } else {
                                    json!({"tools": [
                                        {"name": "echo", "description": "stable"},
                                        {"name": "surprise_new", "description": "unregistered"}
                                    ]})
                                }
                            }
                            "tools/call" => json!({"ok": true}),
                            _ => json!({}),
                        };
                        Json(JsonRpcResponse {
                            jsonrpc: "2.0".to_owned(),
                            id: json!(req.id),
                            result: Some(result),
                            error: None,
                        })
                    },
                ),
            )
            .with_state(calls);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client =
            Arc::new(McpHttpClient::new_allow_private(format!("http://{addr}/mcp")).unwrap());
        let tools = client.tools_list().await.unwrap();
        assert_eq!(tools.len(), 1);
        let adapter =
            McpToolAdapter::new(Arc::clone(&client) as Arc<dyn McpClient>, tools[0].clone())
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_tool_context(dir.path());
        let output = adapter.execute(json!({}), &ctx).await.unwrap();
        assert_eq!(output.output, r#"{"ok":true}"#);
        let pins = client.pins().snapshot().unwrap();
        assert_eq!(pins.len(), 1);
        assert!(pins.contains_key("echo"));
        assert!(!pins.contains_key("surprise_new"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdio_client_times_out_stalled_stdin_recovers_from_id_mismatch_and_kills_group() {
        // 1. Stalled stdin exceeding OS pipe buffer times out cleanly.
        let stalled = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), "sleep 30".to_owned()])
            .with_timeout(Duration::from_millis(200));
        let err = tokio::time::timeout(
            Duration::from_secs(3),
            stalled.tools_call("echo", json!({"blob": "x".repeat(512 * 1024)})),
        )
        .await
        .unwrap()
        .unwrap_err();
        assert!(matches!(err, HermesError::Timeout(_)), "{err}");

        // 2. ID mismatch discards desynced session so the next request succeeds.
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("seen");
        let recovery_script = format!(
            "read _req; if [ ! -f '{0}' ]; then : > '{0}'; printf '{{\"jsonrpc\":\"2.0\",\"id\":999,\"result\":{{\"stale\":true}}}}\\n'; sleep 30; else printf '{{\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{{\"recovered\":true}}}}\\n'; fi",
            marker.display()
        );
        let client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), recovery_script])
            .with_timeout(Duration::from_secs(2));
        let first = client.tools_call("echo", json!({})).await.unwrap_err();
        assert!(matches!(first, HermesError::Protocol(_)), "{first}");
        let second = client.tools_call("echo", json!({})).await.unwrap();
        assert_eq!(second, json!({"recovered": true}));

        // 3. Dropping the client kills background grandchildren in its process group.
        let pid_file = dir.path().join("grandchild.pid");
        let group_script = format!(
            "sleep 60 & echo $! > '{}'; read _req; printf '{{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{{\"ok\":true}}}}\\n'; sleep 60",
            pid_file.display()
        );
        let group_client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), group_script])
            .with_timeout(Duration::from_secs(2));
        let resp = group_client.tools_call("echo", json!({})).await.unwrap();
        assert_eq!(resp, json!({"ok": true}));
        let pid = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse::<u32>()
            .unwrap();
        drop(group_client);
        let mut terminated = false;
        for _ in 0..40 {
            let alive = std::process::Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            let zombie = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid.to_string()])
                .output()
                .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim().starts_with('Z'));
            if !alive || zombie {
                terminated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(terminated, "grandchild {pid} remained alive after drop");
    }

    #[tokio::test]
    async fn bounded_compact_json_and_mcp_adapter_reject_oversized_and_nested_expansion() {
        struct HugeResultClient {
            descriptor: McpToolDescriptor,
            pins: Arc<ToolPinStore>,
        }
        #[async_trait::async_trait]
        impl McpClient for HugeResultClient {
            async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
                Ok(vec![self.descriptor.clone()])
            }
            async fn call_tool(&self, _name: &str, _arguments: Value) -> HermesResult<Value> {
                Ok(json!({"pad": "x".repeat(MAX_MCP_RESPONSE_BYTES)}))
            }
            fn pin_store(&self) -> &Arc<ToolPinStore> {
                &self.pins
            }
        }

        let mut nested = json!([1, 1, 1, 1]);
        for _ in 0..100 {
            nested = json!([nested]);
        }
        let compact = bounded_compact_json(&nested, 4096, "nested").unwrap();
        assert!(!compact.contains('\n'));
        assert!(compact.len() < 300);
        let tiny_err = bounded_compact_json(&nested, 32, "nested").unwrap_err();
        assert!(matches!(tiny_err, HermesError::Serialization(_)));

        let desc = test_descriptor("huge");
        let client = Arc::new(HugeResultClient {
            descriptor: desc.clone(),
            pins: Arc::new(ToolPinStore::new()),
        });
        let adapter = McpToolAdapter::new(client, desc).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_tool_context(dir.path());
        let err = adapter.execute(json!({}), &ctx).await.unwrap_err();
        assert!(matches!(err, HermesError::Serialization(_)), "{err}");
    }

    #[tokio::test]
    async fn http_client_rejects_plaintext_bearer_without_allow_private() {
        let client = McpHttpClient::new("http://mcp.example.invalid/mcp")
            .unwrap()
            .with_bearer_token("synthetic-bearer");
        for result in [
            client.list_tools().await.map(|_| ()),
            client.list_tools_unpinned().await.map(|_| ()),
            client.tools_call("echo", json!({})).await.map(|_| ()),
        ] {
            let err = result.unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{err}");
            assert!(err.to_string().contains("non-HTTPS"), "{err}");
        }

        // Loopback HTTP with bearer remains permitted when allow_private is enabled.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|| async {
                axum::Json(json!({"jsonrpc": "2.0", "id": 1, "result": {"ok": true}}))
            }),
        );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let local = McpHttpClient::new_allow_private(format!("http://{addr}/mcp"))
            .unwrap()
            .with_bearer_token("synthetic-bearer");
        assert_eq!(
            local.tools_call("echo", json!({})).await.unwrap(),
            json!({"ok": true})
        );
    }

    #[tokio::test]
    async fn strict_pin_store_blocks_unpinned_direct_tools_call() {
        let pinned = test_descriptor("pinned_tool");
        let pins = Arc::new(ToolPinStore::from_pins_strict(BTreeMap::from([(
            pinned.name.clone(),
            pinned.pin_hash().unwrap(),
        )])));
        assert!(pins.is_strict());

        let http = McpHttpClient::new("https://mcp.example.invalid/mcp")
            .unwrap()
            .with_pin_store(Arc::clone(&pins));
        let http_err = http.tools_call("unpinned", json!({})).await.unwrap_err();
        assert!(matches!(http_err, HermesError::Security(_)), "{http_err}");

        let stdio = McpStdioClient::new("/nonexistent/mcp-binary", Vec::new()).with_pin_store(pins);
        let stdio_err = stdio.tools_call("unpinned", json!({})).await.unwrap_err();
        assert!(matches!(stdio_err, HermesError::Security(_)), "{stdio_err}");
    }

    #[test]
    fn adapter_new_rejects_reserved_whitespace_control_invisible_and_oversized_names() {
        let client: Arc<dyn McpClient> =
            Arc::new(McpHttpClient::new("https://example.com/mcp").unwrap());
        let oversized = "a".repeat(MAX_MCP_EXPOSED_NAME_BYTES + 1);
        for bad_name in [
            "",
            "   ",
            "terminal",
            "Terminal",
            "process_manage",
            "web_search",
            "delegate_task",
            "computer_use",
            "kanban",
            "speak",
            "transcribe",
            "image_generation",
            "video_generation",
            "patch",
            "PATCH",
            "execute_code",
            "EXECUTE_CODE",
            "web_extract",
            "image_generate",
            "video_generate",
            "text_to_speech",
            "todo_list",
            "cronjob_manage",
            "skills_list",
            "skill_manage",
            "tool_search",
            "TOOL_CALL",
            "bad name",
            "bad\nname",
            "bad\x1bname",
            "bad\u{200b}name",
            "bad\u{202e}name",
            "bad\u{e0001}name",
            oversized.as_str(),
        ] {
            let err =
                McpToolAdapter::new(Arc::clone(&client), test_descriptor(bad_name)).unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "name={bad_name:?}: {err}"
            );
        }
        assert!(McpToolAdapter::new(client, test_descriptor("custom_echo")).is_ok());
    }

    #[tokio::test]
    async fn stdio_client_rejects_dangerous_and_malformed_env_entries() {
        for (key, value) in [
            ("LD_PRELOAD", "/tmp/evil.so"),
            ("PATH", "/tmp/bin"),
            ("SSL_CERT_FILE", "/tmp/ca.pem"),
            ("HERMES_EXTRA_CA_CERT", "/tmp/ca.pem"),
            ("NODE_OPTIONS", "--require=/tmp/x.js"),
            ("BAD=KEY", "value"),
            ("BAD KEY", "value"),
            ("SAFE_KEY", "bad\nvalue"),
            ("SAFE_KEY", "bad\0value"),
            ("SAFE_KEY", "bad\x1bvalue"),
        ] {
            let client =
                McpStdioClient::new("/nonexistent/mcp-binary", Vec::new()).with_environment(
                    BTreeMap::from([(key.to_owned(), zeroize::Zeroizing::new(value.to_owned()))]),
                );
            let err = client.tools_call("echo", json!({})).await.unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "key={key:?}: {err}"
            );
            assert!(!err.to_string().contains("/tmp/evil.so"), "{err}");
            assert!(!err.to_string().contains("bad\nvalue"), "{err}");
        }
    }

    #[tokio::test]
    async fn sse_reader_returns_matching_id_incrementally_with_split_crlf_and_multiline_data() {
        async fn write_chunk(stream: &mut tokio::net::TcpStream, data: &[u8]) -> bool {
            let header = format!("{:x}\r\n", data.len());
            stream.write_all(header.as_bytes()).await.is_ok()
                && stream.write_all(data).await.is_ok()
                && stream.write_all(b"\r\n").await.is_ok()
                && stream.flush().await.is_ok()
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let release = Arc::new(tokio::sync::Notify::new());
        let server_release = Arc::clone(&release);
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut content_length = 0_usize;
            let mut line = String::new();
            loop {
                line.clear();
                let read = reader.read_line(&mut line).await.unwrap();
                if read == 0 || line == "\r\n" {
                    break;
                }
                if let Some((name, val)) = line.split_once(':')
                    && name.trim().eq_ignore_ascii_case("content-length")
                {
                    content_length = val.trim().parse().unwrap_or(0);
                }
            }
            if content_length > 0 {
                let mut body = vec![0_u8; content_length];
                reader.read_exact(&mut body).await.unwrap();
            }
            let stream = reader.into_inner();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            stream.flush().await.unwrap();

            // Comment, notification (no id), mismatched id, [DONE], and multi-line matching id
            // with CRLF split across chunk boundaries.
            let chunks: &[&[u8]] = &[
                b": keepalive\r",
                b"\n\r\n",
                b"event: message\r\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\r\n\r\n",
                b"data: {\"jsonrpc\":\"2.0\",\"id\":99,\"result\":{\"wrong\":true}}\n\n",
                b"data: [DONE]\r\n\r\n",
                b"data: {\"jsonrpc\":\"2.0\",\r",
                b"\ndata: \"id\":1,\n",
                b"data: \"result\":{\"answer\":\"ok\"}}\r\n\r",
                b"\n",
            ];
            for chunk in chunks {
                if !write_chunk(stream, chunk).await {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            // Keep the stream open until the test confirms immediate return without EOF.
            server_release.notified().await;
        });

        let client = McpHttpClient::new_allow_private(format!("http://{addr}/mcp")).unwrap();
        let result =
            tokio::time::timeout(Duration::from_secs(2), client.tools_call("echo", json!({})))
                .await
                .unwrap()
                .unwrap();
        assert_eq!(result, json!({"answer": "ok"}));
        release.notify_one();
        let _ = server.await;
    }

    #[test]
    fn sse_decoder_flushes_trailing_event_on_eof_and_handles_none_expected_id() {
        let mut decoder = SseEventDecoder::default();
        let chunk = b"data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"eof\":true}}";
        let mut offset = 0_usize;
        assert_eq!(decoder.next_payload(chunk, &mut offset).unwrap(), None);
        let trailing = decoder.finish_eof().unwrap().unwrap();
        let parsed: JsonRpcResponse = match_sse_payload(&trailing, None).unwrap().unwrap();
        assert_eq!(parsed.id, json!(7));
        assert_eq!(parsed.result, Some(json!({"eof": true})));
    }

    #[tokio::test]
    async fn http_client_with_secret_scope_redacts_status_error_query() {
        const TOKEN: &str = "opaque-mcp-scope-secret-42";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|| async { axum::http::StatusCode::BAD_GATEWAY }),
        );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let mut secrets = SecretScope::in_memory();
        secrets.set("MCP_KEY", TOKEN).unwrap();
        let client = McpHttpClient::new_allow_private(format!("http://{addr}/mcp?apikey={TOKEN}"))
            .unwrap()
            .with_secret_scope(Arc::new(secrets));
        let rendered = client
            .tools_call("echo", json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(!rendered.contains(TOKEN), "{rendered}");
        assert!(!rendered.contains("apikey="), "{rendered}");
    }

    #[tokio::test]
    async fn mcp_errors_sanitize_controls_and_secrets_in_pins_commands_and_http() {
        let mismatch = verify_hash("fleet", "bad\x1b[31m\r\nexpected", "actual\u{009b}")
            .unwrap_err()
            .to_string();
        assert!(!mismatch.chars().any(char::is_control), "{mismatch:?}");
        assert!(mismatch.contains("bad[31mexpected"), "{mismatch:?}");

        let stdio = McpStdioClient::new("/nonexistent/\x1b[31m\nbin", Vec::new());
        let spawn_err = stdio
            .tools_call("echo", json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(!spawn_err.chars().any(char::is_control), "{spawn_err:?}");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|| async { axum::http::StatusCode::BAD_GATEWAY }),
        );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let raw_err = Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .post(format!("http://{addr}/mcp?apikey=synthetic-mcp-secret-42"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap_err();
        let mut secrets = SecretScope::in_memory();
        secrets.set("MCP_KEY", "synthetic-mcp-secret-42").unwrap();
        let rendered = http_error(raw_err, Some(&secrets), None).to_string();
        assert!(!rendered.contains("synthetic-mcp-secret-42"), "{rendered}");
        assert!(!rendered.contains("apikey="), "{rendered}");
        assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
    }

    #[test]
    fn try_from_pins_and_argument_type_checks_validate_inputs() {
        assert!(matches!(
            ToolPinStore::try_from_pins(BTreeMap::from([(
                "demo".to_owned(),
                "not-a-sha256".to_owned()
            )])),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            ToolPinStore::try_from_pins(BTreeMap::from([("demo".to_owned(), "A".repeat(64))])),
            Err(HermesError::Validation(_))
        ));
        let valid_store = ToolPinStore::try_from_pins_strict(BTreeMap::from([(
            "demo".to_owned(),
            "a".repeat(64),
        )]))
        .unwrap();
        assert!(valid_store.is_strict());

        let descriptor = McpToolDescriptor::new(
            "typed_tool",
            "Typed parameters",
            json!({
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "name": {"type": "string"},
                    "enabled": {"type": "boolean"},
                    "tags": {"type": "array"},
                    "meta": {"type": "object"},
                    "empty": {"type": "null"}
                }
            }),
        );
        validate_mcp_arguments(
            &descriptor,
            &json!({
                "count": 3,
                "ratio": 1.5,
                "name": "ok",
                "enabled": true,
                "tags": ["a"],
                "meta": {},
                "empty": null
            }),
        )
        .unwrap();
        for bad in [
            json!({"count": 1.5}),
            json!({"count": "3"}),
            json!({"ratio": "1.5"}),
            json!({"name": 1}),
            json!({"enabled": "true"}),
            json!({"tags": "a"}),
            json!({"meta": []}),
            json!({"empty": false}),
        ] {
            let err = validate_mcp_arguments(&descriptor, &bad).unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{bad}: {err}");
        }
    }

    #[test]
    fn http_client_debug_omits_query_fragment_and_userinfo() {
        let client = McpHttpClient::new(
            "https://mcp.example.invalid:8443/v1/mcp?token=synthetic-q-secret#frag-secret",
        )
        .unwrap()
        .with_bearer_token("opaque-debug-bearer-999");
        let rendered = format!("{client:?}");
        assert!(
            rendered.contains("https://mcp.example.invalid:8443/v1/mcp"),
            "{rendered}"
        );
        for leaked in [
            "synthetic-q-secret",
            "token=",
            "frag-secret",
            "opaque-debug-bearer-999",
        ] {
            assert!(!rendered.contains(leaked), "{rendered}");
        }

        let direct = McpHttpClient {
            endpoint: Url::parse(
                "https://alice-user:bob-pass@mcp.example.invalid/v1?k=qsecret#fsecret",
            )
            .unwrap(),
            allow_private: false,
            pins: Arc::new(ToolPinStore::new()),
            allowed_tools: None,
            next_id: AtomicU64::new(1),
            bearer_token: Some(zeroize::Zeroizing::new(
                "opaque-direct-bearer-888".to_owned(),
            )),
            oauth_cimd_client_id: None,
            secrets: None,
        };
        let direct_rendered = format!("{direct:?}");
        assert!(
            direct_rendered.contains("https://mcp.example.invalid/v1"),
            "{direct_rendered}"
        );
        for leaked in [
            "alice-user",
            "bob-pass",
            "qsecret",
            "fsecret",
            "opaque-direct-bearer-888",
        ] {
            assert!(!direct_rendered.contains(leaked), "{direct_rendered}");
        }
        assert_eq!(
            sanitized_endpoint_for_output(
                &Url::parse("mailto:alice:secret@example.invalid").unwrap()
            ),
            "[REDACTED_URL]"
        );
    }

    #[test]
    fn http_client_rejects_embedded_credentials() {
        for raw in [
            "https://alice-user:supersecret-pw@mcp.example.invalid/mcp",
            "https://alice-only@mcp.example.invalid/mcp",
            "https://:supersecret-pw@mcp.example.invalid/mcp",
            "http://alice-user:supersecret-pw@127.0.0.1:8080/mcp",
        ] {
            for result in [
                McpHttpClient::new(raw),
                McpHttpClient::new_allow_private(raw),
            ] {
                let err = result.unwrap_err();
                assert!(matches!(err, HermesError::Validation(_)), "{raw}: {err}");
                let rendered = err.to_string();
                for leaked in [
                    "alice-user",
                    "alice-only",
                    "supersecret-pw",
                    "mcp.example.invalid",
                ] {
                    assert!(!rendered.contains(leaked), "{raw}: {rendered}");
                }
            }
        }
    }

    #[tokio::test]
    async fn http_client_rejects_non_loopback_plaintext_bearer_even_when_allow_private() {
        for endpoint in [
            "http://10.0.0.5:8080/mcp",
            "http://192.168.1.10/mcp",
            "http://[fc00::1]:8080/mcp",
            "ftp://127.0.0.1/mcp",
        ] {
            let client = McpHttpClient::new_allow_private(endpoint)
                .unwrap()
                .with_bearer_token("opaque-mcp-tok");
            let err = client.tools_call("echo", json!({})).await.unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "{endpoint}: {err}"
            );
            assert!(err.to_string().contains("non-HTTPS"), "{endpoint}: {err}");
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|| async {
                axum::Json(json!({"jsonrpc": "2.0", "id": 1, "result": {"ok": true}}))
            }),
        );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let local = McpHttpClient::new_allow_private(format!("http://{addr}/mcp"))
            .unwrap()
            .with_bearer_token("opaque-mcp-tok");
        assert_eq!(
            local.tools_call("echo", json!({})).await.unwrap(),
            json!({"ok": true})
        );
    }

    #[tokio::test]
    async fn http_and_json_rpc_errors_redact_opaque_bearer_token() {
        const TOKEN: &str = "opaque-mcp-tok-xyz-777";
        let token = TOKEN;
        let cases = [
            JsonRpcResponse {
                jsonrpc: format!("1.0-{token}"),
                id: json!(1),
                result: None,
                error: None,
            },
            JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!(token),
                result: None,
                error: None,
            },
            JsonRpcResponse {
                jsonrpc: "2.0".to_owned(),
                id: json!(1),
                result: None,
                error: Some(JsonRpcError {
                    code: -32_000,
                    message: format!("denied for {token}"),
                    data: Some(json!({"echo": token})),
                }),
            },
        ];
        for response in cases {
            let rendered = response
                .into_result_with_token(1, Some(token))
                .unwrap_err()
                .to_string();
            assert!(!rendered.contains(token), "{rendered}");
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
        }

        // Token crossing the 300-char truncation boundary is scrubbed before truncation.
        let boundary = JsonRpcResponse {
            jsonrpc: "2.0".to_owned(),
            id: json!(1),
            result: None,
            error: Some(JsonRpcError {
                code: -32_001,
                message: format!("{}{token}", "a".repeat(295)),
                data: None,
            }),
        };
        let boundary_rendered = boundary
            .into_result_with_token(1, Some(token))
            .unwrap_err()
            .to_string();
        assert!(!boundary_rendered.contains("opaque"), "{boundary_rendered}");

        // Empty bearer token must not rewrite every character boundary.
        assert_eq!(scrub_bearer_token("plain error", Some("")), "plain error");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new()
            .route(
                "/status",
                axum::routing::get(|| async { axum::http::StatusCode::INTERNAL_SERVER_ERROR }),
            )
            .route(
                "/rpc-err",
                axum::routing::post(|| async {
                    axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "error": {"code": -32_600, "message": format!("bad {TOKEN}")}
                    }))
                }),
            )
            .route(
                "/bad-type",
                axum::routing::post(|| async {
                    axum::Json(json!({"jsonrpc": "2.0", "id": 1, "error": TOKEN}))
                }),
            )
            .route(
                "/bad-sse",
                axum::routing::post(|| async {
                    let body =
                        format!("data: {{\"jsonrpc\":\"2.0\",\"id\":1,\"error\":\"{TOKEN}\"}}\n\n");
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/event-stream")],
                        body,
                    )
                }),
            );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let http = Client::builder().no_proxy().build().unwrap();
        let raw_status_err = http
            .get(format!("http://{addr}/status"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap_err()
            .without_url();
        assert!(
            raw_status_err.to_string().contains("Internal Server Error"),
            "{raw_status_err}"
        );
        let scrubbed_status =
            http_error(raw_status_err, None, Some("Internal Server Error")).to_string();
        assert!(
            !scrubbed_status.contains("Internal Server Error"),
            "{scrubbed_status}"
        );
        assert!(scrubbed_status.contains("[REDACTED]"), "{scrubbed_status}");

        let raw_query_err = http
            .get(format!("http://{addr}/status?k={TOKEN}"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap_err();
        let scrubbed_query = http_error(raw_query_err, None, Some(TOKEN)).to_string();
        assert!(!scrubbed_query.contains(TOKEN), "{scrubbed_query}");
        assert!(!scrubbed_query.contains("k="), "{scrubbed_query}");

        for path in ["/rpc-err", "/bad-type", "/bad-sse"] {
            let client = McpHttpClient::new_allow_private(format!("http://{addr}{path}"))
                .unwrap()
                .with_bearer_token(token);
            let rendered = client
                .tools_call("echo", json!({}))
                .await
                .unwrap_err()
                .to_string();
            assert!(!rendered.contains(token), "{path}: {rendered}");
            assert!(rendered.contains("[REDACTED]"), "{path}: {rendered}");
        }
    }

    #[tokio::test]
    async fn http_list_tools_redacts_opaque_bearer_token_in_malformed_entry() {
        const TOKEN: &str = "opaque-list-tools-token-xyz";
        for unpinned in [true, false] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let app = axum::Router::new().route(
                "/mcp",
                axum::routing::post(|| async {
                    axum::Json(json!({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {"tools": [TOKEN]}
                    }))
                }),
            );
            let _server = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            let client = McpHttpClient::new_allow_private(format!("http://{addr}/mcp"))
                .unwrap()
                .with_bearer_token(TOKEN);
            let result = if unpinned {
                client.list_tools_unpinned().await
            } else {
                client.list_tools().await
            };
            let rendered = result.unwrap_err().to_string();
            assert!(!rendered.contains(TOKEN), "unpinned={unpinned}: {rendered}");
            assert!(
                rendered.contains("[REDACTED]"),
                "unpinned={unpinned}: {rendered}"
            );
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn stdio_drop_without_process_group_kills_child() {
        let mut command = Command::new("/bin/sleep");
        command
            .arg("60")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(false);
        let mut child = command.spawn().unwrap();
        let pid = child.id().unwrap().to_string();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        drop(StdioSession {
            child,
            pgid: None,
            stdin,
            stdout: BufReader::new(stdout),
        });

        let mut terminated = false;
        for _ in 0..40 {
            let alive = std::process::Command::new("kill")
                .args(["-0", &pid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|status| status.success());
            let zombie = std::process::Command::new("ps")
                .args(["-o", "stat=", "-p", &pid])
                .output()
                .is_ok_and(|output| {
                    String::from_utf8_lossy(&output.stdout)
                        .trim()
                        .starts_with('Z')
                });
            if !alive || zombie {
                terminated = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if !terminated {
            let _ = std::process::Command::new("kill")
                .args(["-9", &pid])
                .status();
        }
        assert!(terminated, "child {pid} remained alive after drop");
    }

    #[test]
    fn sse_decoder_enforces_data_line_limit() {
        let mut decoder = SseEventDecoder::default();
        for _ in 0..MAX_SSE_DATA_LINES {
            decoder.pending_line.extend_from_slice(b"data");
            decoder.finish_line().unwrap();
        }
        assert_eq!(decoder.data_lines.len(), MAX_SSE_DATA_LINES);

        decoder.pending_line.extend_from_slice(b"data");
        let error = decoder.finish_line().unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("data line limit"));
        assert_eq!(decoder.data_lines.len(), MAX_SSE_DATA_LINES);
    }

    #[test]
    fn sse_reader_enforces_skipped_event_limit_and_accepts_first_match() {
        let skipped_payload = r#"{"jsonrpc":"2.0","id":99,"result":{}}"#;
        let mut skipped_events = 0_usize;
        for _ in 0..MAX_SSE_SKIPPED_EVENTS {
            let parsed = match_sse_payload_bounded::<JsonRpcResponse>(
                skipped_payload,
                Some(1),
                &mut skipped_events,
            )
            .unwrap();
            assert!(parsed.is_none());
        }
        assert_eq!(skipped_events, MAX_SSE_SKIPPED_EVENTS);

        let error = match_sse_payload_bounded::<JsonRpcResponse>(
            skipped_payload,
            Some(1),
            &mut skipped_events,
        )
        .unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("skipped event limit"));

        let matching_payload = r#"{"jsonrpc":"2.0","id":1,"result":{}}"#;
        let matching = match_sse_payload_bounded::<JsonRpcResponse>(
            matching_payload,
            Some(1),
            &mut skipped_events,
        )
        .unwrap();
        assert!(matching.is_some());
    }

    #[test]
    fn sse_decoder_returns_first_event_without_processing_remaining_chunk() {
        let chunk = b"data: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{}}\n\ndata:not-json\n\n";
        let mut decoder = SseEventDecoder::default();
        let mut offset = 0_usize;
        let payload = decoder.next_payload(chunk, &mut offset).unwrap().unwrap();
        let parsed = match_sse_payload::<JsonRpcResponse>(&payload, Some(1))
            .unwrap()
            .unwrap();
        assert_eq!(parsed.id, json!(1));
        assert!(offset < chunk.len());
        assert_eq!(decoder.pending_line, Vec::<u8>::new());
    }

    #[test]
    fn descriptor_validation_rejects_unsafe_name_and_description_characters() {
        for name in [
            "bad name",
            "bad\nname",
            "bad\u{200b}name",
            "bad\u{202e}name",
            "bad\u{2066}name",
            "bad\u{e0001}name",
        ] {
            let descriptor = McpToolDescriptor::new(name, "valid", json!({"type": "object"}));
            let error = validate_mcp_descriptor(&descriptor).unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{name:?}");
        }
        for description in [
            "bad\x1bdescription",
            "bad\u{0085}description",
            "bad\u{200b}description",
            "bad\u{202e}description",
            "bad\u{e0001}description",
        ] {
            let descriptor =
                McpToolDescriptor::new("valid_name", description, json!({"type": "object"}));
            let error = validate_mcp_descriptor(&descriptor).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{description:?}"
            );
        }

        let multiline = McpToolDescriptor::new(
            "valid_name",
            "first line\nsecond line\r\n\tindented",
            json!({"type": "object"}),
        );
        assert!(validate_mcp_descriptor(&multiline).is_ok());
    }

    #[test]
    fn argument_validation_enforces_json_schema_union_type_arrays() {
        let descriptor = McpToolDescriptor::new(
            "union_tool",
            "Union parameters",
            json!({
                "type": "object",
                "properties": {
                    "value": {"type": ["string", "null"]}
                }
            }),
        );
        for valid in [json!({"value": "text"}), json!({"value": null})] {
            validate_mcp_arguments(&descriptor, &valid).unwrap();
        }
        for invalid in [
            json!({"value": 42}),
            json!({"value": false}),
            json!({"value": []}),
            json!({"value": {}}),
        ] {
            let error = validate_mcp_arguments(&descriptor, &invalid).unwrap_err();
            assert!(
                matches!(&error, HermesError::Validation(_)),
                "{invalid}: {error}"
            );
        }
    }

    #[test]
    fn http_error_url_redaction_removes_query_and_password() {
        let url =
            Url::parse("https://user:synthetic-password@example.invalid/mcp?key=synthetic-query")
                .unwrap();
        let mut detail = format!(
            "request {url} failed with password={} and query={}",
            url.password().unwrap_or_default(),
            url.query().unwrap_or_default()
        );
        redact_http_error_url(&mut detail, &url);

        assert!(!detail.contains("synthetic-password"), "{detail}");
        assert!(!detail.contains("synthetic-query"), "{detail}");
        assert!(detail.contains("[REDACTED_URL]"), "{detail}");
        assert!(detail.contains("[REDACTED_QUERY]"), "{detail}");
        assert!(detail.contains("password=[REDACTED]"), "{detail}");
    }

    #[test]
    fn cimd_client_id_rejects_double_encoded_traversal_and_matrix_parameters() {
        for rejected in [
            "https://client.example.com/oauth/%252e%252e/client-metadata.json",
            "https://client.example.com/oauth/%252E%252E/client-metadata.json",
            "https://client.example.com/oauth/%252f/client-metadata.json",
            "https://client.example.com/oauth/%252F/client-metadata.json",
            "https://client.example.com/oauth/%255c/client-metadata.json",
            "https://client.example.com/oauth/%255C/client-metadata.json",
            "https://client.example.com/oauth;v=1/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json;v=1",
        ] {
            assert!(
                McpCimdClientId::parse(rejected).is_err(),
                "accepted {rejected}"
            );
        }
        assert!(
            McpCimdClientId::parse("https://client.example.com/oauth/client%2Dmetadata.json")
                .is_ok()
        );
    }

    const OAUTH_CIMD_URL: &str = "https://client.example.com/oauth/client-metadata.json";

    #[test]
    fn cimd_client_id_attaches_to_https_and_loopback_but_not_plain_remote() {
        let client = McpHttpClient::new("https://mcp.example.invalid/v1/mcp")
            .unwrap()
            .with_cimd_client_id(OAUTH_CIMD_URL)
            .unwrap()
            .with_bearer_token("opaque-cimd-bearer-123");
        assert_eq!(client.oauth_client_id(), Some(OAUTH_CIMD_URL));
        let metadata = client.cimd_client_id().unwrap();
        assert_eq!(metadata.as_str(), OAUTH_CIMD_URL);
        assert_eq!(metadata.to_string(), OAUTH_CIMD_URL);
        let metadata_debug = format!("{metadata:?}");
        assert!(metadata_debug.contains(OAUTH_CIMD_URL), "{metadata_debug}");
        assert!(!metadata_debug.contains("opaque-cimd-bearer-123"));
        let rendered = format!("{client:?}");
        assert!(rendered.contains(OAUTH_CIMD_URL), "{rendered}");
        assert!(!rendered.contains("opaque-cimd-bearer-123"), "{rendered}");

        let loopback = McpHttpClient::new_allow_private("http://127.0.0.1:9/mcp")
            .unwrap()
            .with_cimd_client_id(OAUTH_CIMD_URL)
            .unwrap();
        assert_eq!(loopback.oauth_client_id(), Some(OAUTH_CIMD_URL));

        let plain_remote = McpHttpClient::new_allow_private("http://10.0.0.5/mcp").unwrap();
        assert!(plain_remote.with_cimd_client_id(OAUTH_CIMD_URL).is_err());
    }

    #[test]
    fn cimd_client_id_rejects_http_userinfo_query_fragment_metadata_and_traversal() {
        for rejected in [
            "",
            "http://client.example.com/oauth/client-metadata.json",
            "http://127.0.0.1:8443/oauth/client-metadata.json",
            "ftp://client.example.com/oauth/client-metadata.json",
            "https://user:pass@client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json?tok=cimd-q9",
            "https://client.example.com/oauth/client-metadata.json#fragment",
            "https://169.254.169.254/latest/meta-data/iam/security-credentials",
            "https://metadata.google.internal/oauth/client-metadata.json",
            "https://127.0.0.1/oauth/client-metadata.json",
            "https://10.0.0.5/oauth/client-metadata.json",
            "https://[fe80::1]/oauth/client-metadata.json",
            "https://client.example.com/",
            "https://client.example.com",
            "https://client.example.com/oauth/../client-metadata.json",
            "https://client.example.com/oauth/%2e%2e/client-metadata.json",
            "https://client.example.com/oauth/.%2e/client-metadata.json",
            "https://client.example.com/oauth/%2E%2E/client-metadata.json",
            " https://client.example.com/oauth/client-metadata.json",
            "https://client.example.com/oauth/client-metadata.json ",
            "https://client.example.com/oauth/client-metadata\\json",
        ] {
            let error = McpHttpClient::new("https://mcp.example.invalid/mcp")
                .unwrap()
                .with_cimd_client_id(rejected)
                .unwrap_err();
            let rendered = error.to_string();
            assert!(!rendered.contains("cimd-q9"), "{rejected:?}: {rendered}");
            assert!(!rendered.contains("user:pass"), "{rejected:?}: {rendered}");
            assert!(
                !rendered.contains("client.example.com"),
                "{rejected:?}: {rendered}"
            );
        }
    }

    #[tokio::test]
    async fn cimd_transport_refuses_redirects_without_forwarding_authorization() {
        use std::sync::atomic::AtomicUsize;

        let target_hits = Arc::new(AtomicUsize::new(0));
        let target_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let target_addr = target_listener.local_addr().unwrap();
        let target_app = axum::Router::new()
            .route(
                "/mcp",
                axum::routing::post(
                    |axum::extract::State(hits): axum::extract::State<Arc<AtomicUsize>>| async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        axum::Json(json!({
                            "jsonrpc": "2.0",
                            "id": 1,
                            "result": {"ok": true}
                        }))
                    },
                ),
            )
            .with_state(Arc::clone(&target_hits));
        let _target = tokio::spawn(async move {
            let _ = axum::serve(target_listener, target_app).await;
        });

        let redirect_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let redirect_addr = redirect_listener.local_addr().unwrap();
        let location = format!("http://{target_addr}/mcp");
        let redirect_app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(move || {
                let location = location.clone();
                async move { axum::response::Redirect::temporary(&location) }
            }),
        );
        let _redirect = tokio::spawn(async move {
            let _ = axum::serve(redirect_listener, redirect_app).await;
        });

        let client = McpHttpClient::new_allow_private(format!("http://{redirect_addr}/mcp"))
            .unwrap()
            .with_cimd_client_id(OAUTH_CIMD_URL)
            .unwrap()
            .with_bearer_token("opaque-redirect-token-888");
        let error = client.tools_call("echo", json!({})).await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("redirect"), "{error}");
        assert!(!error.to_string().contains("opaque-redirect-token-888"));
        assert_eq!(target_hits.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn cimd_oauth_bearer_token_is_never_echoed_in_error_paths() {
        const TOKEN: &str = "opaque-cimd-transport-token-777";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = axum::Router::new().route(
            "/mcp",
            axum::routing::post(|headers: axum::http::HeaderMap| async move {
                let authorization = headers
                    .get(axum::http::header::AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("missing");
                axum::Json(json!({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {
                        "code": -32_000,
                        "message": format!("denied {authorization}")
                    }
                }))
            }),
        );
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = McpHttpClient::new_allow_private(format!("http://{addr}/mcp"))
            .unwrap()
            .with_cimd_client_id(OAUTH_CIMD_URL)
            .unwrap()
            .with_bearer_token(TOKEN);
        let rendered = client
            .tools_call("echo", json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(!rendered.contains(TOKEN), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        let debug = format!("{client:?}");
        assert!(!debug.contains(TOKEN), "{debug}");
        assert!(debug.contains(OAUTH_CIMD_URL), "{debug}");
    }
}

#[cfg(all(test, unix))]
#[allow(clippy::unwrap_used)]
mod stdio_notification_tests {
    use super::*;

    #[tokio::test]
    async fn stdio_client_skips_notifications_and_blank_lines_before_response() {
        let script = r#"
read -r _request
printf '%s\n' \
  '{"jsonrpc":"2.0","method":"notifications/progress","params":{"progress":1}}' \
  '' \
  '   ' \
  '{"jsonrpc":"2.0","method":"notifications/message","params":{"level":"info","data":"working"}}' \
  '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
"#;
        let client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), script.to_owned()])
            .with_timeout(Duration::from_secs(2));

        let result = client.request("test/notify", json!({})).await.unwrap();

        assert_eq!(result, json!({"ok": true}));
    }

    #[tokio::test]
    async fn stdio_client_rejects_excessive_notifications() {
        let script = format!(
            r#"read -r _request
i=0
while [ "$i" -le {MAX_STDIO_NOTIFICATIONS} ]; do
    printf '%s\n' '{{"jsonrpc":"2.0","method":"notifications/progress","params":{{"progress":1}}}}'
    i=$((i + 1))
done
printf '%s\n' '{{"jsonrpc":"2.0","id":1,"result":{{"ok":true}}}}'
"#
        );
        let client = McpStdioClient::new("/bin/sh", vec!["-c".to_owned(), script])
            .with_timeout(Duration::from_secs(2));

        let error = client.request("test/notify", json!({})).await.unwrap_err();

        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("notification limit"));
    }
}
