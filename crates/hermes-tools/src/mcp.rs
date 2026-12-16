//! Model Context Protocol clients, tool adapters, and mutation-resistant tool pins.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::{Client, Response, redirect::Policy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use url::Url;

use crate::trait_def::{Tool, ToolContext, ToolResult};

/// Default timeout for one MCP JSON-RPC exchange.
pub const MCP_REQUEST_TIMEOUT_SECS: u64 = 30;
/// Maximum accepted MCP response size.
pub const MAX_MCP_RESPONSE_BYTES: usize = 1024 * 1024;
/// Maximum accepted raw MCP server or tool name length in bytes.
pub const MAX_MCP_RAW_NAME_BYTES: usize = 256;
/// Maximum exposed MCP tool name length in bytes (matches OpenAI/Anthropic/Gemini 64-char caps).
pub const MAX_MCP_EXPOSED_NAME_BYTES: usize = 64;
/// Maximum serialized size of an MCP tool's JSON input schema.
pub const MAX_MCP_SCHEMA_BYTES: usize = 16 * 1024;
/// Maximum UTF-8 byte length of an MCP tool description.
pub const MAX_MCP_DESCRIPTION_BYTES: usize = 4096;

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
        if self.jsonrpc != "2.0" {
            return Err(HermesError::Protocol(format!(
                "unsupported JSON-RPC version '{}'",
                sanitize_mcp_error_text(&self.jsonrpc)
            )));
        }
        if self.id != json!(expected_id) {
            return Err(HermesError::Protocol(format!(
                "MCP response id {} does not match request id {expected_id}",
                sanitize_mcp_error_text(&self.id.to_string())
            )));
        }
        if let Some(error) = self.error {
            let message = sanitize_mcp_error_text(&error.message);
            let data = error.data.as_ref().map_or_else(
                || "no data".to_owned(),
                |data| sanitize_mcp_error_text(&data.to_string()),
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
    #[must_use]
    pub fn from_pins(pins: BTreeMap<String, String>) -> Self {
        Self {
            pins: Mutex::new(pins),
            strict: false,
        }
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
        let actual = Self::descriptor_hash(descriptor)?;
        let mut pins = self.lock()?;
        if let Some(expected) = pins.get(&descriptor.name) {
            verify_hash(&descriptor.name, expected, &actual)?;
        } else if self.strict {
            return Err(strict_pin_required(&descriptor.name));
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
        let mut names = BTreeSet::new();
        let mut batch = BTreeMap::new();
        for descriptor in descriptors {
            if !names.insert(descriptor.name.clone()) {
                return Err(HermesError::Security(format!(
                    "MCP discovery returned duplicate tool name '{}'",
                    sanitize_mcp_error_text(&descriptor.name)
                )));
            }
            if allowed_tools.is_some_and(|allowed| !allowed.contains(&descriptor.name)) {
                continue;
            }
            let actual = Self::descriptor_hash(descriptor)?;
            batch.insert(descriptor.name.clone(), actual);
        }
        let mut pins = self.lock()?;
        for (name, actual) in &batch {
            if let Some(expected) = pins.get(name) {
                verify_hash(name, expected, actual)?;
            } else if self.strict {
                return Err(strict_pin_required(name));
            }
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
    let Some(allowed_tools) = allowed_tools else {
        return Ok(descriptors);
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
    Ok(allowed)
}

fn verify_hash(name: &str, expected: &str, actual: &str) -> HermesResult<()> {
    if expected != actual {
        return Err(HermesError::Security(format!(
            "MCP tool rug pull detected for '{}': descriptor SHA-256 changed from {expected} to {actual}",
            sanitize_mcp_error_text(name)
        )));
    }
    Ok(())
}

/// Async operations shared by HTTP and stdio MCP clients and their adapters.
#[async_trait]
pub trait McpClient: Send + Sync {
    /// Discover tools and verify their descriptor pins.
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>>;

    /// Invoke a remote tool with a JSON arguments object.
    async fn call_tool(&self, name: &str, arguments: Value) -> HermesResult<Value>;

    /// Pin store associated with this client session.
    fn pin_store(&self) -> &Arc<ToolPinStore>;
}

/// SSRF-validated HTTP JSON-RPC MCP client with DNS-address pinning.
pub struct McpHttpClient {
    endpoint: Url,
    allow_private: bool,
    pins: Arc<ToolPinStore>,
    allowed_tools: Option<BTreeSet<String>>,
    next_id: AtomicU64,
    bearer_token: Option<zeroize::Zeroizing<String>>,
}

impl std::fmt::Debug for McpHttpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpHttpClient")
            .field("endpoint", &self.endpoint)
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
        Ok(Self {
            endpoint,
            allow_private,
            pins: Arc::new(ToolPinStore::new()),
            allowed_tools: None,
            next_id: AtomicU64::new(1),
            bearer_token: None,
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
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = JsonRpcRequest::new(id, method, params);
        let (validated_url, pinned_addrs) =
            resolve_url(self.endpoint.as_str(), self.allow_private).await?;
        let client = http_client(&validated_url, &pinned_addrs)?;
        let mut request_builder = client
            .post(validated_url)
            .header(
                reqwest::header::ACCEPT,
                "application/json, text/event-stream",
            )
            .json(&request);
        if let Some(token) = self.bearer_token.as_ref() {
            request_builder = request_builder.header(
                reqwest::header::AUTHORIZATION,
                format!("Bearer {}", token.as_str()),
            );
        }
        let response = request_builder
            .send()
            .await
            .map_err(|err| http_error(&err))?
            .error_for_status()
            .map_err(|err| http_error(&err))?;
        let response: JsonRpcResponse = read_http_json(response).await?;
        response.into_result(id)
    }
}

#[async_trait]
impl McpClient for McpHttpClient {
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let result = self.request("tools/list", json!({})).await?;
        let descriptors = result.get("tools").cloned().ok_or_else(|| {
            HermesError::Protocol("tools/list result has no 'tools' array".to_owned())
        })?;
        let descriptors: Vec<McpToolDescriptor> = serde_json::from_value(descriptors)?;
        pin_and_filter_discovered(&self.pins, descriptors, self.allowed_tools.as_ref())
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
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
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
            next_id: AtomicU64::new(1),
            session: tokio::sync::Mutex::new(None),
        }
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
        let mut child = process
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|error| {
                HermesError::Tool(format!(
                    "cannot start MCP stdio command '{}': {error}",
                    self.command
                ))
            })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            HermesError::Protocol("MCP child process has no piped stdin".to_owned())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            HermesError::Protocol("MCP child process has no piped stdout".to_owned())
        })?;
        Ok(StdioSession {
            _child: child,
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
        if guard.is_none() {
            *guard = Some(self.spawn()?);
        }
        let result = match guard.as_mut() {
            Some(session) => stdio_round_trip(session, &encoded).await,
            None => Err(HermesError::Protocol(
                "MCP stdio session initialization failed".to_owned(),
            )),
        };
        match result {
            Ok(response) => response.into_result(id),
            Err(error) => {
                *guard = None;
                Err(error)
            }
        }
    }
}

async fn stdio_round_trip(
    session: &mut StdioSession,
    encoded: &[u8],
) -> HermesResult<JsonRpcResponse> {
    session.stdin.write_all(encoded).await?;
    session.stdin.flush().await?;
    let mut line = Vec::new();
    let mut bounded = (&mut session.stdout).take((MAX_MCP_RESPONSE_BYTES + 1) as u64);
    let read = tokio::time::timeout(
        Duration::from_secs(MCP_REQUEST_TIMEOUT_SECS),
        bounded.read_until(b'\n', &mut line),
    )
    .await
    .map_err(|_| HermesError::Timeout("MCP stdio request timed out".to_owned()))??;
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
    Ok(serde_json::from_slice(&line)?)
}

#[async_trait]
impl McpClient for McpStdioClient {
    async fn list_tools(&self) -> HermesResult<Vec<McpToolDescriptor>> {
        let result = self.request("tools/list", json!({})).await?;
        let descriptors = result.get("tools").cloned().ok_or_else(|| {
            HermesError::Protocol("tools/list result has no 'tools' array".to_owned())
        })?;
        let descriptors: Vec<McpToolDescriptor> = serde_json::from_value(descriptors)?;
        pin_and_filter_discovered(&self.pins, descriptors, self.allowed_tools.as_ref())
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
        if descriptor.name.trim().is_empty() {
            return Err(HermesError::Validation(
                "MCP tool descriptor name must not be empty".to_owned(),
            ));
        }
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

fn validate_mcp_descriptor(descriptor: &McpToolDescriptor) -> HermesResult<()> {
    if descriptor.description.len() > MAX_MCP_DESCRIPTION_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP tool description exceeds {MAX_MCP_DESCRIPTION_BYTES} bytes"
        )));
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
    let schema_bytes = serde_json::to_vec(&descriptor.input_schema)?;
    if schema_bytes.len() > MAX_MCP_SCHEMA_BYTES {
        return Err(HermesError::Validation(format!(
            "MCP tool input schema exceeds {MAX_MCP_SCHEMA_BYTES} bytes"
        )));
    }
    Ok(())
}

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
    Ok(())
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
        let descriptors = self.client.list_tools().await?;
        let current = descriptors
            .iter()
            .find(|descriptor| descriptor.name == self.descriptor.name)
            .ok_or_else(|| {
                HermesError::Security(format!(
                    "MCP tool '{}' disappeared during the session",
                    sanitize_mcp_error_text(&self.descriptor.name)
                ))
            })?;
        self.client.pin_store().verify(current)?;
        if current != &self.descriptor {
            return Err(HermesError::Security(format!(
                "MCP tool '{}' descriptor changed during the session",
                sanitize_mcp_error_text(&self.descriptor.name)
            )));
        }
        let result = self.client.call_tool(&self.descriptor.name, args).await?;
        Ok(ToolResult::ok(serde_json::to_string_pretty(&result)?))
    }
}

async fn resolve_url(
    raw_url: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
    let raw_url = raw_url.to_owned();
    tokio::task::spawn_blocking(move || {
        SsrfPolicy::resolve_and_validate_url(&raw_url, allow_private)
    })
    .await
    .map_err(|error| HermesError::Tool(format!("MCP URL resolution task failed: {error}")))?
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

async fn read_http_json<T>(response: Response) -> HermesResult<T>
where
    T: serde::de::DeserializeOwned,
{
    let event_stream = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.to_ascii_lowercase().starts_with("text/event-stream"));
    if response
        .content_length()
        .is_some_and(|length| length > MAX_MCP_RESPONSE_BYTES as u64)
    {
        return Err(HermesError::Protocol(format!(
            "MCP HTTP response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
        )));
    }
    let mut response = response;
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|err| http_error(&err))? {
        if bytes.len().saturating_add(chunk.len()) > MAX_MCP_RESPONSE_BYTES {
            return Err(HermesError::Protocol(format!(
                "MCP HTTP response exceeds {MAX_MCP_RESPONSE_BYTES} bytes"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    if event_stream {
        let events = std::str::from_utf8(&bytes)
            .map_err(|_| HermesError::Protocol("MCP SSE response is not valid UTF-8".to_owned()))?;
        let data = events
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .rfind(|data| !data.is_empty() && *data != "[DONE]")
            .ok_or_else(|| {
                HermesError::Protocol("MCP SSE response has no JSON data event".to_owned())
            })?;
        return Ok(serde_json::from_str(data)?);
    }
    Ok(serde_json::from_slice(&bytes)?)
}

fn http_error(error: &reqwest::Error) -> HermesError {
    let detail = error.to_string();
    let detail = error.url().map_or(detail.clone(), |url| {
        detail.replace(url.as_str(), "[REDACTED_URL]")
    });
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
            sanitize_mcp_name_segment("rs-worch", "server").unwrap(),
            "rs-worch"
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
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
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
            assert!(client.pins().snapshot().unwrap().is_empty());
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
        let client = Arc::new(EmptyDiscoveryClient {
            pins: Arc::new(ToolPinStore::new()),
        });
        let adapter =
            McpToolAdapter::new(client, test_descriptor("fleet\u{009b}\x1b_health")).unwrap();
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
}
