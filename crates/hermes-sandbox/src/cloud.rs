//! SSRF-guarded cloud sandbox terminal backends.
//!
//! Three production-hardened [`hermes_terminal::TerminalBackend`]
//! implementations — [`ModalTerminal`], [`DaytonaTerminal`], and
//! [`VercelSandboxTerminal`] — run commands inside remote sandbox services.
//! Every backend:
//!
//! - validates its API base URL against the fail-closed
//!   [`hermes_security::SsrfPolicy`] at construction and re-resolves and
//!   pins each request URL, refusing redirects entirely
//!   (`reqwest::redirect::Policy::none()`);
//! - never exposes credentials through `Debug`, which renders every token
//!   as `[REDACTED]`;
//! - bounds response bodies to [`MAX_CLOUD_BODY_BYTES`] with combined
//!   head-and-tail output capture and secret redaction; and
//! - tracks an explicit sandbox lifecycle through
//!   [`CloudSandboxBackend::create_sandbox`] and
//!   [`CloudSandboxBackend::destroy_sandbox`].
//!
//! The default SSRF posture refuses loopback, private, and metadata
//! destinations. [`ModalTerminal::with_allow_loopback_for_tests`] (and its
//! siblings) relaxes the address checks so local Axum mock servers can
//! exercise the full request/response lifecycle; it must never be enabled
//! against untrusted input.

use std::fmt::{self, Formatter};
use std::net::SocketAddr;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope, TerminalBackendKind};
use hermes_security::{Redactor, SsrfPolicy, reqwest_client_builder_with_extra_ca};
use hermes_terminal::{
    ExecOutput, ExecRequest, MAX_TIMEOUT_SECS, TerminalBackend, capture_bounded,
};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Method, Response, redirect};
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

/// Maximum bytes read from a single cloud sandbox HTTP response body.
///
/// The envelope bound is deliberately larger than the combined output default
/// so a response carrying two near-limit streams still parses.
pub const MAX_CLOUD_BODY_BYTES: usize = 1024 * 1024;

/// Default combined `stdout` + `stderr` output capture bound for cloud
/// executions, used when an [`ExecRequest`] carries no explicit
/// `max_output_bytes`.
pub const DEFAULT_CLOUD_OUTPUT_BYTES: usize = 256 * 1024;

/// Default request timeout in seconds for cloud sandbox calls.
pub const DEFAULT_CLOUD_TIMEOUT_SECS: u64 = 60;

/// Placeholder rendered for every credential field in `Debug` output.
const REDACTED: &str = "[REDACTED]";

/// Maximum concurrent blocking DNS lookups across cloud sandbox requests.
const DNS_LOOKUP_CONCURRENCY: usize = 16;

/// Timeout applied separately to acquiring a DNS lookup slot and awaiting DNS resolution.
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);

/// TCP/TLS connect timeout applied to pinned cloud sandbox HTTP clients.
const CLOUD_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

static DNS_SEMAPHORE: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(DNS_LOOKUP_CONCURRENCY);

/// Lifecycle and execution surface shared by every cloud sandbox backend.
///
/// Backends additionally implement [`hermes_terminal::TerminalBackend`], so
/// they can be wired anywhere a terminal is accepted; [`CloudSandboxBackend`]
/// adds the cloud-specific lifecycle (named execution, health probes, and
/// sandbox creation or destruction) on top.
#[async_trait]
pub trait CloudSandboxBackend: TerminalBackend {
    /// Stable backend label used in diagnostics, errors, and structured
    /// output.
    fn name(&self) -> &str;

    /// Execute `req` on the backend and return bounded, redacted output.
    ///
    /// Request `timeout_secs` and `max_output_bytes` overrides are clamped to
    /// the backend limits. Caller-supplied working directories and environment
    /// overrides are rejected because they refer to the caller's host, not the
    /// remote sandbox.
    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput>;

    /// Probe the backend health endpoint.
    ///
    /// Fails with an error when the endpoint is unreachable or answers with a
    /// non-success status.
    async fn health_check(&self) -> HermesResult<()>;

    /// Create a fresh server-side sandbox and start tracking it.
    ///
    /// Refuses to run while a sandbox created earlier is still active or
    /// being created; destroy it first.
    async fn create_sandbox(&self) -> HermesResult<String>;

    /// Destroy the tracked sandbox, returning whether one existed.
    ///
    /// When the destroy request fails, the sandbox stays tracked so the
    /// caller can retry.
    async fn destroy_sandbox(&self) -> HermesResult<bool>;

    /// Identifier of the sandbox created by
    /// [`CloudSandboxBackend::create_sandbox`], if one is active.
    fn sandbox_id(&self) -> Option<String>;
}

/// Wire contract for execution responses shared by all backends.
///
/// Accepts snake-case (`stdout`, `exit_code`) as well as camel-case
/// (`exitCode`) envelopes, and `output`/`result` as aliases for the standard
/// output stream. `exit_code` is required; missing streams default to empty.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CloudExecResponse {
    #[serde(default, alias = "output", alias = "result")]
    stdout: String,
    #[serde(default)]
    stderr: String,
    #[serde(alias = "exit_code")]
    exit_code: i32,
}

/// Limits and request-scoped redaction applied to one cloud execution.
struct CloudExecOptions<'a> {
    timeout_secs: u64,
    max_output_bytes: usize,
    secrets: Option<&'a SecretScope>,
}

/// Wire contract for sandbox creation responses.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateSandboxResponse {
    #[serde(alias = "id", alias = "sandbox_id")]
    sandbox_id: String,
}

/// Body bytes retained from one cloud HTTP response.
struct BoundedBody {
    bytes: Vec<u8>,
    truncated: bool,
}

/// Server-side sandbox tracked across create/destroy lifecycle calls.
///
/// State transitions are reserved atomically via RAII guards so concurrent
/// calls cannot race and dropped futures cannot wedge the slot:
/// `Idle -> Creating -> Active(id)` (rolled back to `Idle` on drop) and
/// `Active(id) -> Destroying -> Idle` (restored to `Active(id)` on drop).
#[derive(Default)]
struct SandboxSlot {
    state: Mutex<SandboxState>,
}

#[derive(Default)]
enum SandboxState {
    #[default]
    Idle,
    Creating,
    Active(String),
    Destroying,
}

/// Rolls a `Creating` [`SandboxSlot`] back to `Idle` unless committed.
struct ReserveGuard<'a> {
    slot: &'a SandboxSlot,
    armed: bool,
}

impl ReserveGuard<'_> {
    /// Promote the reserved slot to `Active` with the created identifier.
    fn commit(mut self, sandbox_id: String) {
        self.armed = false;
        self.slot.commit(sandbox_id);
    }
}

impl Drop for ReserveGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.rollback();
        }
    }
}

/// Restores a `Destroying` [`SandboxSlot`] back to `Active` unless finished.
struct DestroyGuard<'a> {
    slot: &'a SandboxSlot,
    sandbox_id: Option<String>,
}

impl DestroyGuard<'_> {
    /// Identifier of the sandbox currently being destroyed.
    fn sandbox_id(&self) -> &str {
        self.sandbox_id.as_deref().unwrap_or("")
    }

    /// Complete destruction and transition the slot to `Idle`.
    fn finish(mut self) {
        self.sandbox_id = None;
        self.slot.finish_destroy();
    }
}

impl Drop for DestroyGuard<'_> {
    fn drop(&mut self) {
        if let Some(sandbox_id) = self.sandbox_id.take() {
            self.slot.restore(sandbox_id);
        }
    }
}

impl SandboxSlot {
    /// Reserve the slot for creation, refusing when one is already active or in
    /// transition. Dropping the returned guard without calling
    /// [`ReserveGuard::commit`] rolls the slot back to `Idle`.
    fn reserve(&self) -> HermesResult<ReserveGuard<'_>> {
        let mut state = self.lock()?;
        if matches!(*state, SandboxState::Idle) {
            *state = SandboxState::Creating;
            Ok(ReserveGuard {
                slot: self,
                armed: true,
            })
        } else {
            Err(HermesError::Validation(
                "a cloud sandbox is already active or transitioning; wait or call destroy_sandbox first"
                    .to_owned(),
            ))
        }
    }

    /// Promote a reserved slot to `Active` with the created identifier.
    fn commit(&self, sandbox_id: String) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Creating)
        {
            *state = SandboxState::Active(sandbox_id);
        }
    }

    /// Return a failed or cancelled creation attempt to `Idle`.
    fn rollback(&self) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Creating)
        {
            *state = SandboxState::Idle;
        }
    }

    /// Identifier of the active sandbox, if any.
    fn active_id(&self) -> Option<String> {
        let Ok(state) = self.state.lock() else {
            return None;
        };
        match &*state {
            SandboxState::Active(id) => Some(id.clone()),
            _ => None,
        }
    }

    /// Take the active sandbox for destruction, marking the slot `Destroying`.
    ///
    /// Returns `None` (without touching the state) when no sandbox is active.
    /// Dropping the returned guard without calling [`DestroyGuard::finish`]
    /// restores the slot to `Active`.
    fn take_active(&self) -> Option<DestroyGuard<'_>> {
        let mut state = self.lock().ok()?;
        match std::mem::replace(&mut *state, SandboxState::Destroying) {
            SandboxState::Active(id) => Some(DestroyGuard {
                slot: self,
                sandbox_id: Some(id),
            }),
            other => {
                *state = other;
                None
            }
        }
    }

    /// Transition a `Destroying` slot to `Idle` once deletion succeeds.
    fn finish_destroy(&self) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Destroying)
        {
            *state = SandboxState::Idle;
        }
    }

    /// Restore a sandbox whose destruction request failed or was cancelled.
    fn restore(&self, sandbox_id: String) {
        if let Ok(mut state) = self.state.lock()
            && matches!(*state, SandboxState::Destroying)
        {
            *state = SandboxState::Active(sandbox_id);
        }
    }

    fn lock(&self) -> HermesResult<std::sync::MutexGuard<'_, SandboxState>> {
        self.state
            .lock()
            .map_err(|_| HermesError::Tool("cloud sandbox state lock poisoned".to_owned()))
    }
}

/// Connection settings for the Modal serverless sandbox backend.
#[derive(Clone)]
pub struct ModalConfig {
    /// Modal REST API base URL, for example `https://api.modal.com`.
    pub api_base_url: String,
    /// Modal workspace name used in run paths.
    pub workspace: String,
    /// Modal app name used in run paths.
    pub app_name: String,
    /// Container image requested for created sandboxes.
    pub image: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Modal key id sent as the `modal-key-id` header.
    pub token_id: Option<String>,
    /// Modal key secret sent as the `modal-key-secret` header.
    pub token_secret: Option<String>,
    /// Bearer token used when the key id/secret pair is absent.
    pub bearer_token: Option<String>,
}

impl ModalConfig {
    /// Create a config with the default image, timeout, and no credentials.
    pub fn new(
        api_base_url: impl Into<String>,
        workspace: impl Into<String>,
        app_name: impl Into<String>,
    ) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            workspace: workspace.into(),
            app_name: app_name.into(),
            image: "python:3.12".to_owned(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            token_id: None,
            token_secret: None,
            bearer_token: None,
        }
    }

    /// Set the container image for created sandboxes.
    #[must_use]
    pub fn with_image(mut self, image: impl Into<String>) -> Self {
        self.image = image.into();
        self
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a Modal key id/secret pair.
    #[must_use]
    pub fn with_modal_keys(
        mut self,
        token_id: impl Into<String>,
        token_secret: impl Into<String>,
    ) -> Self {
        self.token_id = Some(token_id.into());
        self.token_secret = Some(token_secret.into());
        self
    }

    /// Authenticate with a bearer token instead of a key pair.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("modal", &self.api_base_url, allow_private)?;
        validate_path_segment("modal", "workspace", &self.workspace)?;
        validate_path_segment("modal", "app name", &self.app_name)?;
        validate_label("modal", "image", &self.image)?;
        validate_timeout("modal", self.timeout_secs)
    }

    /// Build the authentication headers, refusing configurations without
    /// credentials.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        if let (Some(token_id), Some(token_secret)) = (&self.token_id, &self.token_secret) {
            let mut headers = HeaderMap::new();
            insert_header(&mut headers, "modal-key-id", token_id)?;
            insert_header(&mut headers, "modal-key-secret", token_secret)?;
            Ok(headers)
        } else if self.token_id.is_some() || self.token_secret.is_some() {
            Err(HermesError::Validation(
                "modal backend requires both a token id and a token secret".to_owned(),
            ))
        } else if let Some(token) = &self.bearer_token {
            bearer_headers(token)
        } else {
            Err(HermesError::Validation(
                "modal backend requires credentials: configure a token id/secret pair or a bearer token"
                    .to_owned(),
            ))
        }
    }
}

impl fmt::Debug for ModalConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalConfig")
            .field("api_base_url", &self.api_base_url)
            .field("workspace", &self.workspace)
            .field("app_name", &self.app_name)
            .field("image", &self.image)
            .field("timeout_secs", &self.timeout_secs)
            .field("token_id", &RedactedDebug(&self.token_id))
            .field("token_secret", &RedactedDebug(&self.token_secret))
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

/// Modal serverless sandbox backend.
///
/// Execution posts to `/v1/run/{workspace}/{app_name}`; sandbox lifecycle
/// calls use `/v1/sandboxes` and health probes use `/v1/health`.
pub struct ModalTerminal {
    config: ModalConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl ModalTerminal {
    /// Construct a Modal backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: ModalConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Modal backend allowing loopback and private targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply.
    pub fn with_allow_loopback_for_tests(
        config: ModalConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: ModalConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &ModalConfig {
        &self.config
    }
}

impl fmt::Debug for ModalTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for ModalTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Modal
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for ModalTerminal {
    fn name(&self) -> &str {
        "modal"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "modal")?;
        let headers = self.config.auth_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let secrets = req.secrets.clone();
        let mut body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        if let Some(sandbox_id) = self.sandbox.active_id() {
            body["sandbox_id"] = json!(sandbox_id);
        }
        let url = format!(
            "{}/v1/run/{}/{}",
            self.config.base_prefix(),
            self.config.workspace,
            self.config.app_name
        );
        exec_via_cloud(
            "modal",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: secrets.as_deref(),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let url = format!("{}/v1/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "modal",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.config.timeout_secs,
            secrets: None,
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "modal",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.auth_headers()?,
            json!({
                "workspace": self.config.workspace,
                "app_name": self.config.app_name,
                "image": self.config.image,
            }),
            self.config.timeout_secs,
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "modal",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.auth_headers()?,
            self.config.timeout_secs,
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }
}

/// Connection settings for the Daytona workspace sandbox backend.
#[derive(Clone)]
pub struct DaytonaConfig {
    /// Daytona REST API base URL.
    pub api_base_url: String,
    /// Default sandbox (or target) identifier commands are routed to.
    pub sandbox_id: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Bearer token sent as the `Authorization` header.
    pub bearer_token: Option<String>,
}

impl DaytonaConfig {
    /// Create a config with the default timeout and no credentials.
    pub fn new(api_base_url: impl Into<String>, sandbox_id: impl Into<String>) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            sandbox_id: sandbox_id.into(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            bearer_token: None,
        }
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a bearer token.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("daytona", &self.api_base_url, allow_private)?;
        validate_path_segment("daytona", "sandbox id", &self.sandbox_id)?;
        validate_timeout("daytona", self.timeout_secs)
    }

    /// Build the authentication headers, refusing configurations without a
    /// token.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        let Some(token) = &self.bearer_token else {
            return Err(HermesError::Validation(
                "daytona backend requires a bearer token".to_owned(),
            ));
        };
        bearer_headers(token)
    }
}

impl fmt::Debug for DaytonaConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaytonaConfig")
            .field("api_base_url", &self.api_base_url)
            .field("sandbox_id", &self.sandbox_id)
            .field("timeout_secs", &self.timeout_secs)
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

/// Daytona workspace sandbox backend.
///
/// Execution posts to `/v1/sandboxes/{sandbox_id}/execute`, preferring a
/// sandbox created through [`CloudSandboxBackend::create_sandbox`] over the
/// configured target; lifecycle calls use `/v1/sandboxes` and health probes
/// use `/health`.
pub struct DaytonaTerminal {
    config: DaytonaConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl DaytonaTerminal {
    /// Construct a Daytona backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: DaytonaConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Daytona backend allowing loopback and private targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply.
    pub fn with_allow_loopback_for_tests(
        config: DaytonaConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: DaytonaConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &DaytonaConfig {
        &self.config
    }
}

impl fmt::Debug for DaytonaTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaytonaTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for DaytonaTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Daytona
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for DaytonaTerminal {
    fn name(&self) -> &str {
        "daytona"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "daytona")?;
        let headers = self.config.auth_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let secrets = req.secrets.clone();
        let target = self
            .sandbox
            .active_id()
            .unwrap_or_else(|| self.config.sandbox_id.clone());
        validate_path_segment("daytona", "sandbox id", &target)?;
        let url = format!(
            "{}/v1/sandboxes/{target}/execute",
            self.config.base_prefix()
        );
        let body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        exec_via_cloud(
            "daytona",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: secrets.as_deref(),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let url = format!("{}/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "daytona",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.config.timeout_secs,
            secrets: None,
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "daytona",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.auth_headers()?,
            json!({"target": self.config.sandbox_id}),
            self.config.timeout_secs,
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "daytona",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.auth_headers()?,
            self.config.timeout_secs,
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }
}

/// Connection settings for the Vercel Sandbox backend.
#[derive(Clone)]
pub struct VercelSandboxConfig {
    /// Vercel Sandbox REST API base URL.
    pub api_base_url: String,
    /// Project identifier sent as the `x-vercel-project-id` header and used
    /// in execution paths.
    pub project_id: String,
    /// Team identifier sent as the `x-vercel-team-id` header.
    pub team_id: String,
    /// Runtime requested for executions, for example `node` or `python`.
    pub runtime: String,
    /// Request timeout in seconds.
    pub timeout_secs: u64,
    /// Bearer token sent as the `Authorization` header.
    pub bearer_token: Option<String>,
}

impl VercelSandboxConfig {
    /// Create a config with the default runtime, timeout, and no credentials.
    pub fn new(
        api_base_url: impl Into<String>,
        project_id: impl Into<String>,
        team_id: impl Into<String>,
    ) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            project_id: project_id.into(),
            team_id: team_id.into(),
            runtime: "node".to_owned(),
            timeout_secs: DEFAULT_CLOUD_TIMEOUT_SECS,
            bearer_token: None,
        }
    }

    /// Set the runtime requested for executions.
    #[must_use]
    pub fn with_runtime(mut self, runtime: impl Into<String>) -> Self {
        self.runtime = runtime.into();
        self
    }

    /// Set the request timeout in seconds.
    #[must_use]
    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs;
        self
    }

    /// Authenticate with a bearer token.
    #[must_use]
    pub fn with_bearer_token(mut self, token: impl Into<String>) -> Self {
        self.bearer_token = Some(token.into());
        self
    }

    /// API base URL without a trailing slash.
    fn base_prefix(&self) -> &str {
        self.api_base_url.trim_end_matches('/')
    }

    /// Validate the config against the SSRF policy and path rules.
    fn validate(&self, allow_private: bool) -> HermesResult<()> {
        validate_base_url("vercel sandbox", &self.api_base_url, allow_private)?;
        validate_path_segment("vercel sandbox", "project id", &self.project_id)?;
        validate_label("vercel sandbox", "team id", &self.team_id)?;
        validate_label("vercel sandbox", "runtime", &self.runtime)?;
        validate_timeout("vercel sandbox", self.timeout_secs)
    }

    /// Build the authentication and project/team headers shared by Vercel
    /// sandbox API calls.
    fn request_headers(&self) -> HermesResult<HeaderMap> {
        let mut headers = self.auth_headers()?;
        insert_header(&mut headers, "x-vercel-project-id", &self.project_id)?;
        insert_header(&mut headers, "x-vercel-team-id", &self.team_id)?;
        Ok(headers)
    }

    /// Build the authentication headers, refusing configurations without a
    /// token.
    fn auth_headers(&self) -> HermesResult<HeaderMap> {
        let Some(token) = &self.bearer_token else {
            return Err(HermesError::Validation(
                "vercel sandbox backend requires a bearer token".to_owned(),
            ));
        };
        bearer_headers(token)
    }
}

impl fmt::Debug for VercelSandboxConfig {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelSandboxConfig")
            .field("api_base_url", &self.api_base_url)
            .field("project_id", &self.project_id)
            .field("team_id", &self.team_id)
            .field("runtime", &self.runtime)
            .field("timeout_secs", &self.timeout_secs)
            .field("bearer_token", &RedactedDebug(&self.bearer_token))
            .finish()
    }
}

/// Vercel Sandbox backend.
///
/// Execution posts to `/v1/sandboxes/{project_id}/execute` with
/// `x-vercel-project-id` and `x-vercel-team-id` headers; lifecycle calls use
/// `/v1/sandboxes` and health probes use `/v1/health`.
pub struct VercelSandboxTerminal {
    config: VercelSandboxConfig,
    allow_private: bool,
    sandbox: SandboxSlot,
}

impl VercelSandboxTerminal {
    /// Construct a Vercel Sandbox backend with the fail-closed SSRF policy.
    ///
    /// Refuses loopback, private, and metadata API base URLs.
    pub fn new(config: VercelSandboxConfig) -> HermesResult<Self> {
        Self::build(config, false)
    }

    /// Construct a Vercel Sandbox backend allowing loopback and private
    /// targets.
    ///
    /// Intended exclusively for local mock-server tests; scheme and embedded
    /// credential checks still apply.
    pub fn with_allow_loopback_for_tests(
        config: VercelSandboxConfig,
        allow_loopback: bool,
    ) -> HermesResult<Self> {
        Self::build(config, allow_loopback)
    }

    fn build(config: VercelSandboxConfig, allow_private: bool) -> HermesResult<Self> {
        config.validate(allow_private)?;
        Ok(Self {
            config,
            allow_private,
            sandbox: SandboxSlot::default(),
        })
    }

    /// Configuration backing this terminal (credentials redacted in `Debug`).
    #[must_use]
    pub fn config(&self) -> &VercelSandboxConfig {
        &self.config
    }
}

impl fmt::Debug for VercelSandboxTerminal {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelSandboxTerminal")
            .field("config", &self.config)
            .field("allow_private", &self.allow_private)
            .field("sandbox_id", &self.sandbox.active_id())
            .finish()
    }
}

#[async_trait]
impl TerminalBackend for VercelSandboxTerminal {
    fn kind(&self) -> TerminalBackendKind {
        TerminalBackendKind::Vercel
    }

    fn max_timeout_secs(&self) -> u64 {
        self.config.timeout_secs.clamp(1, MAX_TIMEOUT_SECS)
    }

    fn max_output_bytes(&self) -> Option<usize> {
        Some(DEFAULT_CLOUD_OUTPUT_BYTES)
    }

    async fn execute(&self, req: &ExecRequest) -> HermesResult<ExecOutput> {
        self.exec(req.clone()).await
    }
}

#[async_trait]
impl CloudSandboxBackend for VercelSandboxTerminal {
    fn name(&self) -> &str {
        "vercel-sandbox"
    }

    async fn exec(&self, req: ExecRequest) -> HermesResult<ExecOutput> {
        validate_cloud_exec_request(&req, "vercel sandbox")?;
        let headers = self.config.request_headers()?;
        let timeout_secs = clamp_cloud_timeout(req.timeout_secs, self.max_timeout_secs());
        let bound = clamp_cloud_output(
            req.max_output_bytes,
            self.max_output_bytes()
                .unwrap_or(DEFAULT_CLOUD_OUTPUT_BYTES),
        );
        let secrets = req.secrets.clone();
        let mut body = json!({
            "command": req.command,
            "env": req.env,
            "timeout_secs": timeout_secs,
        });
        if let Some(sandbox_id) = self.sandbox.active_id() {
            body["sandbox_id"] = json!(sandbox_id);
        }
        let url = format!(
            "{}/v1/sandboxes/{}/execute",
            self.config.base_prefix(),
            self.config.project_id
        );
        exec_via_cloud(
            "vercel sandbox",
            url,
            self.allow_private,
            headers,
            body,
            CloudExecOptions {
                timeout_secs,
                max_output_bytes: bound,
                secrets: secrets.as_deref(),
            },
        )
        .await
    }

    async fn health_check(&self) -> HermesResult<()> {
        let url = format!("{}/v1/health", self.config.base_prefix());
        send_json_request(JsonRequest {
            backend: "vercel sandbox",
            raw_url: &url,
            allow_private: self.allow_private,
            method: Method::GET,
            headers: HeaderMap::new(),
            body: None,
            timeout_secs: self.config.timeout_secs,
            secrets: None,
        })
        .await?;
        Ok(())
    }

    async fn create_sandbox(&self) -> HermesResult<String> {
        create_sandbox_on_cloud(
            "vercel sandbox",
            &self.sandbox,
            format!("{}/v1/sandboxes", self.config.base_prefix()),
            self.allow_private,
            self.config.request_headers()?,
            json!({
                "project_id": self.config.project_id,
                "team_id": self.config.team_id,
                "runtime": self.config.runtime,
            }),
            self.config.timeout_secs,
        )
        .await
    }

    async fn destroy_sandbox(&self) -> HermesResult<bool> {
        destroy_sandbox_on_cloud(
            "vercel sandbox",
            &self.sandbox,
            self.config.base_prefix(),
            self.allow_private,
            self.config.request_headers()?,
            self.config.timeout_secs,
        )
        .await
    }

    fn sandbox_id(&self) -> Option<String> {
        self.sandbox.active_id()
    }
}

/// Clamp an optional request timeout to the backend's configured maximum.
fn clamp_cloud_timeout(requested: Option<u64>, maximum: u64) -> u64 {
    let maximum = maximum.clamp(1, MAX_TIMEOUT_SECS);
    requested.map_or(maximum, |value| value.clamp(1, maximum))
}

/// Clamp an optional request output limit to the backend's maximum.
fn clamp_cloud_output(requested: Option<usize>, maximum: usize) -> usize {
    requested.unwrap_or(maximum).min(maximum)
}

/// Reject host-local execution settings before any cloud request is sent.
fn validate_cloud_exec_request(req: &ExecRequest, backend: &str) -> HermesResult<()> {
    if !req.env.is_empty() {
        return Err(HermesError::Security(format!(
            "custom environment variables are not supported by the {backend} terminal backend"
        )));
    }
    if req.cwd.is_some() {
        return Err(HermesError::Security(format!(
            "custom working directories are not supported by the {backend} terminal backend"
        )));
    }
    Ok(())
}

/// Redact request-scoped secrets while preserving execution error categories.
fn redact_cloud_error(error: HermesError, secrets: Option<&SecretScope>) -> HermesError {
    match error {
        HermesError::Security(message) => {
            HermesError::Security(Redactor::redact_text(&message, secrets))
        }
        HermesError::Tool(message) => HermesError::Tool(Redactor::redact_text(&message, secrets)),
        HermesError::Protocol(message) => {
            HermesError::Protocol(Redactor::redact_text(&message, secrets))
        }
        HermesError::Timeout(message) => {
            HermesError::Timeout(Redactor::redact_text(&message, secrets))
        }
        other => other,
    }
}

/// Execute one command against a cloud sandbox and map the response.
async fn exec_via_cloud(
    backend: &str,
    raw_url: String,
    allow_private: bool,
    headers: HeaderMap,
    body: Value,
    options: CloudExecOptions<'_>,
) -> HermesResult<ExecOutput> {
    let started = Instant::now();
    let response = send_json_request(JsonRequest {
        backend,
        raw_url: &raw_url,
        allow_private,
        method: Method::POST,
        headers,
        body: Some(&body),
        timeout_secs: options.timeout_secs,
        secrets: options.secrets,
    })
    .await
    .map_err(|error| redact_cloud_error(error, options.secrets))?;
    let parsed: CloudExecResponse = serde_json::from_slice(&response.bytes).map_err(|error| {
        let message = format!(
            "{backend} execution response was not valid JSON (the body bound may have been exceeded): {error}"
        );
        HermesError::Protocol(Redactor::redact_text(&message, options.secrets))
    })?;
    let (stdout, stderr, output_truncated) = bounded_streams(
        &parsed.stdout,
        &parsed.stderr,
        options.max_output_bytes,
        options.secrets,
    );
    Ok(ExecOutput {
        exit_code: parsed.exit_code,
        stdout,
        stderr,
        truncated: response.truncated || output_truncated,
        timed_out: false,
        duration_ms: duration_millis(started.elapsed()),
    })
}

/// Create a sandbox server-side and commit it into the tracked slot.
async fn create_sandbox_on_cloud(
    backend: &str,
    slot: &SandboxSlot,
    raw_url: String,
    allow_private: bool,
    headers: HeaderMap,
    body: Value,
    timeout_secs: u64,
) -> HermesResult<String> {
    let guard = slot.reserve()?;
    let response = send_json_request(JsonRequest {
        backend,
        raw_url: &raw_url,
        allow_private,
        method: Method::POST,
        headers,
        body: Some(&body),
        timeout_secs,
        secrets: None,
    })
    .await?;
    let parsed: CreateSandboxResponse =
        serde_json::from_slice(&response.bytes).map_err(|error| {
            let message =
                format!("{backend} sandbox creation response was not valid JSON: {error}");
            HermesError::Protocol(Redactor::redact_text(&message, None))
        })?;
    validate_path_segment(backend, "sandbox id", &parsed.sandbox_id)?;
    guard.commit(parsed.sandbox_id.clone());
    Ok(parsed.sandbox_id)
}

/// Destroy the tracked sandbox, restoring it when the request fails or is
/// cancelled.
async fn destroy_sandbox_on_cloud(
    backend: &str,
    slot: &SandboxSlot,
    base_prefix: &str,
    allow_private: bool,
    headers: HeaderMap,
    timeout_secs: u64,
) -> HermesResult<bool> {
    let Some(guard) = slot.take_active() else {
        return Ok(false);
    };
    let sandbox_id = guard.sandbox_id();
    validate_path_segment(backend, "sandbox id", sandbox_id)?;
    let url = format!("{base_prefix}/v1/sandboxes/{sandbox_id}");
    send_json_request(JsonRequest {
        backend,
        raw_url: &url,
        allow_private,
        method: Method::DELETE,
        headers,
        body: None,
        timeout_secs,
        secrets: None,
    })
    .await?;
    guard.finish();
    Ok(true)
}

/// Validate `raw_url` against [`SsrfPolicy`] and require HTTPS when private
/// targets are disallowed.
fn validate_base_url(backend: &str, raw_url: &str, allow_private: bool) -> HermesResult<()> {
    let url = SsrfPolicy::validate_url(raw_url, allow_private)
        .map_err(|error| sanitize_url_error(error, raw_url))?;
    if !allow_private && url.scheme() != "https" {
        return Err(HermesError::Security(format!(
            "{backend} API base URL must use https when private targets are disallowed"
        )));
    }
    Ok(())
}

/// Resolve and validate `raw_url` off the async executor with bounded
/// concurrency and timeouts.
///
/// Combines [`SsrfPolicy::resolve_and_validate_url`] with a 16-permit global
/// semaphore (held inside `spawn_blocking` for the duration of the lookup) and
/// separate 10-second acquire and resolution timeouts.
async fn resolve_url(
    backend: &str,
    raw_url: &str,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    validate_base_url(backend, raw_url, allow_private)?;
    let permit = tokio::time::timeout(DNS_LOOKUP_TIMEOUT, DNS_SEMAPHORE.acquire())
        .await
        .map_err(|_| {
            HermesError::Timeout(format!("{backend} timed out waiting for a DNS lookup slot"))
        })?
        .map_err(|error| {
            HermesError::Tool(format!("{backend} DNS lookup semaphore failed: {error}"))
        })?;
    let owned_url = raw_url.to_owned();
    let handle = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&owned_url, allow_private)
            .map_err(|error| sanitize_url_error(error, &owned_url))
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, handle)
        .await
        .map_err(|_| HermesError::Timeout(format!("{backend} DNS lookup timed out")))?
        .map_err(|error| {
            HermesError::Tool(format!("{backend} URL resolution task failed: {error}"))
        })?
}

/// Strip credentials, paths, query strings, and fragments for `raw_url` from
/// `message` and apply built-in secret redaction.
fn sanitize_url_message(message: &str, raw_url: &str) -> String {
    let mut sanitized = message.to_owned();
    let trimmed = raw_url.trim();
    if !trimmed.is_empty() {
        let parsed = Url::parse(trimmed).ok();
        let replacement = parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() {
                    return "[REDACTED_URL]".to_owned();
                }
                match url.host_str() {
                    Some(host) => match url.port() {
                        Some(port) => format!("{}://{host}:{port}", url.scheme()),
                        None => format!("{}://{host}", url.scheme()),
                    },
                    None => "[REDACTED_URL]".to_owned(),
                }
            },
        );
        sanitized = sanitized.replace(raw_url, &replacement);
        if !trimmed.is_empty() && trimmed != raw_url {
            sanitized = sanitized.replace(trimmed, &replacement);
        }
        if let Some(url) = parsed {
            sanitized = sanitized.replace(url.as_str(), &replacement);
            if let Some(query) = url.query().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("?{query}"), "");
                sanitized = sanitized.replace(query, REDACTED);
            }
            if let Some(fragment) = url.fragment().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(&format!("#{fragment}"), "");
                sanitized = sanitized.replace(fragment, REDACTED);
            }
            if !url.username().is_empty() {
                let authority = match url.password() {
                    Some(password) => format!("{}:{password}@", url.username()),
                    None => format!("{}@", url.username()),
                };
                sanitized = sanitized.replace(&authority, "");
            } else if let Some(password) = url.password() {
                sanitized = sanitized.replace(&format!(":{password}@"), "");
            }
            if let Some(password) = url.password().filter(|value| !value.is_empty()) {
                sanitized = sanitized.replace(password, REDACTED);
            }
        }
    }
    Redactor::redact_text(&sanitized, None)
}

/// Sanitize any occurrence of `raw_url` embedded inside `error`.
fn sanitize_url_error(error: HermesError, raw_url: &str) -> HermesError {
    match error {
        HermesError::Config(message) => {
            HermesError::Config(sanitize_url_message(&message, raw_url))
        }
        HermesError::Io(io_error) => HermesError::Io(std::io::Error::new(
            io_error.kind(),
            sanitize_url_message(&io_error.to_string(), raw_url),
        )),
        HermesError::Serialization(message) => {
            HermesError::Serialization(sanitize_url_message(&message, raw_url))
        }
        HermesError::NotFound(message) => {
            HermesError::NotFound(sanitize_url_message(&message, raw_url))
        }
        HermesError::Security(message) => {
            HermesError::Security(sanitize_url_message(&message, raw_url))
        }
        HermesError::Provider(message) => {
            HermesError::Provider(sanitize_url_message(&message, raw_url))
        }
        HermesError::Tool(message) => HermesError::Tool(sanitize_url_message(&message, raw_url)),
        HermesError::Storage(message) => {
            HermesError::Storage(sanitize_url_message(&message, raw_url))
        }
        HermesError::Conflict(message) => {
            HermesError::Conflict(sanitize_url_message(&message, raw_url))
        }
        HermesError::Protocol(message) => {
            HermesError::Protocol(sanitize_url_message(&message, raw_url))
        }
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_url_message(&message, raw_url))
        }
        HermesError::Cancelled(message) => {
            HermesError::Cancelled(sanitize_url_message(&message, raw_url))
        }
        HermesError::Timeout(message) => {
            HermesError::Timeout(sanitize_url_message(&message, raw_url))
        }
    }
}

/// Build a proxy-free, redirect-refusing client pinned to the resolved addresses.
fn pinned_client(url: &Url, addrs: &[SocketAddr], timeout_secs: u64) -> HermesResult<Client> {
    let mut builder = reqwest_client_builder_with_extra_ca()
        .no_proxy()
        .redirect(redirect::Policy::none())
        .connect_timeout(CLOUD_CONNECT_TIMEOUT)
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .user_agent(concat!("hermes-sandbox/", env!("CARGO_PKG_VERSION")));
    if let Some(url::Host::Domain(domain)) = url.host() {
        builder = builder.resolve_to_addrs(domain, addrs);
    }
    builder.build().map_err(|error| {
        HermesError::Tool(format!(
            "failed to build cloud HTTP client: {}",
            error.without_url()
        ))
    })
}

/// Parameters for one SSRF-guarded JSON request to a cloud sandbox backend.
struct JsonRequest<'a> {
    backend: &'a str,
    raw_url: &'a str,
    allow_private: bool,
    method: Method,
    headers: HeaderMap,
    body: Option<&'a Value>,
    timeout_secs: u64,
    secrets: Option<&'a SecretScope>,
}

/// Send one JSON request and return its bounded response body.
///
/// Non-success statuses fail with a redacted body preview (redacting before
/// truncating to 256 chars); redirects are never followed and each URL is
/// re-resolved through the SSRF policy.
async fn send_json_request(spec: JsonRequest<'_>) -> HermesResult<BoundedBody> {
    let (url, addrs) = resolve_url(spec.backend, spec.raw_url, spec.allow_private).await?;
    let client = pinned_client(&url, &addrs, spec.timeout_secs)?;
    let mut request = client.request(spec.method, url).headers(spec.headers);
    if let Some(payload) = spec.body {
        request = request.json(payload);
    }
    let response = request
        .send()
        .await
        .map_err(|error| transport_error(spec.backend, spec.timeout_secs, error, spec.secrets))?;
    let status = response.status();
    let bounded = read_bounded_response(response, spec.secrets).await?;
    if !status.is_success() {
        let decoded = String::from_utf8_lossy(&bounded.bytes);
        let preview = char_preview(&Redactor::redact_text(&decoded, spec.secrets), 256);
        return Err(HermesError::Tool(format!(
            "{} sandbox request failed with HTTP status {status}: {preview}",
            spec.backend
        )));
    }
    Ok(bounded)
}

/// Read at most [`MAX_CLOUD_BODY_BYTES`] from `response`.
async fn read_bounded_response(
    mut response: Response,
    secrets: Option<&SecretScope>,
) -> HermesResult<BoundedBody> {
    let mut bytes = Vec::new();
    let mut truncated = response
        .content_length()
        .is_some_and(|length| length > MAX_CLOUD_BODY_BYTES as u64);
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        let sanitized = Redactor::redact_text(&error.without_url().to_string(), secrets);
        HermesError::Tool(format!("cloud response body read failed: {sanitized}"))
    })? {
        let remaining = MAX_CLOUD_BODY_BYTES.saturating_sub(bytes.len());
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
        if bytes.len() == MAX_CLOUD_BODY_BYTES {
            truncated = truncated
                || response
                    .content_length()
                    .is_none_or(|length| length > bytes.len() as u64);
            if truncated {
                break;
            }
        }
    }
    Ok(BoundedBody { bytes, truncated })
}

/// Classify a transport failure, mapping request timeouts to the timeout
/// error category.
fn transport_error(
    backend: &str,
    timeout_secs: u64,
    error: reqwest::Error,
    secrets: Option<&SecretScope>,
) -> HermesError {
    if error.is_timeout() {
        HermesError::Timeout(format!(
            "{backend} sandbox request timed out after {}s",
            timeout_secs.max(1)
        ))
    } else {
        let sanitized = Redactor::redact_text(&error.without_url().to_string(), secrets);
        HermesError::Tool(format!("{backend} sandbox request failed: {sanitized}"))
    }
}

/// Apply one combined output budget, redacting before truncating so small
/// bounds cannot split a secret across `TRUNCATION_MARKER`.
fn bounded_streams(
    stdout: &str,
    stderr: &str,
    max_bytes: usize,
    secrets: Option<&SecretScope>,
) -> (String, String, bool) {
    let stdout_redacted = Redactor::redact_text(stdout, secrets);
    let stderr_redacted = Redactor::redact_text(stderr, secrets);
    let stderr_max_bytes = max_bytes.saturating_sub(stdout_redacted.len().min(max_bytes));
    let (stdout, stdout_truncated) = capture_bounded(stdout_redacted.as_bytes(), max_bytes);
    let (stderr, stderr_truncated) = capture_bounded(stderr_redacted.as_bytes(), stderr_max_bytes);
    (stdout, stderr, stdout_truncated || stderr_truncated)
}

/// Build a bearer `Authorization` header map.
fn bearer_headers(token: &str) -> HermesResult<HeaderMap> {
    let mut headers = HeaderMap::new();
    let value = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
        HermesError::Validation("bearer token contains invalid header characters".to_owned())
    })?;
    headers.insert(AUTHORIZATION, value);
    Ok(headers)
}

/// Insert one static-named header with a validated value.
fn insert_header(headers: &mut HeaderMap, name: &'static str, value: &str) -> HermesResult<()> {
    let header_name = HeaderName::from_static(name);
    let header_value = HeaderValue::from_str(value).map_err(|_| {
        HermesError::Validation(format!("{name} contains invalid header characters"))
    })?;
    headers.insert(header_name, header_value);
    Ok(())
}

/// Reject URL path segments that could escape or rewrite the request target.
fn validate_path_segment(backend: &str, label: &str, value: &str) -> HermesResult<()> {
    let invalid = value.is_empty()
        || value.len() > 128
        || matches!(value, "." | "..")
        || value
            .chars()
            .any(|c| c.is_control() || matches!(c, '/' | '\\' | '?' | '#' | '%'));
    if invalid {
        return Err(HermesError::Validation(format!(
            "{backend} {label} must be 1-128 characters without '.', '..', separators, percent signs, or control characters"
        )));
    }
    Ok(())
}

/// Reject free-form labels (used in request bodies) that are empty or carry
/// control characters.
fn validate_label(backend: &str, label: &str, value: &str) -> HermesResult<()> {
    let invalid =
        value.trim().is_empty() || value.len() > 256 || value.chars().any(char::is_control);
    if invalid {
        return Err(HermesError::Validation(format!(
            "{backend} {label} must be 1-256 characters without control characters"
        )));
    }
    Ok(())
}

/// Reject zero timeouts, which would produce busy-failing requests.
fn validate_timeout(backend: &str, timeout_secs: u64) -> HermesResult<()> {
    if timeout_secs == 0 {
        return Err(HermesError::Validation(format!(
            "{backend} timeout must be at least one second"
        )));
    }
    Ok(())
}

/// Render an optional credential as `Some("[REDACTED]")` or `None` in Debug
/// output.
struct RedactedDebug<'a>(&'a Option<String>);

impl fmt::Debug for RedactedDebug<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(_) => write!(f, "Some(\"{REDACTED}\")"),
            None => f.write_str("None"),
        }
    }
}

/// Retain at most `max_chars` Unicode scalar values from a string.
fn char_preview(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Convert a duration to milliseconds without wrapping on 32-bit targets.
fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::needless_pass_by_value
)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::extract::{Request, State};
    use axum::http::StatusCode;
    use axum::response::Json;
    use axum::routing::{delete, get, post};
    use hermes_terminal::TRUNCATION_MARKER;
    use std::sync::Arc;

    type SharedRequests = Arc<Mutex<Vec<RecordedRequest>>>;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Value,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }
    }

    fn exec_request(command: &str) -> ExecRequest {
        ExecRequest {
            command: command.to_owned(),
            ..ExecRequest::default()
        }
    }

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}")
    }

    async fn record(state: &SharedRequests, request: Request) {
        let method = request.method().to_string();
        let path = request.uri().path().to_string();
        let headers = request
            .headers()
            .iter()
            .filter_map(|(name, value)| Some((name.to_string(), value.to_str().ok()?.to_string())))
            .collect();
        let bytes = axum::body::to_bytes(request.into_body(), MAX_CLOUD_BODY_BYTES + 4096)
            .await
            .unwrap_or_default();
        let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        state.lock().unwrap().push(RecordedRequest {
            method,
            path,
            headers,
            body,
        });
    }

    async fn modal_run(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"stdout": "modal-out", "stderr": "modal-err", "exit_code": 0}))
    }

    async fn modal_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"sandbox_id": "sb-modal-1"}))
    }

    async fn modal_delete(State(state): State<SharedRequests>, request: Request) -> StatusCode {
        record(&state, request).await;
        StatusCode::OK
    }

    async fn modal_broken(
        State(state): State<SharedRequests>,
        request: Request,
    ) -> (StatusCode, &'static str) {
        record(&state, request).await;
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "backend exploded: opaque-cloud-error-secret",
        )
    }

    async fn modal_secret(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(
            json!({"stdout": "token=leaked-secret-value-987", "stderr": "opaque-cloud-request-secret", "exit_code": 0}),
        )
    }

    async fn modal_large(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"stdout": "x".repeat(512 * 1024), "stderr": "", "exit_code": 0}))
    }

    async fn modal_huge(State(state): State<SharedRequests>, request: Request) -> String {
        record(&state, request).await;
        "y".repeat(MAX_CLOUD_BODY_BYTES + 8192)
    }

    async fn ok_health(State(state): State<SharedRequests>, request: Request) -> StatusCode {
        record(&state, request).await;
        StatusCode::OK
    }

    async fn daytona_execute(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"result": "daytona-out", "stderr": "daytona-err", "exit_code": 4}))
    }

    async fn daytona_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"id": "sbx-daytona-7"}))
    }

    async fn vercel_execute(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"output": "vercel-out", "exitCode": 2}))
    }

    async fn vercel_create(State(state): State<SharedRequests>, request: Request) -> Json<Value> {
        record(&state, request).await;
        Json(json!({"sandboxId": "sb-vercel-9"}))
    }

    fn modal_terminal(endpoint: &str) -> ModalTerminal {
        ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo")
                .with_modal_keys("modal-id-123", "modal-secret-456"),
            true,
        )
        .unwrap()
    }

    #[test]
    fn cloud_backends_report_configured_limits() {
        let modal = ModalTerminal::new(
            ModalConfig::new("https://api.modal.com", "ws", "app")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("modal-token"),
        )
        .unwrap();
        let daytona = DaytonaTerminal::new(
            DaytonaConfig::new("https://api.daytona.example", "sbx")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("daytona-token"),
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::new(
            VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                .with_timeout_secs(u64::MAX)
                .with_bearer_token("vercel-token"),
        )
        .unwrap();

        let backends: [&dyn TerminalBackend; 3] = [&modal, &daytona, &vercel];
        for backend in backends {
            assert_eq!(backend.max_timeout_secs(), MAX_TIMEOUT_SECS);
            assert_eq!(backend.max_output_bytes(), Some(DEFAULT_CLOUD_OUTPUT_BYTES));
        }
    }

    #[test]
    fn cloud_request_limits_are_clamped() {
        assert_eq!(clamp_cloud_timeout(None, 30), 30);
        assert_eq!(clamp_cloud_timeout(Some(0), 30), 1);
        assert_eq!(clamp_cloud_timeout(Some(u64::MAX), 30), 30);
        assert_eq!(clamp_cloud_output(None, 128), 128);
        assert_eq!(clamp_cloud_output(Some(0), 128), 0);
        assert_eq!(clamp_cloud_output(Some(usize::MAX), 128), 128);
    }

    #[test]
    fn cloud_output_limit_is_shared_by_stdout_and_stderr() {
        let stdout = "x".repeat(32);
        let stderr = "y".repeat(32);
        let (stdout, stderr, truncated) = bounded_streams(&stdout, &stderr, 16, None);
        assert!(truncated);
        assert!(stdout.contains(TRUNCATION_MARKER));
        assert_eq!(stderr, TRUNCATION_MARKER);
        let retained = stdout.replace(TRUNCATION_MARKER, "").len()
            + stderr.replace(TRUNCATION_MARKER, "").len();
        assert_eq!(retained, 16);

        // Redaction runs before truncation so a tight max_output_bytes cannot
        // split a secret across TRUNCATION_MARKER and leak its halves.
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_SPLIT_SECRET", "opaque-cloud-request-secret")
            .unwrap();
        let (out, err, _) = bounded_streams(
            "opaque-cloud-request-secret",
            "opaque-cloud-request-secret",
            26,
            Some(&secrets),
        );
        assert!(!out.contains("opaque-cloud"), "{out}");
        assert!(!out.contains("equest-secret"), "{out}");
        assert!(!err.contains("opaque-cloud"), "{err}");
        assert!(!err.contains("equest-secret"), "{err}");
        assert_eq!(out, "[REDACTED]");
        assert_eq!(err, "[REDACTED]");
    }

    #[tokio::test]
    async fn cloud_backends_reject_host_cwd_and_environment() {
        let modal = ModalTerminal::new(
            ModalConfig::new("https://api.modal.com", "ws", "app").with_bearer_token("t"),
        )
        .unwrap();
        let daytona = DaytonaTerminal::new(
            DaytonaConfig::new("https://api.daytona.example", "sbx").with_bearer_token("t"),
        )
        .unwrap();
        let vercel = VercelSandboxTerminal::new(
            VercelSandboxConfig::new("https://api.vercel.example", "project", "team")
                .with_bearer_token("t"),
        )
        .unwrap();

        let backends: [&dyn TerminalBackend; 3] = [&modal, &daytona, &vercel];
        for backend in backends {
            let mut cwd_request = exec_request("printf should-not-run");
            cwd_request.cwd = Some("/tmp".into());
            let error = backend.execute(&cwd_request).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)));
            assert!(error.to_string().contains("working directories"));

            let mut env_request = exec_request("printf should-not-run");
            env_request
                .env
                .insert("CUSTOM_VALUE".to_owned(), "host-input".to_owned());
            let error = backend.execute(&env_request).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)));
            assert!(error.to_string().contains("environment variables"));
        }
    }

    #[tokio::test]
    async fn modal_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_run))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        assert_eq!(terminal.name(), "modal");

        let output = terminal.exec(exec_request("echo modal")).await.unwrap();
        assert_eq!(output.exit_code, 0);
        assert_eq!(output.stdout, "modal-out");
        assert_eq!(output.stderr, "modal-err");
        assert!(!output.truncated);
        assert!(!output.timed_out);

        // The TerminalBackend trait object routes through the same path.
        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Modal);
        let mut clamped = exec_request("echo clamped");
        clamped.timeout_secs = Some(u64::MAX);
        clamped.max_output_bytes = Some(usize::MAX);
        let output = backend.execute(&clamped).await.unwrap();
        assert_eq!(output.stdout, "modal-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.starts_with("/v1/run/"))
            .unwrap();
        assert_eq!(run.method, "POST");
        assert_eq!(run.path, "/v1/run/ws-demo/app-demo");
        assert_eq!(run.header("modal-key-id"), Some("modal-id-123"));
        assert_eq!(run.header("modal-key-secret"), Some("modal-secret-456"));
        assert_eq!(run.header("authorization"), None);
        assert_eq!(run.body["command"], "echo modal");
        assert_eq!(run.body["env"], serde_json::json!({}));
        assert_eq!(run.body["timeout_secs"], DEFAULT_CLOUD_TIMEOUT_SECS);
        assert_eq!(recorded.len(), 2);
        let clamped_run = &recorded[1];
        assert_eq!(clamped_run.body["command"], "echo clamped");
        assert_eq!(clamped_run.body["timeout_secs"], DEFAULT_CLOUD_TIMEOUT_SECS);
    }

    #[tokio::test]
    async fn modal_create_and_destroy_sandbox_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_run))
            .route("/v1/sandboxes", post(modal_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = ModalTerminal::with_allow_loopback_for_tests(
            ModalConfig::new(endpoint, "ws-demo", "app-demo").with_bearer_token("modal-bearer-789"),
            true,
        )
        .unwrap();

        assert_eq!(terminal.sandbox_id(), None);
        assert!(!terminal.destroy_sandbox().await.unwrap());

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sb-modal-1");
        assert_eq!(terminal.sandbox_id(), Some("sb-modal-1".to_owned()));

        // A second create is refused without a second HTTP call.
        let before = requests.lock().unwrap().len();
        assert!(terminal.create_sandbox().await.is_err());
        assert_eq!(requests.lock().unwrap().len(), before);

        // Exec carries the active sandbox id and bearer credentials.
        terminal.exec(exec_request("echo hi")).await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            let run = recorded
                .iter()
                .find(|entry| entry.path.starts_with("/v1/run/"))
                .unwrap();
            assert_eq!(run.body["sandbox_id"], "sb-modal-1");
            assert_eq!(run.header("authorization"), Some("Bearer modal-bearer-789"));
        }

        assert!(terminal.destroy_sandbox().await.unwrap());
        assert_eq!(terminal.sandbox_id(), None);
        {
            let recorded = requests.lock().unwrap();
            let delete = recorded
                .iter()
                .find(|entry| entry.method == "DELETE")
                .unwrap();
            assert_eq!(delete.path, "/v1/sandboxes/sb-modal-1");
        }
        assert!(!terminal.destroy_sandbox().await.unwrap());
    }

    #[tokio::test]
    async fn modal_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        terminal.health_check().await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            assert_eq!(recorded[0].method, "GET");
            assert_eq!(recorded[0].path, "/v1/health");
            assert!(recorded[0].header("authorization").is_none());
        }

        let bare = serve(Router::new()).await;
        let failing = modal_terminal(&bare);
        assert!(failing.health_check().await.is_err());
    }

    #[tokio::test]
    async fn modal_exec_maps_http_failure_to_error() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_broken))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_ERROR_VALUE", "opaque-cloud-error-secret")
            .unwrap();
        let request = exec_request("echo modal").with_secrets(Arc::new(secrets));
        let error = terminal.exec(request).await.unwrap_err();
        assert!(error.to_string().contains("500"), "{error}");
        assert!(!error.to_string().contains("opaque-cloud-error-secret"));
        assert!(error.to_string().contains("[REDACTED]"));
    }

    #[tokio::test]
    async fn modal_exec_truncates_large_streams() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_large))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let output = terminal.exec(exec_request("yes")).await.unwrap();
        assert!(output.truncated);
        assert!(output.stdout.contains(TRUNCATION_MARKER));
        assert!(output.stdout.starts_with("xxxx"));
        assert!(output.stdout.len() < 512 * 1024);
    }

    #[tokio::test]
    async fn modal_exec_fails_closed_when_body_bound_is_exceeded() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_huge))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let error = terminal.exec(exec_request("yes")).await.unwrap_err();
        assert!(error.to_string().contains("modal"), "{error}");
    }

    #[tokio::test]
    async fn modal_exec_redacts_secret_shapes_from_streams() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/run/{workspace}/{app}", post(modal_secret))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = modal_terminal(&endpoint);
        let mut secrets = hermes_core::SecretScope::in_memory();
        secrets
            .set("CLOUD_REQUEST_VALUE", "opaque-cloud-request-secret")
            .unwrap();
        let request = exec_request("env").with_secrets(Arc::new(secrets));
        let output = terminal.exec(request).await.unwrap();
        assert_eq!(output.stdout.trim(), "token=[REDACTED]");
        assert!(!output.stdout.contains("leaked-secret-value-987"));
        assert_eq!(output.stderr, "[REDACTED]");
        assert!(!output.stderr.contains("opaque-cloud-request-secret"));
    }

    #[tokio::test]
    async fn daytona_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{id}/execute", post(daytona_execute))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-bearer-42"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.name(), "daytona");

        let output = terminal.exec(exec_request("echo daytona")).await.unwrap();
        assert_eq!(output.exit_code, 4);
        assert_eq!(output.stdout, "daytona-out");
        assert_eq!(output.stderr, "daytona-err");
        assert!(!output.truncated);

        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Daytona);
        let output = backend
            .execute(&exec_request("echo daytona"))
            .await
            .unwrap();
        assert_eq!(output.stdout, "daytona-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.ends_with("/execute"))
            .unwrap();
        assert_eq!(run.path, "/v1/sandboxes/sbx-demo/execute");
        assert_eq!(
            run.header("authorization"),
            Some("Bearer daytona-bearer-42")
        );
        assert_eq!(run.body["command"], "echo daytona");
    }

    #[tokio::test]
    async fn daytona_create_destroy_and_routing_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{id}/execute", post(daytona_execute))
            .route("/v1/sandboxes", post(daytona_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("daytona-bearer-42"),
            true,
        )
        .unwrap();

        // Before creation, exec targets the configured sandbox id.
        terminal.exec(exec_request("echo one")).await.unwrap();
        assert_eq!(
            requests.lock().unwrap()[0].path,
            "/v1/sandboxes/sbx-demo/execute"
        );

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sbx-daytona-7");

        // After creation, exec is routed to the created sandbox.
        terminal.exec(exec_request("echo two")).await.unwrap();
        assert_eq!(
            requests.lock().unwrap().last().unwrap().path,
            "/v1/sandboxes/sbx-daytona-7/execute"
        );

        assert!(terminal.destroy_sandbox().await.unwrap());
        {
            let recorded = requests.lock().unwrap();
            let delete = recorded
                .iter()
                .find(|entry| entry.method == "DELETE")
                .unwrap();
            assert_eq!(delete.path, "/v1/sandboxes/sbx-daytona-7");
        }
        assert_eq!(terminal.sandbox_id(), None);

        // The create request body carries the configured target.
        let recorded = requests.lock().unwrap();
        let create = recorded
            .iter()
            .find(|entry| entry.method == "POST" && entry.path == "/v1/sandboxes")
            .unwrap();
        assert_eq!(create.body["target"], "sbx-demo");
    }

    #[tokio::test]
    async fn daytona_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-demo").with_bearer_token("t"),
            true,
        )
        .unwrap();
        terminal.health_check().await.unwrap();
        assert_eq!(requests.lock().unwrap()[0].path, "/health");

        let bare = serve(Router::new()).await;
        let failing = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(bare, "sbx-demo").with_bearer_token("t"),
            true,
        )
        .unwrap();
        assert!(failing.health_check().await.is_err());
    }

    #[tokio::test]
    async fn vercel_exec_roundtrip_against_mock_server() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{project}/execute", post(vercel_execute))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        assert_eq!(terminal.name(), "vercel-sandbox");

        let output = terminal.exec(exec_request("echo vercel")).await.unwrap();
        assert_eq!(output.exit_code, 2);
        assert_eq!(output.stdout, "vercel-out");
        assert!(!output.truncated);

        let backend: &dyn TerminalBackend = &terminal;
        assert_eq!(backend.kind(), TerminalBackendKind::Vercel);
        let output = backend.execute(&exec_request("echo vercel")).await.unwrap();
        assert_eq!(output.stdout, "vercel-out");

        let recorded = requests.lock().unwrap();
        let run = recorded
            .iter()
            .find(|entry| entry.path.ends_with("/execute"))
            .unwrap();
        assert_eq!(run.path, "/v1/sandboxes/proj-demo/execute");
        assert_eq!(run.header("authorization"), Some("Bearer vercel-bearer-77"));
        assert_eq!(run.header("x-vercel-project-id"), Some("proj-demo"));
        assert_eq!(run.header("x-vercel-team-id"), Some("team-demo"));
        assert_eq!(run.body["command"], "echo vercel");
    }

    #[tokio::test]
    async fn vercel_create_and_destroy_lifecycle() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/sandboxes/{project}/execute", post(vercel_execute))
            .route("/v1/sandboxes", post(vercel_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();

        let sandbox_id = terminal.create_sandbox().await.unwrap();
        assert_eq!(sandbox_id, "sb-vercel-9");
        assert_eq!(terminal.sandbox_id(), Some("sb-vercel-9".to_owned()));

        terminal.exec(exec_request("echo hi")).await.unwrap();
        {
            let recorded = requests.lock().unwrap();
            let run = recorded
                .iter()
                .find(|entry| entry.path.ends_with("/execute"))
                .unwrap();
            assert_eq!(run.body["sandbox_id"], "sb-vercel-9");
            assert_eq!(run.header("x-vercel-project-id"), Some("proj-demo"));
        }

        assert!(terminal.destroy_sandbox().await.unwrap());
        assert_eq!(terminal.sandbox_id(), None);

        let recorded = requests.lock().unwrap();
        let create = recorded
            .iter()
            .find(|entry| entry.method == "POST" && entry.path == "/v1/sandboxes")
            .unwrap();
        assert_eq!(create.body["project_id"], "proj-demo");
        assert_eq!(create.body["team_id"], "team-demo");
        assert_eq!(create.body["runtime"], "node");
    }

    #[tokio::test]
    async fn vercel_health_check_reports_status() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::clone(&requests);
        let app = Router::new()
            .route("/v1/health", get(ok_health))
            .with_state(state);
        let endpoint = serve(app).await;

        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        terminal.health_check().await.unwrap();
        assert_eq!(requests.lock().unwrap()[0].path, "/v1/health");

        let bare = serve(Router::new()).await;
        let failing = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(bare, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();
        assert!(failing.health_check().await.is_err());
    }

    #[test]
    fn debug_impls_redact_all_credentials() {
        let modal = ModalConfig::new("https://api.modal.com", "ws-demo", "app-demo")
            .with_modal_keys("modal-id-123", "modal-secret-456")
            .with_bearer_token("modal-bearer-789");
        for text in [format!("{modal:?}"), format!("{:?}", modal.clone())] {
            assert!(text.contains("[REDACTED]"), "{text}");
            assert!(!text.contains("modal-id-123"), "{text}");
            assert!(!text.contains("modal-secret-456"), "{text}");
            assert!(!text.contains("modal-bearer-789"), "{text}");
            assert!(text.contains("ws-demo"), "{text}");
        }

        let terminal = ModalTerminal::new(modal).unwrap();
        let text = format!("{terminal:?}");
        assert!(!text.contains("modal-secret-456"), "{text}");
        assert!(text.contains("ModalTerminal"), "{text}");

        let daytona = DaytonaConfig::new("https://api.daytona.example", "sbx-demo")
            .with_bearer_token("daytona-bearer-42");
        assert!(!format!("{daytona:?}").contains("daytona-bearer-42"));
        let daytona_terminal = DaytonaTerminal::new(daytona).unwrap();
        assert!(!format!("{daytona_terminal:?}").contains("daytona-bearer-42"));

        let vercel = VercelSandboxConfig::new("https://api.vercel.example", "p", "t")
            .with_bearer_token("vercel-bearer-77");
        assert!(!format!("{vercel:?}").contains("vercel-bearer-77"));
        let vercel_terminal = VercelSandboxTerminal::new(vercel).unwrap();
        assert!(!format!("{vercel_terminal:?}").contains("vercel-bearer-77"));
    }

    #[test]
    fn ssrf_refuses_private_and_metadata_targets() {
        for base in [
            "http://127.0.0.1:9911",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5:8080",
            "http://192.168.1.10/",
            "http://[::1]:1/",
            "http://localhost:9911",
        ] {
            assert!(
                ModalTerminal::new(ModalConfig::new(base, "ws", "app").with_bearer_token("t"))
                    .is_err(),
                "modal accepted {base}"
            );
            assert!(
                DaytonaTerminal::new(DaytonaConfig::new(base, "sbx").with_bearer_token("t"))
                    .is_err(),
                "daytona accepted {base}"
            );
            assert!(
                VercelSandboxTerminal::new(
                    VercelSandboxConfig::new(base, "p", "t").with_bearer_token("t")
                )
                .is_err(),
                "vercel accepted {base}"
            );
        }

        // Scheme and embedded-credential rules still apply when loopback is
        // explicitly allowed for tests.
        assert!(
            ModalTerminal::with_allow_loopback_for_tests(
                ModalConfig::new("http://user:pass@127.0.0.1:1", "ws", "app"),
                true
            )
            .is_err()
        );
        assert!(
            ModalTerminal::with_allow_loopback_for_tests(
                ModalConfig::new("ftp://127.0.0.1:1", "ws", "app"),
                true
            )
            .is_err()
        );

        // Path injection through config fields is refused.
        assert!(
            ModalTerminal::new(ModalConfig::new(
                "https://api.modal.com",
                "bad/workspace",
                "app"
            ))
            .is_err()
        );
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "a/b")).is_err()
        );
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new(
                "https://api.daytona.example",
                "bad?query=1"
            ))
            .is_err()
        );
    }

    #[tokio::test]
    async fn missing_or_partial_credentials_fail_at_request_setup() {
        // Construction stays credential-agnostic so health probes work
        // without secrets; execution demands complete credentials.
        let bare =
            ModalTerminal::new(ModalConfig::new("https://api.modal.com", "ws", "app")).unwrap();
        assert!(bare.exec(exec_request("echo hi")).await.is_err());

        let mut partial = ModalConfig::new("https://api.modal.com", "ws", "app");
        partial.token_id = Some("only-id".to_owned());
        let terminal = ModalTerminal::new(partial).unwrap();
        assert!(terminal.exec(exec_request("echo hi")).await.is_err());

        let daytona =
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "sbx")).unwrap();
        assert!(daytona.exec(exec_request("echo hi")).await.is_err());

        let vercel = VercelSandboxTerminal::new(VercelSandboxConfig::new(
            "https://api.vercel.example",
            "proj",
            "team",
        ))
        .unwrap();
        assert!(vercel.exec(exec_request("echo hi")).await.is_err());
    }

    #[tokio::test]
    async fn malicious_server_sandbox_id_is_rejected_and_rolled_back() {
        async fn malicious_create(
            State(state): State<SharedRequests>,
            request: Request,
        ) -> Json<Value> {
            record(&state, request).await;
            Json(json!({"sandbox_id": "../v1/admin?action=delete"}))
        }

        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(malicious_create))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let terminal = DaytonaTerminal::with_allow_loopback_for_tests(
            DaytonaConfig::new(endpoint, "sbx-configured").with_bearer_token("test-bearer"),
            true,
        )
        .unwrap();

        let error = terminal.create_sandbox().await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(terminal.sandbox_id(), None);
        assert_eq!(requests.lock().unwrap().len(), 1);
        assert!(terminal.create_sandbox().await.is_err());
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(
            requests
                .lock()
                .unwrap()
                .iter()
                .all(|request| { request.method == "POST" && request.path == "/v1/sandboxes" })
        );
    }

    #[tokio::test]
    async fn transport_errors_strip_request_urls_and_secret_material() {
        let secret = "sk-test-1234567890abcdef";
        let raw_url = format!("http://127.0.0.1:9/v1/sandboxes?token={secret}");
        let error = Client::new()
            .get(raw_url)
            .header("invalid header", "value")
            .send()
            .await
            .unwrap_err();
        let rendered = transport_error("test backend", 5, error, None).to_string();
        assert!(!rendered.contains("127.0.0.1"), "{rendered}");
        assert!(!rendered.contains("/v1/sandboxes"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
    }

    #[test]
    #[ignore = "spawned with isolated proxy variables by pinned_client_ignores_ambient_proxy"]
    fn pinned_client_proxy_child() {
        let Ok(raw_url) = std::env::var("HERMES_SANDBOX_TEST_DIRECT_URL") else {
            return;
        };
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let url = Url::parse(&raw_url).unwrap();
                let addrs = url.socket_addrs(|| None).unwrap();
                let client = pinned_client(&url, &addrs, 5).unwrap();
                let response = client
                    .get(url)
                    .send()
                    .await
                    .unwrap()
                    .error_for_status()
                    .unwrap();
                assert_eq!(response.text().await.unwrap(), "direct");
            });
    }

    #[tokio::test]
    async fn pinned_client_ignores_ambient_proxy() {
        let direct = serve(Router::new().route("/direct", get(|| async { "direct" }))).await;
        let proxy = serve(Router::new().fallback(|| async { StatusCode::BAD_GATEWAY })).await;
        let test_binary = std::env::current_exe().unwrap();
        let output = tokio::task::spawn_blocking(move || {
            std::process::Command::new(test_binary)
                .args([
                    "--exact",
                    "cloud::tests::pinned_client_proxy_child",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env("HERMES_SANDBOX_TEST_DIRECT_URL", format!("{direct}/direct"))
                .env("HTTP_PROXY", &proxy)
                .env("HTTPS_PROXY", &proxy)
                .env("ALL_PROXY", &proxy)
                .env("http_proxy", &proxy)
                .env("https_proxy", &proxy)
                .env("all_proxy", &proxy)
                .env("NO_PROXY", "")
                .env("no_proxy", "")
                .output()
                .unwrap()
        })
        .await
        .unwrap();
        assert!(
            output.status.success(),
            "child stdout:\n{}\nchild stderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn validate_path_segment_rejects_dot_segments() {
        for segment in [".", ".."] {
            let error = validate_path_segment("modal", "sandbox id", segment).unwrap_err();
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", segment))
                    .is_err()
            );
        }
        assert!(validate_path_segment("modal", "sandbox id", "sb.1").is_ok());
    }

    #[test]
    fn sandbox_slot_guards_roll_back_and_restore_on_drop() {
        let slot = SandboxSlot::default();
        let guard = slot.reserve().unwrap();
        assert!(slot.reserve().is_err());
        assert!(slot.take_active().is_none());
        drop(guard);

        let guard = slot.reserve().unwrap();
        guard.commit("sb-42".to_owned());
        assert_eq!(slot.active_id(), Some("sb-42".to_owned()));

        let destroy_guard = slot.take_active().unwrap();
        assert_eq!(destroy_guard.sandbox_id(), "sb-42");
        assert_eq!(slot.active_id(), None);
        assert!(slot.reserve().is_err());
        drop(destroy_guard);

        assert_eq!(slot.active_id(), Some("sb-42".to_owned()));
        let destroy_guard = slot.take_active().unwrap();
        destroy_guard.finish();
        assert_eq!(slot.active_id(), None);
        assert!(slot.reserve().is_ok());
    }

    #[tokio::test]
    async fn dropped_create_sandbox_future_unblocks_slot() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let gate = Arc::new(tokio::sync::Notify::new());
        let attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let entered_handler = Arc::clone(&entered);
        let gate_handler = Arc::clone(&gate);
        let attempts_handler = Arc::clone(&attempts);
        let app = Router::new().route(
            "/v1/sandboxes",
            post(move || {
                let entered = Arc::clone(&entered_handler);
                let gate = Arc::clone(&gate_handler);
                let attempts = Arc::clone(&attempts_handler);
                async move {
                    if attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                        entered.notify_one();
                        gate.notified().await;
                    }
                    Json(json!({"sandbox_id": "sb-recovered"}))
                }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);

        {
            let mut create_fut = Box::pin(terminal.create_sandbox());
            tokio::select! {
                _ = &mut create_fut => panic!("first create unexpectedly completed"),
                () = entered.notified() => {}
            }
        }
        gate.notify_waiters();

        let created = terminal.create_sandbox().await.unwrap();
        assert_eq!(created, "sb-recovered");
    }

    #[tokio::test]
    async fn public_cloud_endpoints_require_https() {
        assert!(ModalTerminal::new(ModalConfig::new("http://api.modal.com", "ws", "app")).is_err());
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("http://api.daytona.example", "sbx")).is_err()
        );
        assert!(
            VercelSandboxTerminal::new(VercelSandboxConfig::new(
                "http://api.vercel.example",
                "proj",
                "team"
            ))
            .is_err()
        );
        let error = resolve_url("modal", "http://1.1.1.1/v1/health", false)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[tokio::test]
    async fn send_json_request_redacts_secrets_before_truncating_preview() {
        let secret = "opaque-boundary-split-secret-999";
        let payload = format!("{}{secret}-tail", "x".repeat(245));
        let app = Router::new().route(
            "/v1/run/{workspace}/{app}",
            post(move || {
                let body = payload.clone();
                async move { (StatusCode::INTERNAL_SERVER_ERROR, body) }
            }),
        );
        let endpoint = serve(app).await;
        let terminal = modal_terminal(&endpoint);
        let mut secrets = SecretScope::in_memory();
        secrets.set("BOUNDARY_SECRET", secret).unwrap();
        let request = exec_request("echo hi").with_secrets(Arc::new(secrets));
        let rendered = terminal.exec(request).await.unwrap_err().to_string();
        assert!(rendered.contains("500"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("opaque-boundary"), "{rendered}");
        assert!(!rendered.contains("split-secret"), "{rendered}");
    }

    #[tokio::test]
    async fn vercel_destroy_sends_project_and_team_headers() {
        let requests: SharedRequests = Arc::new(Mutex::new(Vec::new()));
        let app = Router::new()
            .route("/v1/sandboxes", post(vercel_create))
            .route("/v1/sandboxes/{id}", delete(modal_delete))
            .with_state(Arc::clone(&requests));
        let endpoint = serve(app).await;
        let terminal = VercelSandboxTerminal::with_allow_loopback_for_tests(
            VercelSandboxConfig::new(endpoint, "proj-demo", "team-demo")
                .with_bearer_token("vercel-bearer-77"),
            true,
        )
        .unwrap();

        terminal.create_sandbox().await.unwrap();
        assert!(terminal.destroy_sandbox().await.unwrap());

        let recorded = requests.lock().unwrap();
        let delete_req = recorded
            .iter()
            .find(|entry| entry.method == "DELETE")
            .unwrap();
        assert_eq!(delete_req.path, "/v1/sandboxes/sb-vercel-9");
        assert_eq!(
            delete_req.header("authorization"),
            Some("Bearer vercel-bearer-77")
        );
        assert_eq!(delete_req.header("x-vercel-project-id"), Some("proj-demo"));
        assert_eq!(delete_req.header("x-vercel-team-id"), Some("team-demo"));
    }

    #[tokio::test]
    async fn resolve_url_and_read_bounded_response_sanitize_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let raw = "https://user:pw_cloud_secret@10.0.0.9/v1?token=tok_cloud_55#frag";
        let err = resolve_url("modal", raw, false)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("pw_cloud_secret"), "{err}");
        assert!(!err.contains("tok_cloud_55"), "{err}");
        assert!(!err.contains("user:"), "{err}");
        assert!(!err.contains("frag"), "{err}");

        let synthesized =
            sanitize_url_error(HermesError::Security(format!("rejected {raw}")), raw).to_string();
        assert!(synthesized.contains("https://10.0.0.9"), "{synthesized}");
        assert!(!synthesized.contains("pw_cloud_secret"), "{synthesized}");
        assert!(!synthesized.contains("tok_cloud_55"), "{synthesized}");

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0_u8; 512];
                let _ = stream.read(&mut buf).await;
                let _ = stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\nhi")
                    .await;
                let _ = stream.shutdown().await;
            }
        });
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("BODY_URL_TOKEN", "tok_body_err_secret")
            .unwrap();
        let response = Client::new()
            .get(format!("http://{addr}/v1/stream?token=tok_body_err_secret"))
            .send()
            .await
            .unwrap();
        let body_err = match read_bounded_response(response, Some(&secrets)).await {
            Ok(_) => panic!("expected truncated response body error"),
            Err(error) => error.to_string(),
        };
        assert!(!body_err.contains("127.0.0.1"), "{body_err}");
        assert!(!body_err.contains("/v1/stream"), "{body_err}");
        assert!(!body_err.contains("tok_body_err_secret"), "{body_err}");
    }

    #[test]
    fn sanitize_url_handles_whitespace_password_only_and_all_error_variants() {
        // Whitespace-only raw_url must never trigger replace("", "[REDACTED_URL]").
        assert_eq!(sanitize_url_message("plain error", "   "), "plain error");
        assert_eq!(sanitize_url_message("a   b", "   "), "a   b");

        // Password-only URL strips `:pw@` and scrubs password; empty password is safe.
        let pw_only = "https://:only_pw_secret@example.com/path";
        let scrubbed = sanitize_url_message(&format!("failed {pw_only} (only_pw_secret)"), pw_only);
        assert!(!scrubbed.contains("only_pw_secret"), "{scrubbed}");
        assert!(!scrubbed.contains(":only_pw_secret@"), "{scrubbed}");

        let empty_pw = "https://:@example.com/path";
        let scrubbed_empty = sanitize_url_message("failed", empty_pw);
        assert_eq!(scrubbed_empty, "failed");

        // Remaining HermesError variants are all scrubbed.
        let secret_url = "https://u:sec_variant_99@example.com/x?k=v";
        let msg = || format!("boom {secret_url}");
        let errors = [
            HermesError::Io(std::io::Error::new(std::io::ErrorKind::TimedOut, msg())),
            HermesError::Serialization(msg()),
            HermesError::Conflict(msg()),
            HermesError::NotFound(msg()),
            HermesError::Cancelled(msg()),
            HermesError::Storage(msg()),
        ];
        for err in errors {
            let rendered = sanitize_url_error(err, secret_url).to_string();
            assert!(!rendered.contains("sec_variant_99"), "{rendered}");
            assert!(!rendered.contains("?k=v"), "{rendered}");
        }
    }
}
