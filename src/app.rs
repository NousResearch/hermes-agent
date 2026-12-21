//! Shared profile resolution and agent construction.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{
    AIAgent, AgentConfig, AllowAllApprovalHandler, ApprovalHandler, DenyAllApprovalHandler,
};
use hermes_browser::exec_harness::{BrowserExecTool, ExecApprovalGate};
use hermes_browser::{
    BrowserDesktopBackend, BrowserDialogTool, BrowserSessionManager, BrowserTool, BrowserUrlPolicy,
    CdpClient, CdpConfig, ComputerUseTool, DesktopBackend, DialogRegistry, MouseButton, Viewport,
};
use hermes_core::{
    AgentEvent, ApprovalMode, DEFAULT_PROFILE, HermesConfig, HermesError, HermesHome, HermesResult,
    I18nCatalog, Role, SecretScope, SessionId, SessionMetadata, TerminalBackendKind, ThemeName,
    TokenUsage, ToolsetsConfig, normalize_language,
};
use hermes_cron::{JobDispatchResult, JobExecutor, JobFuture};
use hermes_ecosystem::KanbanTool;
use hermes_ecosystem::oauth::{MCP_CIMD_CLIENT_METADATA_URL, McpCimdClientId};
use hermes_media::{ImageGenerationTool, SpeakTool, TranscribeTool, VideoGenerationTool};
use hermes_providers::{AuxiliaryTask, ProviderRouter};
use hermes_sandbox::{
    CodeExecutionKernel, CodeExecutionTool, DaytonaConfig, DaytonaTerminal, KernelLimits,
    ModalConfig, ModalTerminal, VercelSandboxConfig, VercelSandboxTerminal,
};
use hermes_skills::{SkillManager, SkillSource};
use hermes_storage::{CronJobRecord, StateStore};
use hermes_terminal::{BackgroundProcessRegistry, TerminalBackend, backend_from_config};
use hermes_tools::{
    McpClient, McpHttpClient, McpStdioClient, McpToolAdapter, Tool, ToolContext, ToolPinStore,
    ToolRegistry, ToolResult, VideoAnalyzeTool, VisionAnalyzeTool, build_default_registry,
    sanitize_mcp_error_text,
};
use hermes_tui::{AppState, ToolCard, TranscriptEntry};
use time::OffsetDateTime;
use tokio::sync::Mutex as AsyncMutex;

use crate::Cli;

/// Timeout for one MCP server's tool discovery during agent construction.
const MCP_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(5);

/// Secret-scope key prefix carrying a validated MCP OAuth CIMD `client_id` URL.
const MCP_OAUTH_CIMD_SECRET_PREFIX: &str = "HERMES_MCP_OAUTH_CIMD_";

/// Environment variable naming the packaged bundled-skills directory.
const BUNDLED_SKILLS_ENV: &str = "HERMES_BUNDLED_SKILLS";

/// Environment variable naming the packaged bundled-locales directory.
const BUNDLED_LOCALES_ENV: &str = "HERMES_BUNDLED_LOCALES";

/// Resolve an optional directory override from a raw environment value.
///
/// The value must name a real directory without symlink components: the
/// packaged asset roots come from the environment, and following a link would
/// let an attacker-controlled value redirect them anywhere on the filesystem.
fn configured_directory(value: Option<OsString>) -> Option<PathBuf> {
    value
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
        .filter(|path| {
            let (mut current, tail) = hermes_core::paths::split_trusted_os_prefix(path);
            for component in tail.components() {
                match component {
                    std::path::Component::Normal(part) => {
                        current.push(part);
                        let Ok(metadata) = std::fs::symlink_metadata(&current) else {
                            return false;
                        };
                        if metadata.file_type().is_symlink() {
                            return false;
                        }
                    }
                    std::path::Component::CurDir => {}
                    std::path::Component::Prefix(_)
                    | std::path::Component::RootDir
                    | std::path::Component::ParentDir => return false,
                }
            }
            std::fs::symlink_metadata(current).is_ok_and(|metadata| metadata.is_dir())
        })
}

/// Return the configured additional bundled-skills roots.
fn bundled_skills_roots_from(value: Option<OsString>) -> Vec<(SkillSource, PathBuf)> {
    configured_directory(value).map_or_default(|path| vec![(SkillSource::Bundled, path)])
}

/// Return the configured additional bundled-skills roots from the environment.
fn bundled_skills_roots() -> Vec<(SkillSource, PathBuf)> {
    bundled_skills_roots_from(std::env::var_os(BUNDLED_SKILLS_ENV))
}

/// Return the configured bundled-locales directory from the environment.
fn bundled_locales_dir() -> Option<PathBuf> {
    configured_directory(std::env::var_os(BUNDLED_LOCALES_ENV))
}

/// Loaded, profile-scoped inputs shared by CLI commands.
pub(crate) struct Environment {
    pub(crate) home: HermesHome,
    pub(crate) config: HermesConfig,
    pub(crate) secrets: Arc<SecretScope>,
}

impl Environment {
    /// Resolve a profile and load its configuration and scoped secrets.
    pub(crate) fn load(cli: &Cli) -> HermesResult<Self> {
        let home = resolve_home(cli)?;
        let config_file = home.config_file();
        let mut config = HermesConfig::load(&config_file)?;
        let fallback_process_env = home.profile() == DEFAULT_PROFILE;
        let mut secrets = SecretScope::load(&home.env_file(), fallback_process_env)?;
        apply_runtime_overrides(&mut config, &mut secrets)?;
        let secrets = Arc::new(secrets);
        Ok(Self {
            home,
            config,
            secrets,
        })
    }

    /// Return the effective invocation configuration after global overrides.
    pub(crate) fn effective_config(&self, cli: &Cli) -> HermesResult<HermesConfig> {
        let mut config = self.config.clone();
        if let Some(model) = &cli.model {
            if model.trim().is_empty() {
                return Err(HermesError::Validation(
                    "--model must not be empty".to_owned(),
                ));
            }
            model.trim().clone_into(&mut config.model);
        }
        if let Some(provider) = &cli.provider {
            if provider.trim().is_empty() {
                return Err(HermesError::Validation(
                    "--provider must not be empty".to_owned(),
                ));
            }
            provider.trim().clone_into(&mut config.provider);
        }
        if let Some(theme) = cli.theme {
            config.display.theme = theme;
        }
        if let Some(approval) = cli.approval {
            config.approval.mode = approval.as_core();
        }
        config.validate()?;
        Ok(config)
    }

    /// Open the profile's persistent state store.
    pub(crate) fn store(&self) -> HermesResult<Arc<StateStore>> {
        let (store, quarantined) = StateStore::open_with_wal_quarantine(&self.home.db_file())?;
        if let Some(sidecar) = quarantined {
            let sidecar = sidecar.file_name().map_or_else(
                || "unknown".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            );
            tracing::warn!(
                %sidecar,
                "quarantined corrupted state-store WAL sidecar during open"
            );
        }
        Ok(Arc::new(store))
    }

    /// Construct the profile's skill manager.
    ///
    /// When `HERMES_BUNDLED_SKILLS` names an existing directory (for example
    /// `/usr/share/hermes/skills` inside the Containerfile), it is mounted as
    /// an additional bundled skills root.
    pub(crate) fn skills(&self) -> Arc<SkillManager> {
        let extra_roots = bundled_skills_roots();
        Arc::new(SkillManager::new(&self.home, extra_roots))
    }

    /// Build a fully connected agent with the fail-closed default approval
    /// policy: non-interactive callers get [`DenyAllApprovalHandler`], and
    /// [`AllowAllApprovalHandler`] is only used in `Yolo` mode.
    pub(crate) async fn build_agent(&self, cli: &Cli) -> HermesResult<AgentRuntime> {
        let config = self.effective_config(cli)?;
        let handler: Arc<dyn ApprovalHandler> = if config.approval.mode == ApprovalMode::Yolo {
            Arc::new(AllowAllApprovalHandler)
        } else {
            Arc::new(DenyAllApprovalHandler)
        };
        self.build_agent_with_approval(cli, handler).await
    }

    /// Build a fully connected agent whose gated tool calls resolve through
    /// `approval_handler`, so interactive surfaces can broker approvals.
    pub(crate) async fn build_agent_with_approval(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
    ) -> HermesResult<AgentRuntime> {
        let (runtime, _) = self.build_agent_inner(cli, approval_handler, false).await?;
        Ok(runtime)
    }

    /// Build the interactive gateway agent alongside a dedicated non-interactive
    /// agent configured with [`DenyAllApprovalHandler`] for background cron jobs.
    ///
    /// Both agents share the same provider, tool registry, state store, skills,
    /// secrets, terminal, and background process registry so MCP tools and
    /// SQLite connections are not duplicated, while keeping per-session approval
    /// state isolated and preventing background jobs from blocking on interactive
    /// approvals.
    pub(crate) async fn build_agent_with_cron(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
    ) -> HermesResult<(AgentRuntime, Arc<AIAgent>)> {
        let (runtime, cron_agent) = self.build_agent_inner(cli, approval_handler, true).await?;
        let cron_agent = cron_agent.ok_or_else(|| {
            HermesError::Config("failed to construct dedicated cron agent".to_owned())
        })?;
        Ok((runtime, cron_agent))
    }

    async fn build_agent_inner(
        &self,
        cli: &Cli,
        approval_handler: Arc<dyn ApprovalHandler>,
        include_cron_agent: bool,
    ) -> HermesResult<(AgentRuntime, Option<Arc<AIAgent>>)> {
        let config = self.effective_config(cli)?;
        self.home.ensure_layout()?;
        let workspace_root = canonical_workspace()?;
        let store = self.store()?;
        let skills = self.skills();
        let provider_router = ProviderRouter::from_config(&config, self.secrets.as_ref(), false)?;
        let context_window = provider_router.catalog().context_window_for(&config.model);
        let provider = provider_router.primary();
        let terminal =
            build_terminal_backend(&config, self.secrets.as_ref(), workspace_root.clone())?;
        let background = Arc::new(
            BackgroundProcessRegistry::with_limits(
                workspace_root.clone(),
                config.terminal.max_output_bytes,
            )
            .with_timeout(config.terminal.timeout_secs),
        );
        let kernel_root = self.home.cache_dir().join("kernel");
        let kanban_path = self.home.root().join("kanban.json");
        let mut registry = build_full_native_registry_with_vision(
            &kernel_root,
            &kanban_path,
            self.secrets.as_ref(),
            Some(&config.toolsets),
            Some(&provider_router),
        )?;
        register_mcp_tools(&config, self.secrets.as_ref(), &mut registry).await;
        let tool_names = registry.names();
        let tools = Arc::new(registry);
        let agent = Arc::new(AIAgent::new(
            AgentConfig {
                config: config.clone(),
                context_window,
                workspace_root: workspace_root.clone(),
                home: self.home.clone(),
            },
            Arc::clone(&provider),
            Arc::clone(&tools),
            Arc::clone(&store),
            Arc::clone(&skills),
            Arc::clone(&self.secrets),
            approval_handler,
            Arc::clone(&terminal),
            Arc::clone(&background),
            Vec::new(),
        )?);
        let cron_agent = if include_cron_agent {
            Some(Arc::new(AIAgent::new(
                AgentConfig {
                    config: config.clone(),
                    context_window,
                    workspace_root,
                    home: self.home.clone(),
                },
                provider,
                tools,
                Arc::clone(&store),
                skills,
                Arc::clone(&self.secrets),
                Arc::new(DenyAllApprovalHandler),
                terminal,
                background,
                Vec::new(),
            )?))
        } else {
            None
        };
        Ok((
            AgentRuntime {
                agent,
                store,
                config,
                tool_names,
            },
            cron_agent,
        ))
    }

    /// Persist a modified configuration with private, atomic semantics.
    pub(crate) fn save_config(&self, config: &HermesConfig) -> HermesResult<()> {
        self.home.ensure_layout()?;
        config.save_atomic(&self.home.config_file())
    }
}

/// Fully constructed agent dependencies used by chat, ACP, and the gateway.
pub(crate) struct AgentRuntime {
    pub(crate) agent: Arc<AIAgent>,
    pub(crate) store: Arc<StateStore>,
    pub(crate) config: HermesConfig,
    /// Names of the registered tools after toolset filtering, for tests and
    /// diagnostics.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) tool_names: Vec<String>,
}

/// Lazily connects to a configured CDP browser endpoint on first computer-use action.
struct LazyCdpDesktopBackend {
    config: CdpConfig,
    inner: AsyncMutex<Option<BrowserDesktopBackend>>,
}

impl LazyCdpDesktopBackend {
    fn new(config: CdpConfig) -> Self {
        Self {
            config,
            inner: AsyncMutex::new(None),
        }
    }

    async fn backend(&self) -> HermesResult<BrowserDesktopBackend> {
        let mut guard = self.inner.lock().await;
        if let Some(existing) = guard.as_ref() {
            return Ok(existing.clone());
        }
        let client = CdpClient::connect(self.config.clone()).await?;
        let connected = BrowserDesktopBackend::new(Arc::new(client));
        *guard = Some(connected.clone());
        Ok(connected)
    }
}

#[async_trait]
impl DesktopBackend for LazyCdpDesktopBackend {
    async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
        self.backend().await?.mouse_move(x, y).await
    }

    async fn click(
        &self,
        x: f64,
        y: f64,
        button: MouseButton,
        click_count: u8,
    ) -> HermesResult<()> {
        self.backend().await?.click(x, y, button, click_count).await
    }

    async fn type_text(&self, text: &str) -> HermesResult<()> {
        self.backend().await?.type_text(text).await
    }

    async fn key(&self, key: &str) -> HermesResult<()> {
        self.backend().await?.key(key).await
    }

    async fn scroll(&self, x: f64, y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
        self.backend().await?.scroll(x, y, delta_x, delta_y).await
    }

    async fn screenshot(&self, full_page: bool) -> HermesResult<String> {
        self.backend().await?.screenshot(full_page).await
    }

    async fn annotate_preview(&self, annotation: &str, full_page: bool) -> HermesResult<String> {
        self.backend()
            .await?
            .annotate_preview(annotation, full_page)
            .await
    }
}

/// Registration stand-in for a native tool whose real constructor touches
/// disk; it never executes a call.
///
/// Registering the stand-in under the real tool's name and toolset lets the
/// single [`ToolRegistry::filtered`] pass decide whether the expensive
/// constructor must run at all, so a disabled toolset never creates kernel or
/// Kanban state on disk.
struct NativeToolPlaceholder {
    name: &'static str,
    toolset: &'static str,
}

#[async_trait]
impl Tool for NativeToolPlaceholder {
    fn name(&self) -> &str {
        self.name
    }

    #[allow(clippy::unnecessary_literal_bound)]
    fn description(&self) -> &str {
        "Availability stand-in for a lazily constructed native tool."
    }

    fn toolset(&self) -> &str {
        self.toolset
    }

    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }

    async fn execute(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        Err(HermesError::Config(format!(
            "native tool '{}' was registered only as a stand-in",
            self.name
        )))
    }
}

/// Build the full 27-tool native registry, optionally filtered by `toolsets`.
pub(crate) fn build_full_native_registry(
    kernel_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
) -> HermesResult<ToolRegistry> {
    build_full_native_registry_with_vision(kernel_root, kanban_path, secrets, toolsets, None)
}

/// Every native tool registers before the single [`ToolRegistry::filtered`]
/// pass, so configured upstream toolset names (for example `coding` or
/// `hermes-cli`) govern native tools in both `enabled` and `disabled` exactly
/// like the default registry tools. Constructors that touch disk or build an
/// auxiliary provider run only when the filter admits their tool.
fn build_full_native_registry_with_vision(
    kernel_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
    vision_router: Option<&ProviderRouter>,
) -> HermesResult<ToolRegistry> {
    let mut registry = build_default_registry();

    let browser_cdp_config = secrets
        .get("HERMES_BROWSER_CDP_URL")
        .or_else(|| secrets.get("HERMES_CDP_ENDPOINT"))
        .map_or_else(CdpConfig::default, |endpoint| {
            CdpConfig::new(endpoint.as_str())
        });
    let browser_sessions = Arc::new(BrowserSessionManager::default());
    registry.register(Arc::new(BrowserTool::with_cdp_config(
        Arc::clone(&browser_sessions),
        BrowserUrlPolicy::default(),
        browser_cdp_config,
    )));
    registry.register(Arc::new(BrowserDialogTool::with_registry(
        Arc::clone(&browser_sessions),
        Arc::new(DialogRegistry::new()),
    )));
    registry.register(Arc::new(BrowserExecTool::with_tokio_runner(Arc::new(
        ExecApprovalGate::default(),
    ))));
    let desktop_cdp_config = secrets
        .get("HERMES_CDP_ENDPOINT")
        .or_else(|| secrets.get("HERMES_BROWSER_CDP_URL"))
        .map_or_else(CdpConfig::default, |endpoint| {
            CdpConfig::new(endpoint.as_str())
        });
    registry.register(Arc::new(ComputerUseTool::new(
        Arc::new(LazyCdpDesktopBackend::new(desktop_cdp_config)),
        Viewport::default(),
    )));
    registry.register(Arc::new(SpeakTool::new()));
    registry.register(Arc::new(TranscribeTool::new()));
    registry.register(Arc::new(ImageGenerationTool::new()));
    registry.register(Arc::new(VideoGenerationTool::new()));
    registry.register(Arc::new(VisionAnalyzeTool::new()));
    registry.register(Arc::new(VideoAnalyzeTool::new()));
    registry.register(Arc::new(NativeToolPlaceholder {
        name: "code_execution",
        toolset: "code_execution",
    }));
    registry.register(Arc::new(NativeToolPlaceholder {
        name: "kanban",
        toolset: "kanban",
    }));

    if let Some(cfg) = toolsets {
        registry = registry.filtered(cfg);
    }

    if registry.get("code_execution").is_some() {
        let kernel = CodeExecutionKernel::new(kernel_root, KernelLimits::default())?;
        registry.register(Arc::new(CodeExecutionTool::new(kernel)));
    }
    if registry.get("kanban").is_some() {
        registry.register(Arc::new(KanbanTool::open(kanban_path)?));
    }
    if registry.get("vision_analyze").is_some()
        && let Some(router) = vision_router
    {
        let (provider, model) = router.build_auxiliary_provider(AuxiliaryTask::Vision)?;
        registry.register(Arc::new(VisionAnalyzeTool::with_provider(provider, model)));
    }
    if registry.get("video_analyze").is_some()
        && let Some(router) = vision_router
    {
        let (provider, model) = router.build_auxiliary_provider(AuxiliaryTask::Video)?;
        registry.register(Arc::new(VideoAnalyzeTool::with_provider(provider, model)));
    }
    Ok(registry)
}

/// Construct any of the 7 supported terminal/cloud-sandbox backends.
pub(crate) fn build_terminal_backend(
    config: &HermesConfig,
    secrets: &SecretScope,
    workspace_root: PathBuf,
) -> HermesResult<Arc<dyn TerminalBackend>> {
    match config.terminal.backend {
        TerminalBackendKind::Local
        | TerminalBackendKind::Docker
        | TerminalBackendKind::Ssh
        | TerminalBackendKind::Kubernetes => {
            Ok(backend_from_config(&config.terminal, workspace_root)?.into())
        }
        TerminalBackendKind::Modal => {
            let api_base = secrets
                .get("HERMES_MODAL_API_URL")
                .map_or_else(|| "https://api.modal.com".to_owned(), |v| v.to_string());
            let workspace = secrets
                .get("HERMES_MODAL_WORKSPACE")
                .map_or_else(|| "default".to_owned(), |v| v.to_string());
            let app_name = secrets
                .get("HERMES_MODAL_APP")
                .map_or_else(|| "hermes".to_owned(), |v| v.to_string());
            let mut modal_cfg = ModalConfig::new(api_base, workspace, app_name)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let (Some(id), Some(secret)) = (
                secrets.get("MODAL_TOKEN_ID"),
                secrets.get("MODAL_TOKEN_SECRET"),
            ) {
                modal_cfg = modal_cfg.with_modal_keys(id.as_str(), secret.as_str());
            } else if let Some(token) = secrets.get("MODAL_BEARER_TOKEN") {
                modal_cfg = modal_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(ModalTerminal::new(modal_cfg)?))
        }
        TerminalBackendKind::Daytona => {
            let api_base = secrets.get("HERMES_DAYTONA_API_URL").map_or_else(
                || "https://app.daytona.io/api".to_owned(),
                |v| v.to_string(),
            );
            let sandbox_id = secrets
                .get("HERMES_DAYTONA_SANDBOX_ID")
                .map_or_else(|| "hermes-default".to_owned(), |v| v.to_string());
            let mut daytona_cfg = DaytonaConfig::new(api_base, sandbox_id)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let Some(token) = secrets.get("DAYTONA_API_KEY") {
                daytona_cfg = daytona_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(DaytonaTerminal::new(daytona_cfg)?))
        }
        TerminalBackendKind::Vercel => {
            let api_base = secrets
                .get("HERMES_VERCEL_API_URL")
                .map_or_else(|| "https://api.vercel.com".to_owned(), |v| v.to_string());
            let project_id = secrets
                .get("HERMES_VERCEL_PROJECT_ID")
                .map_or_else(|| "hermes".to_owned(), |v| v.to_string());
            let team_id = secrets
                .get("HERMES_VERCEL_TEAM_ID")
                .map_or_else(|| "default".to_owned(), |v| v.to_string());
            let mut vercel_cfg = VercelSandboxConfig::new(api_base, project_id, team_id)
                .with_timeout_secs(config.terminal.timeout_secs);
            if let Some(token) = secrets.get("VERCEL_TOKEN") {
                vercel_cfg = vercel_cfg.with_bearer_token(token.as_str());
            }
            Ok(Arc::new(VercelSandboxTerminal::new(vercel_cfg)?))
        }
    }
}

/// Resolve the React 19 dashboard static bundle directory from CLI override, environment, or defaults.
pub(crate) fn resolve_web_dist_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Some(dir) = std::env::var_os("HERMES_WEB_DIST_DIR")
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
    {
        return dir;
    }
    let local_dist = PathBuf::from("web/dist");
    if local_dist.join("index.html").is_file() {
        return local_dist;
    }
    let container_dist = PathBuf::from("/usr/share/hermes/web");
    if container_dist.join("index.html").is_file() {
        return container_dist;
    }
    local_dist
}

/// Parse `HERMES_MCP_REQUIRE_PINS`, aligning with `telegram_bool_setting` and failing closed on invalid values.
pub(crate) fn parse_mcp_require_pins(raw: Option<&str>) -> bool {
    let Some(raw) = raw else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" => true,
        "0" | "false" => false,
        _ => {
            tracing::warn!(
                "invalid HERMES_MCP_REQUIRE_PINS value; requiring preconfigured MCP tool pins"
            );
            true
        }
    }
}

/// Resolve `HERMES_MCP_REQUIRE_PINS` from the scoped secret store, failing closed on invalid or non-UTF-8 values.
pub(crate) fn mcp_require_pins_setting(secrets: &SecretScope) -> bool {
    resolve_mcp_require_pins(secrets, |key| std::env::var(key))
}

pub(crate) fn resolve_mcp_require_pins<F>(secrets: &SecretScope, env_lookup: F) -> bool
where
    F: FnOnce(&str) -> Result<String, std::env::VarError>,
{
    const KEY: &str = "HERMES_MCP_REQUIRE_PINS";
    if let Some(value) = secrets.get(KEY) {
        return parse_mcp_require_pins(Some(value.as_str()));
    }
    if secrets.allows_process_env_fallback()
        && matches!(env_lookup(KEY), Err(std::env::VarError::NotUnicode(_)))
    {
        tracing::warn!(
            "non-UTF-8 HERMES_MCP_REQUIRE_PINS value; requiring preconfigured MCP tool pins"
        );
        return true;
    }
    false
}

/// Secret-scope key carrying one server's validated CIMD `client_id` metadata URL.
fn mcp_oauth_cimd_secret_key(server_name: &str) -> String {
    let digest = hermes_security::Redactor::sha256_hex(server_name.as_bytes());
    format!("{MCP_OAUTH_CIMD_SECRET_PREFIX}{}", &digest[..16])
}

fn clear_mcp_oauth_cimd_settings(secrets: &mut SecretScope) {
    for key in secrets.keys() {
        if key.starts_with(MCP_OAUTH_CIMD_SECRET_PREFIX) {
            secrets.remove(&key);
        }
    }
}

fn mcp_oauth_string(
    server_name: &str,
    fields: &serde_json::Map<String, serde_json::Value>,
    key: &str,
) -> HermesResult<Option<String>> {
    match fields.get(key) {
        None => Ok(None),
        Some(serde_json::Value::String(value)) if !value.trim().is_empty() => {
            Ok(Some(value.clone()))
        }
        Some(serde_json::Value::String(_)) => Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth.{key} must be a nonempty string"
        ))),
        Some(_) => Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth.{key} must be a string"
        ))),
    }
}

/// Parse the optional `oauth` object on an MCP server entry.
///
/// Only CIMD client identification is supported here: `client_id` or
/// `client_metadata_url` must be a public HTTPS metadata document URL, `cimd: false`
/// (or a null `oauth`) disables it, and an empty object selects the published
/// default document.
fn parse_mcp_oauth_cimd_url(
    server_name: &str,
    value: &serde_json::Value,
) -> HermesResult<Option<String>> {
    const ALLOWED: &[&str] = &["cimd", "client_id", "client_metadata_url"];
    if value.is_null() {
        return Ok(None);
    }
    let fields = value.as_object().ok_or_else(|| {
        HermesError::Validation(format!(
            "MCP server '{server_name}' oauth must be an object"
        ))
    })?;
    if let Some(unknown) = fields.keys().find(|key| !ALLOWED.contains(&key.as_str())) {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' has unsupported oauth field '{unknown}'"
        )));
    }
    let cimd_enabled = match fields.get("cimd") {
        None => true,
        Some(serde_json::Value::Bool(enabled)) => *enabled,
        Some(_) => {
            return Err(HermesError::Validation(format!(
                "MCP server '{server_name}' oauth.cimd must be a boolean"
            )));
        }
    };
    if !cimd_enabled {
        return Ok(None);
    }
    let client_id = mcp_oauth_string(server_name, fields, "client_id")?;
    let metadata_url = mcp_oauth_string(server_name, fields, "client_metadata_url")?;
    if client_id.is_some() && metadata_url.is_some() {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' must set only one of oauth.client_id or oauth.client_metadata_url"
        )));
    }
    let raw = client_id
        .or(metadata_url)
        .unwrap_or_else(|| MCP_CIMD_CLIENT_METADATA_URL.to_owned());
    let validated = McpCimdClientId::parse(&raw).map_err(|_| {
        HermesError::Validation(format!(
            "MCP server '{server_name}' oauth client_id must be a public HTTPS CIMD metadata URL"
        ))
    })?;
    Ok(Some(validated.as_str().to_owned()))
}

/// Discover and register tools from enabled stdio or HTTP/SSE MCP servers.
///
/// Unreachable servers, invalid endpoints, and tools that fail pin verification
/// are logged and skipped without hiding their names or pin failures. Stdio
/// credentials are passed only to the child environment; HTTP credentials use
/// an authorization header and are never placed in the URL.
fn warn_mcp_error(server: &str, error: &HermesError, secrets: &SecretScope, message: &str) {
    let error = crate::output::redact_display_text(&error.to_string(), secrets);
    tracing::warn!(server = %server, %error, "{message}");
}

pub(crate) async fn register_mcp_tools(
    config: &HermesConfig,
    secrets: &SecretScope,
    registry: &mut ToolRegistry,
) {
    if !config.toolsets.is_enabled("mcp") {
        return;
    }
    let env_require_pins = mcp_require_pins_setting(secrets);
    let mut prefix_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for (name, server) in &config.mcp_servers {
        if server.enabled
            && let Ok(prefix) = McpToolAdapter::sanitize_server_segment(name)
        {
            *prefix_counts.entry(prefix).or_insert(0) += 1;
        }
    }
    let mut used_server_prefixes: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();
    for (name, server) in &config.mcp_servers {
        if !server.enabled {
            continue;
        }
        let Some(effective_server_name) =
            mcp_server_prefix(name, &prefix_counts, &mut used_server_prefixes)
        else {
            continue;
        };
        let token_env = mcp_token_env(name, server);
        let credential = if let Some(key) = token_env {
            let token = secrets.get(&key);
            if token.is_none() && server.bearer_token_env.is_some() {
                tracing::warn!(
                    server = %name,
                    env_key = %key,
                    "skipping MCP server with missing configured bearer credential"
                );
                continue;
            }
            token.map(|token| (key, token))
        } else {
            if server.bearer_token_env.is_some() {
                tracing::warn!(
                    server = %name,
                    "skipping MCP server with blank configured bearer credential"
                );
                continue;
            }
            None
        };
        let require_pins = server.require_pinned_tools || env_require_pins;
        let pins = Arc::new(
            ToolPinStore::from_pins(server.pinned_tool_hashes.clone()).with_strict(require_pins),
        );
        let allowed_tools = if server.allowed_tools.is_empty() {
            None
        } else {
            Some(server.allowed_tools.iter().cloned().collect())
        };
        let oauth_cimd = secrets.get(&mcp_oauth_cimd_secret_key(name));
        let transport = server.transport.trim().to_ascii_lowercase();
        let client_result: HermesResult<Arc<dyn McpClient>> = match transport.as_str() {
            "stdio" => {
                let command = server.command.clone().ok_or_else(|| {
                    HermesError::Config(format!("MCP stdio server '{name}' has no command"))
                });
                command.map(|command| {
                    let mut client = McpStdioClient::new(command, server.args.clone())
                        .with_pin_store(pins)
                        .with_allowed_tools(allowed_tools);
                    if let Some((key, token)) = credential {
                        client = client
                            .with_environment(std::collections::BTreeMap::from([(key, token)]));
                    }
                    Arc::new(client) as Arc<dyn McpClient>
                })
            }
            "http" | "https" | "sse" => {
                let url = server.url.as_deref().ok_or_else(|| {
                    HermesError::Config(format!("MCP HTTP server '{name}' has no URL"))
                });
                url.and_then(|url| {
                    let client = if server.allow_private {
                        McpHttpClient::new_allow_private(url)?
                    } else {
                        McpHttpClient::new(url)?
                    };
                    let mut client = client
                        .with_pin_store(pins)
                        .with_allowed_tools(allowed_tools)
                        .with_sse(transport == "sse")
                        .with_secret_scope(Arc::new(secrets.clone()));
                    if let Some(cimd) = oauth_cimd.as_ref() {
                        client = client.with_cimd_client_id(cimd.as_str())?;
                    }
                    if let Some((_key, token)) = credential {
                        client = client.with_bearer_token(token.as_str());
                    }
                    Ok(Arc::new(client) as Arc<dyn McpClient>)
                })
            }
            _ => Err(HermesError::Config(format!(
                "MCP server '{name}' has unsupported transport '{transport}'"
            ))),
        };
        let client = match client_result {
            Ok(client) => client,
            Err(error) => {
                let m = "skipping MCP server with invalid transport configuration";
                warn_mcp_error(name, &error, secrets, m);
                continue;
            }
        };
        let descriptors = match tokio::time::timeout(MCP_DISCOVERY_TIMEOUT, client.list_tools())
            .await
        {
            Ok(Ok(descriptors)) => descriptors,
            Ok(Err(error)) => {
                let m = "MCP server unreachable; continuing without its tools";
                warn_mcp_error(name, &error, secrets, m);
                continue;
            }
            Err(_) => {
                tracing::warn!(server = %name, "MCP discovery timed out; continuing without its tools");
                continue;
            }
        };
        let mut count = 0;
        for descriptor in descriptors {
            count += usize::from(register_mcp_descriptor(
                name,
                server,
                &effective_server_name,
                Arc::clone(&client),
                descriptor,
                registry,
            ));
        }
        tracing::info!(server = %name, tools = count, transport = %transport, "registered MCP tools");
    }
}

fn mcp_server_prefix(
    name: &str,
    prefix_counts: &std::collections::BTreeMap<String, usize>,
    used_server_prefixes: &mut std::collections::BTreeSet<String>,
) -> Option<String> {
    let base_prefix = match McpToolAdapter::sanitize_server_segment(name) {
        Ok(prefix) => prefix,
        Err(error) => {
            tracing::warn!(%error, "skipping MCP server with invalid name");
            return None;
        }
    };
    let effective_server_name = if prefix_counts.get(&base_prefix).copied().unwrap_or(0) > 1 {
        let digest = hermes_security::Redactor::sha256_hex(name.as_bytes());
        format!("{base_prefix}-{}", &digest[..8])
    } else {
        base_prefix
    };
    if !used_server_prefixes.insert(effective_server_name.clone()) {
        tracing::warn!(
            server_prefix = %effective_server_name,
            "skipping MCP server whose disambiguated prefix collides with an earlier server"
        );
        return None;
    }
    Some(effective_server_name)
}

fn register_mcp_descriptor(
    name: &str,
    server: &hermes_core::McpServerConfig,
    effective_server_name: &str,
    client: Arc<dyn McpClient>,
    descriptor: hermes_tools::McpToolDescriptor,
    registry: &mut ToolRegistry,
) -> bool {
    if !server.allowed_tools.is_empty() && !server.allowed_tools.contains(&descriptor.name) {
        tracing::info!(
            server = %name,
            tool = %sanitize_mcp_error_text(&descriptor.name),
            "skipping MCP tool outside configured allowlist"
        );
        return false;
    }
    match McpToolAdapter::new_namespaced(client, effective_server_name, descriptor) {
        Ok(adapter) => {
            let exposed_tool = hermes_tools::Tool::name(&adapter).to_owned();
            if registry.try_register(Arc::new(adapter)) {
                true
            } else {
                tracing::warn!(
                    server = %name,
                    tool = %exposed_tool,
                    "skipping MCP tool whose namespaced name collides with an existing tool"
                );
                false
            }
        }
        Err(error) => {
            tracing::warn!(
                server = %name,
                %error,
                "skipping MCP tool that failed validation or pin verification"
            );
            false
        }
    }
}

pub(crate) fn mcp_token_env(_name: &str, server: &hermes_core::McpServerConfig) -> Option<String> {
    server
        .bearer_token_env
        .as_deref()
        .map(|key| key.trim().to_owned())
        .filter(|key| !key.is_empty())
}

/// Resolve only the active home, without opening or creating profile state.
pub(crate) fn resolve_home(cli: &Cli) -> HermesResult<HermesHome> {
    HermesHome::resolve(cli.home.as_deref(), Some(&cli.profile))
}

/// Resolve and canonicalize the process workspace root.
pub(crate) fn canonical_workspace() -> HermesResult<PathBuf> {
    let current = std::env::current_dir()?;
    Ok(std::fs::canonicalize(current)?)
}

/// Resolve an existing session or create it with an optional caller-supplied ID.
pub(crate) fn ensure_session(
    agent: &AIAgent,
    store: &StateStore,
    requested_id: Option<&str>,
    title: Option<&str>,
    platform: &str,
    config: &HermesConfig,
    workspace_root: &Path,
) -> HermesResult<SessionMetadata> {
    let title = title
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("Hermes chat");
    let Some(requested_id) = requested_id else {
        return agent.new_session(title, platform);
    };
    validate_session_id(requested_id)?;
    let id = SessionId(requested_id.to_owned());
    if let Some(session) = store.get_session(&id)? {
        return Ok(session);
    }

    let now = OffsetDateTime::now_utc();
    let session = SessionMetadata {
        id,
        title: title.to_owned(),
        platform: platform.to_owned(),
        provider: config.provider.clone(),
        model: config.model.clone(),
        cwd: workspace_root.display().to_string(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
    };
    store.create_session(&session)?;
    Ok(session)
}

/// Project persisted messages into the TUI's initial application state.
pub(crate) fn initial_tui_state(
    home: &HermesHome,
    config: &HermesConfig,
    no_color: bool,
    session: &SessionMetadata,
    store: &StateStore,
) -> HermesResult<AppState> {
    let theme = config.display.theme;
    let mut state = AppState::new(
        home.profile(),
        &session.provider,
        &session.model,
        theme,
        no_color,
        session.id.clone(),
    );
    state.session_title.clone_from(&session.title);
    state.usage = session.usage;
    state.show_thinking = config.display.show_thinking;
    state.sessions = store.list_sessions(100, 0)?;

    for message in store.load_messages(&session.id)? {
        let entry = match message.role {
            Role::System => continue,
            Role::User => TranscriptEntry::User {
                content: message.content,
                timestamp: message.created_at,
            },
            Role::Assistant => TranscriptEntry::Assistant {
                content: message.content,
                reasoning: message.reasoning,
                show_reasoning: config.display.show_thinking,
                timestamp: message.created_at,
            },
            Role::Tool => TranscriptEntry::Tool(ToolCard {
                call_id: message.tool_call_id.unwrap_or_default(),
                name: message.name.unwrap_or_else(|| "tool".to_owned()),
                summary: String::new(),
                running: false,
                ok: Some(true),
                duration_ms: None,
                preview: message.content,
                collapsed: true,
            }),
        };
        state.transcript.push(entry);
    }
    let bundled_locales = bundled_locales_dir();
    Ok(attach_tui_i18n_catalog(
        state,
        home,
        bundled_locales.as_deref(),
        &config.display.language,
    ))
}

/// Redact a locale catalog load failure for logging.
///
/// Catalog errors may quote file paths or parse fragments from locale files,
/// so credential-shaped values and URL userinfo are stripped before the
/// message reaches logs. No scoped secrets are reachable on this path, so the
/// built-in pattern redaction runs over an empty scope.
fn redact_i18n_error(error: &HermesError) -> String {
    crate::output::redact_display_text(&error.to_string(), &SecretScope::in_memory())
}

/// Attach the terminal UI translation catalog, falling back to English when the
/// configured language catalog cannot be loaded.
fn attach_tui_i18n_catalog(
    state: AppState,
    home: &HermesHome,
    bundled_locales_dir: Option<&Path>,
    language: &str,
) -> AppState {
    match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, language) {
        Ok(catalog) => state.with_i18n_catalog(catalog),
        Err(error) => {
            let error = redact_i18n_error(&error);
            tracing::warn!(
                %error,
                language,
                "failed to load terminal UI translation catalog"
            );
            if normalize_language(language) == "en" {
                return state;
            }
            match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, "en") {
                Ok(catalog) => state.with_i18n_catalog(catalog),
                Err(english_error) => {
                    let english_error = redact_i18n_error(&english_error);
                    tracing::warn!(
                        %english_error,
                        "failed to load English terminal UI translation catalog"
                    );
                    state
                }
            }
        }
    }
}

/// Scheduled-job executor that runs prompts through a dedicated
/// non-interactive agent configured with [`DenyAllApprovalHandler`].
pub(crate) struct AgentJobExecutor {
    agent: Arc<AIAgent>,
    store: Arc<StateStore>,
    config: HermesConfig,
}

impl AgentJobExecutor {
    /// Create an executor backed by a dedicated non-interactive `agent`
    /// sharing `runtime`'s store and configuration.
    pub(crate) fn new(runtime: &AgentRuntime, agent: Arc<AIAgent>) -> Self {
        Self {
            agent,
            store: Arc::clone(&runtime.store),
            config: runtime.config.clone(),
        }
    }
}

impl JobExecutor for AgentJobExecutor {
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        self.execute_with_cancel(job, cancel_rx)
    }

    fn execute_with_cancel(
        &self,
        job: CronJobRecord,
        cancel_rx: tokio::sync::watch::Receiver<bool>,
    ) -> JobFuture<'_> {
        let agent = Arc::clone(&self.agent);
        let store = Arc::clone(&self.store);
        let config = self.config.clone();
        Box::pin(async move {
            let session_id = SessionId(format!("cron-run-{}", job.id));
            let workspace_root = agent.agent_config().workspace_root.clone();
            let session = ensure_session(
                &agent,
                &store,
                Some(session_id.as_str()),
                Some(&job.name),
                "cron",
                &config,
                &workspace_root,
            )?;
            let outcome = agent.run_turn(&session.id, &job.prompt, cancel_rx).await?;
            Ok(JobDispatchResult {
                ok: true,
                summary: outcome.final_response,
            })
        })
    }
}

/// Ensure event text and approval enums remain available to runtime adapters.
pub(crate) fn status_event(level: &str, message: &str) -> AgentEvent {
    AgentEvent::Status {
        level: level.to_owned(),
        message: message.to_owned(),
    }
}

/// Apply explicitly configured process integrations without mutating process env.
pub(crate) fn apply_runtime_overrides(
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
) -> HermesResult<()> {
    if let Some(raw) = secrets
        .get("HERMES_MCP_SERVERS_JSON")
        .map(|raw| raw.trim().to_owned())
        .filter(|raw| !raw.is_empty())
    {
        merge_mcp_servers_json_with_oauth(config, secrets, &raw)?;
    }
    config.validate()
}

/// Merge declarative MCP entries from `HERMES_MCP_SERVERS_JSON`, accepting the
/// same name-keyed object as `config.yaml` or an array with explicit `name` keys.
#[cfg(test)]
pub(crate) fn merge_mcp_servers_json(config: &mut HermesConfig, raw: &str) -> HermesResult<()> {
    merge_mcp_servers_json_entries(config, None, raw)
}

/// Merge MCP entries and persist each validated CIMD `client_id` URL into the
/// profile secret scope so registration can attach it without widening core config.
pub(crate) fn merge_mcp_servers_json_with_oauth(
    config: &mut HermesConfig,
    secrets: &mut SecretScope,
    raw: &str,
) -> HermesResult<()> {
    merge_mcp_servers_json_entries(config, Some(secrets), raw)
}

fn merge_mcp_servers_json_entries(
    config: &mut HermesConfig,
    secrets: Option<&mut SecretScope>,
    raw: &str,
) -> HermesResult<()> {
    let document: serde_json::Value = serde_json::from_str(raw).map_err(|error| {
        HermesError::Validation(format!("invalid HERMES_MCP_SERVERS_JSON: {error}"))
    })?;
    let mut entries = Vec::new();
    match document {
        serde_json::Value::Object(servers) => {
            for (name, value) in servers {
                entries.push((name, value));
            }
        }
        serde_json::Value::Array(servers) => {
            for value in servers {
                let serde_json::Value::Object(mut fields) = value else {
                    return Err(HermesError::Validation(
                        "every HERMES_MCP_SERVERS_JSON array entry must be an object".to_owned(),
                    ));
                };
                let name = fields
                    .remove("name")
                    .and_then(|name| name.as_str().map(str::to_owned))
                    .filter(|name| !name.trim().is_empty())
                    .ok_or_else(|| {
                        HermesError::Validation(
                            "every HERMES_MCP_SERVERS_JSON array entry requires a nonempty string name"
                                .to_owned(),
                        )
                    })?;
                entries.push((name, serde_json::Value::Object(fields)));
            }
        }
        _ => {
            return Err(HermesError::Validation(
                "HERMES_MCP_SERVERS_JSON must be an object or an array".to_owned(),
            ));
        }
    }
    let mut merged = config.mcp_servers.clone();
    let mut oauth_cimd = Vec::new();
    for (name, value) in entries {
        let (server, cimd) = parse_mcp_server(&name, value)?;
        if let Some(cimd) = cimd {
            oauth_cimd.push((name.clone(), cimd));
        }
        merged.insert(name, server);
    }
    config.mcp_servers = merged;
    config.validate()?;
    if let Some(secrets) = secrets {
        clear_mcp_oauth_cimd_settings(secrets);
        for (name, cimd) in oauth_cimd {
            secrets.set(&mcp_oauth_cimd_secret_key(&name), cimd)?;
        }
    }
    Ok(())
}

fn parse_mcp_server(
    server_name: &str,
    mut value: serde_json::Value,
) -> HermesResult<(hermes_core::McpServerConfig, Option<String>)> {
    let allowed = [
        "transport",
        "command",
        "args",
        "url",
        "bearer_token_env",
        "pinned_tool_hashes",
        "require_pinned_tools",
        "allowed_tools",
        "enabled",
        "allow_private",
        "oauth",
    ];
    let mut oauth_cimd = None;
    if let Some(fields) = value.as_object_mut() {
        if let Some(transport) = fields.remove("type") {
            fields.insert("transport".to_owned(), transport);
        }
        if let Some(unknown) = fields.keys().find(|key| !allowed.contains(&key.as_str())) {
            return Err(HermesError::Validation(format!(
                "unknown MCP server field '{unknown}'"
            )));
        }
        if let Some(oauth) = fields.remove("oauth") {
            oauth_cimd = parse_mcp_oauth_cimd_url(server_name, &oauth)?;
        }
    }
    let server: hermes_core::McpServerConfig = serde_json::from_value(value).map_err(|error| {
        HermesError::Validation(format!("invalid MCP server definition: {error}"))
    })?;
    if oauth_cimd.is_some()
        && !matches!(
            server.transport.trim().to_ascii_lowercase().as_str(),
            "http" | "https" | "sse"
        )
    {
        return Err(HermesError::Validation(format!(
            "MCP server '{server_name}' oauth is supported only for HTTP transports"
        )));
    }
    Ok((server, oauth_cimd))
}

/// Return the canonical environment key name for a provider credential.
pub(crate) fn provider_secret_name(provider: &str) -> &'static str {
    match provider.trim().to_ascii_lowercase().as_str() {
        "anthropic" => "ANTHROPIC_API_KEY",
        "openrouter" => "OPENROUTER_API_KEY",
        "nous" => "NOUS_API_KEY",
        "local" => "LOCAL_API_KEY",
        "compatible" => "COMPATIBLE_API_KEY",
        other => hermes_providers::find_provider_preset(other)
            .map_or("OPENAI_API_KEY", |preset| preset.api_key_env),
    }
}

/// Return the explicit theme selected for an invocation or its configured default.
pub(crate) fn selected_theme(cli: &Cli, config: &HermesConfig) -> ThemeName {
    cli.theme.unwrap_or(config.display.theme)
}

fn validate_session_id(id: &str) -> HermesResult<()> {
    if id.is_empty()
        || id.len() > 128
        || !id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
        })
    {
        return Err(HermesError::Validation(format!(
            "invalid session ID '{id}'; expected 1..=128 ASCII letters, digits, '-', '_', or '.'"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;

    use hermes_core::{
        HermesConfig, HermesHome, SecretScope, SessionId, ThemeName, ToolsetsConfig,
    };
    use hermes_tui::AppState;
    use tempfile::tempdir;

    fn test_tui_state() -> AppState {
        AppState::new(
            "default",
            "test-provider",
            "test-model",
            ThemeName::Dark,
            true,
            SessionId("test-session".to_owned()),
        )
    }

    #[test]
    fn whitespace_only_mcp_token_environment_name_is_absent() {
        let mut server = hermes_core::McpServerConfig {
            bearer_token_env: Some(" \t\r\n ".to_owned()),
            ..hermes_core::McpServerConfig::default()
        };
        assert_eq!(super::mcp_token_env("server", &server), None);

        server.bearer_token_env = Some(" HERMES_MCP_TOKEN ".to_owned());
        assert_eq!(
            super::mcp_token_env("server", &server),
            Some("HERMES_MCP_TOKEN".to_owned())
        );
    }

    #[test]
    fn bundled_skills_root_uses_upstream_env_name() {
        assert_eq!(super::BUNDLED_SKILLS_ENV, "HERMES_BUNDLED_SKILLS");

        let dir = tempdir().unwrap();
        let roots = super::bundled_skills_roots_from(Some(dir.path().as_os_str().to_os_string()));
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].0, super::SkillSource::Bundled);
        assert_eq!(roots[0].1.as_path(), dir.path());

        assert_eq!(
            super::bundled_skills_roots_from(Some(OsString::from(""))),
            [] as [(super::SkillSource, PathBuf); 0]
        );
        assert_eq!(
            super::bundled_skills_roots_from(Some(OsString::from(
                dir.path().join("missing").as_os_str()
            ))),
            [] as [(super::SkillSource, PathBuf); 0]
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_bundled_skills_directory_is_rejected() {
        let root = tempdir().unwrap();
        let real = root.path().join("packaged-skills");
        std::fs::create_dir_all(&real).unwrap();
        let linked = root.path().join("linked-skills");
        std::os::unix::fs::symlink(&real, &linked).unwrap();

        assert_eq!(
            super::bundled_skills_roots_from(Some(linked.as_os_str().to_os_string())),
            [] as [(super::SkillSource, PathBuf); 0]
        );
        // The same directory referenced directly is still accepted.
        assert_eq!(
            super::bundled_skills_roots_from(Some(real.as_os_str().to_os_string())).len(),
            1
        );
    }

    #[cfg(unix)]
    #[test]
    fn bundled_skills_root_rejects_symlinked_ancestor() {
        let root = tempdir().unwrap();
        let real_parent = root.path().join("real-parent");
        let real_directory = real_parent.join("subdir");
        std::fs::create_dir_all(&real_directory).unwrap();
        let linked_parent = root.path().join("linked-parent");
        std::os::unix::fs::symlink(&real_parent, &linked_parent).unwrap();
        let linked_directory = linked_parent.join("subdir");

        assert!(
            std::fs::symlink_metadata(&linked_directory).is_ok_and(|metadata| metadata.is_dir())
        );
        assert_eq!(
            super::configured_directory(Some(linked_directory.as_os_str().to_os_string())),
            None
        );
        assert_eq!(
            super::configured_directory(Some(real_directory.as_os_str().to_os_string())),
            Some(real_directory)
        );
    }

    #[test]
    fn upstream_toolset_disabling_covers_native_tools() {
        let root = tempdir().unwrap();
        let kernel_root = root.path().join("kernel");
        let kanban_path = root.path().join("kanban.json");
        let secrets = SecretScope::in_memory();
        let scratch_dir = kernel_root.join("hermes-kernel-sessions");

        // Leaf toolsets own their members outright, so subtract-only
        // selection still removes the whole set. Upstream only narrows
        // hermes-* bundles and posture toolsets (#33924).
        let leaf_disabled = ToolsetsConfig {
            disabled: vec![
                "code_execution".to_owned(),
                "browser".to_owned(),
                "terminal".to_owned(),
                "file".to_owned(),
                "vision".to_owned(),
            ],
            ..ToolsetsConfig::default()
        };
        let names = super::build_full_native_registry(
            &kernel_root,
            &kanban_path,
            &secrets,
            Some(&leaf_disabled),
        )
        .unwrap()
        .names();
        for absent in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "terminal",
            "read_file",
            "vision_analyze",
        ] {
            assert!(
                !names.iter().any(|name| name == absent),
                "'{absent}' survived a disabled leaf toolset: {names:?}"
            );
        }
        assert!(names.iter().any(|name| name == "kanban"));
        // A filtered-out code_execution must not construct its scratch root.
        assert!(!scratch_dir.exists());

        // `all` still subtracts every resolved member, including the native
        // stand-ins and the non-core bundle tools.
        let all_disabled = ToolsetsConfig {
            disabled: vec!["all".to_owned()],
            ..ToolsetsConfig::default()
        };
        // KanbanTool::open rejects a directory, so a successful build proves
        // the filtered registry never constructed a board at this path.
        let rejected_kanban_path = root.path().join("rejected-kanban");
        std::fs::create_dir(&rejected_kanban_path).unwrap();
        let names = super::build_full_native_registry(
            &kernel_root,
            &rejected_kanban_path,
            &secrets,
            Some(&all_disabled),
        )
        .unwrap()
        .names();
        for absent in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "kanban",
            "computer_use",
            "speak",
            "image_generation",
        ] {
            assert!(
                !names.iter().any(|name| name == absent),
                "'{absent}' survived disabled 'all': {names:?}"
            );
        }
        assert!(!scratch_dir.exists());
        // The sentinel path must survive untouched as a directory.
        assert!(rejected_kanban_path.is_dir());

        let bundle_enabled = ToolsetsConfig {
            enabled: vec!["hermes-cli".to_owned()],
            disabled: Vec::new(),
        };
        let enabled_kanban_path = root.path().join("enabled-kanban.json");
        let names = super::build_full_native_registry(
            &kernel_root,
            &enabled_kanban_path,
            &secrets,
            Some(&bundle_enabled),
        )
        .unwrap()
        .names();
        for present in [
            "code_execution",
            "browser",
            "browser_dialog",
            "browser_exec",
            "kanban",
        ] {
            assert!(
                names.iter().any(|name| name == present),
                "'{present}' missing from the enabled bundle: {names:?}"
            );
        }

        // With every toolset enabled the stand-ins are replaced by the real
        // tools and the eagerly created kernel state exists.
        let names = super::build_full_native_registry(
            &kernel_root,
            &kanban_path,
            &secrets,
            Some(&ToolsetsConfig::default()),
        )
        .unwrap()
        .names();
        for present in [
            "code_execution",
            "kanban",
            "browser",
            "browser_dialog",
            "browser_exec",
        ] {
            assert!(
                names.iter().any(|name| name == present),
                "'{present}' missing from the full registry: {names:?}"
            );
        }
        assert!(scratch_dir.is_dir());
    }

    #[test]
    fn upstream_posture_and_bundle_disabling_preserves_core_tools() {
        let root = tempdir().unwrap();
        let kernel_root = root.path().join("kernel");
        let kanban_path = root.path().join("kanban.json");
        let secrets = SecretScope::in_memory();

        // Platform bundles (`hermes-*`) and posture toolsets (`coding`)
        // re-list shared core tools without owning them, so disabling them
        // subtracts only their non-core delta and preserves the core.
        for disabled in ["coding", "hermes-cli"] {
            let bundle_or_posture = ToolsetsConfig {
                disabled: vec![disabled.to_owned()],
                ..ToolsetsConfig::default()
            };
            let names = super::build_full_native_registry(
                &kernel_root,
                &kanban_path,
                &secrets,
                Some(&bundle_or_posture),
            )
            .unwrap()
            .names();
            for present in [
                "code_execution",
                "browser",
                "browser_dialog",
                "browser_exec",
                "terminal",
                "read_file",
                "vision_analyze",
                "kanban",
                "computer_use",
                "speak",
                "image_generation",
            ] {
                assert!(
                    names.iter().any(|name| name == present),
                    "'{present}' was stripped by disabled '{disabled}': {names:?}"
                );
            }
        }
    }

    #[test]
    fn tui_state_attaches_catalog_for_configured_language() {
        let root = tempdir().unwrap();
        let bundled = root.path().join("bundled");
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("en.yaml"), "greeting: Hello\n").unwrap();
        std::fs::write(bundled.join("fr.yaml"), "greeting: Bonjour\n").unwrap();
        let profile = root.path().join("profile");
        let home = HermesHome::resolve(Some(profile.as_path()), None).unwrap();

        let state = super::attach_tui_i18n_catalog(test_tui_state(), &home, Some(&bundled), "fr");

        assert_eq!(state.translate("greeting", "fallback"), "Bonjour");
    }

    #[test]
    fn tui_state_keeps_english_when_catalog_fails_to_load() {
        let root = tempdir().unwrap();
        let bundled = root.path().join("bundled");
        std::fs::create_dir_all(&bundled).unwrap();
        std::fs::write(bundled.join("en.yaml"), "greeting: Hello\n").unwrap();
        std::fs::write(bundled.join("fr.yaml"), "greeting: [unterminated\n").unwrap();
        let profile = root.path().join("profile");
        let home = HermesHome::resolve(Some(profile.as_path()), None).unwrap();

        let state = super::attach_tui_i18n_catalog(test_tui_state(), &home, Some(&bundled), "fr");

        assert_eq!(state.translate("greeting", "fallback"), "Hello");
        assert_eq!(state.translate("missing", "fallback"), "fallback");
    }

    #[test]
    fn mcp_oauth_cimd_config_is_validated_and_plumbed_into_secrets() {
        let url = "https://client.example.com/oauth/client-metadata.json";
        let raw = format!(
            r#"{{"oauth-docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{{"client_metadata_url":"{url}"}}}}}}"#
        );
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw).unwrap();
        let key = super::mcp_oauth_cimd_secret_key("oauth-docs");
        assert_eq!(secrets.get(&key).unwrap().as_str(), url);
        assert!(config.mcp_servers.contains_key("oauth-docs"));

        // Removing the oauth block clears the stored CIMD identity.
        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp"}}"#,
        )
        .unwrap();
        assert!(secrets.get(&key).is_none());

        // `cimd: false` disables it; an empty object selects the published default.
        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{"cimd":false}}}"#,
        )
        .unwrap();
        assert!(secrets.get(&key).is_none());

        super::merge_mcp_servers_json_with_oauth(
            &mut config,
            &mut secrets,
            r#"{"oauth-docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{}}}"#,
        )
        .unwrap();
        assert_eq!(
            secrets.get(&key).unwrap().as_str(),
            super::MCP_CIMD_CLIENT_METADATA_URL
        );
    }

    #[test]
    fn runtime_mcp_oauth_override_reaches_registration_scope() {
        let url = "https://client.example.com/oauth/client-metadata.json";
        let raw = format!(
            r#"{{"oauth-docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{{"client_id":"{url}"}}}}}}"#
        );
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_MCP_SERVERS_JSON", raw).unwrap();
        super::apply_runtime_overrides(&mut config, &mut secrets).unwrap();
        let key = super::mcp_oauth_cimd_secret_key("oauth-docs");
        assert_eq!(secrets.get(&key).unwrap().as_str(), url);
    }

    #[test]
    fn mcp_oauth_cimd_config_refuses_unsafe_urls_and_unknown_fields() {
        for oauth in [
            r#"{"client_metadata_url":"http://client.example.com/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://user:pass@client.example.com/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/client-metadata.json?tok=oauth-q5"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/client-metadata.json#fragment"}"#,
            r#"{"client_metadata_url":"https://169.254.169.254/latest/meta-data/iam"}"#,
            r#"{"client_metadata_url":"https://metadata.google.internal/oauth/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/../client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://client.example.com/oauth/%2e%2e/client-metadata.json"}"#,
            r#"{"client_metadata_url":"https://127.0.0.1/oauth/client-metadata.json"}"#,
            r#"{"client_id":"opaque-registered-client"}"#,
            r#"{"client_id":"https://client.example.com/oauth/client-metadata.json","client_metadata_url":"https://client.example.com/oauth/other.json"}"#,
            r#"{"client_secret":"q5"}"#,
            r#"{"cimd":"yes"}"#,
            r#"{"client_metadata_url":""}"#,
        ] {
            let raw = format!(
                r#"{{"docs":{{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":{oauth}}}}}"#
            );
            let mut config = HermesConfig::default();
            let mut secrets = SecretScope::in_memory();
            let error = super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw)
                .unwrap_err()
                .to_string();
            assert!(!error.contains("oauth-q5"), "{oauth}: {error}");
            assert!(!error.contains("q5"), "{oauth}: {error}");
            assert!(!error.contains("user:pass"), "{oauth}: {error}");
            assert!(!error.contains("client.example.com"), "{oauth}: {error}");
            assert!(!config.mcp_servers.contains_key("docs"), "{oauth}");
            assert!(secrets.keys().is_empty(), "{oauth}");
        }

        let raw = r#"{"docs":{"transport":"http","url":"https://mcp.example.invalid/mcp","oauth":"oauth"}}"#;
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, raw).is_err());
        assert!(!config.mcp_servers.contains_key("docs"));
        assert_eq!(secrets.keys(), [] as [String; 0]);

        // OAuth client identity is meaningful only for HTTP transports.
        let raw = r#"{"docs":{"transport":"stdio","command":"/bin/echo","oauth":{}}}"#;
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        assert!(super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, raw).is_err());
        assert!(!config.mcp_servers.contains_key("docs"));
        assert_eq!(secrets.keys(), [] as [String; 0]);
    }
}
