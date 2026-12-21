//! Shared profile resolution and agent construction.

#![forbid(unsafe_code)]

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
    I18nCatalog, Message, Role, SecretScope, SessionId, SessionMetadata, TerminalBackendKind,
    ThemeName, TokenUsage, ToolsetsConfig, normalize_language,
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

/// Trusted system-wide installation directory for the web dashboard bundle.
const SYSTEM_WEB_DIST_DIR: &str = "/usr/share/hermes/web";

/// Child name marking the non-serving fallback beneath a rejected web bundle.
const WEB_DIST_UNAVAILABLE_SENTINEL: &str = ".hermes-web-dist-unavailable";

/// Maximum messages loaded when restoring the interactive transcript.
const MAX_TUI_HISTORY_MESSAGES: usize = 10_000;

/// Maximum serialized message bytes loaded when restoring the interactive transcript.
const MAX_TUI_HISTORY_BYTES: usize = 32 * 1024 * 1024;

/// Resolve an optional directory override from a raw environment value.
///
/// The value must name an absolute, non-root real directory without symlink
/// components: the packaged asset roots come from the environment, and
/// following a link would let an attacker-controlled value redirect them
/// anywhere on the filesystem.
fn configured_directory(value: Option<OsString>) -> Option<PathBuf> {
    value
        .filter(|raw| !raw.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .filter(|path| {
            let (mut current, tail) = hermes_core::paths::split_trusted_os_prefix(path);
            let mut saw_component = false;
            for component in tail.components() {
                match component {
                    std::path::Component::Normal(part) => {
                        saw_component = true;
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
            saw_component
                && std::fs::symlink_metadata(current).is_ok_and(|metadata| metadata.is_dir())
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
    /// The agents share the provider, state store, skills, secrets, terminal,
    /// and background process registry, but use independent tool registries,
    /// browser sessions, dialog registries, and execution approval gates. This
    /// keeps scheduled jobs from reaching interactive browser or approval state.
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
        let native = build_native_tooling_with_vision(
            &kernel_root,
            &kanban_path,
            self.secrets.as_ref(),
            Some(&config.toolsets),
            Some(&provider_router),
        )?;
        let mut registry = native.registry;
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
            tools,
            Arc::clone(&store),
            Arc::clone(&skills),
            Arc::clone(&self.secrets),
            approval_handler,
            Arc::clone(&terminal),
            Arc::clone(&background),
            Vec::new(),
        )?);
        let cron_agent = if include_cron_agent {
            let native = build_native_tooling_with_vision(
                &kernel_root,
                &kanban_path,
                self.secrets.as_ref(),
                Some(&config.toolsets),
                Some(&provider_router),
            )?;
            let mut cron_registry = native.registry;
            register_mcp_tools(&config, self.secrets.as_ref(), &mut cron_registry).await;
            Some(Arc::new(AIAgent::new(
                AgentConfig {
                    config: config.clone(),
                    context_window,
                    workspace_root,
                    home: self.home.clone(),
                },
                provider,
                Arc::new(cron_registry),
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

/// Native tools and the browser state instances owned by one registry.
#[cfg_attr(not(test), allow(dead_code))]
struct NativeTooling {
    registry: ToolRegistry,
    browser_sessions: Arc<BrowserSessionManager>,
    dialog_registry: Arc<DialogRegistry>,
    exec_approvals: Arc<ExecApprovalGate>,
}

/// Build the full 28-tool native registry, optionally filtered by `toolsets`.
pub(crate) fn build_full_native_registry(
    kernel_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
) -> HermesResult<ToolRegistry> {
    build_native_tooling_with_vision(kernel_root, kanban_path, secrets, toolsets, None)
        .map(|native| native.registry)
}

/// Every native tool registers before the single [`ToolRegistry::filtered`]
/// pass, so configured upstream toolset names (for example `coding` or
/// `hermes-cli`) govern native tools in both `enabled` and `disabled` exactly
/// like the default registry tools. Constructors that touch disk or build an
/// auxiliary provider run only when the filter admits their tool.
fn build_native_tooling_with_vision(
    kernel_root: &Path,
    kanban_path: &Path,
    secrets: &SecretScope,
    toolsets: Option<&ToolsetsConfig>,
    vision_router: Option<&ProviderRouter>,
) -> HermesResult<NativeTooling> {
    let mut registry = build_default_registry();

    let browser_sessions = Arc::new(BrowserSessionManager::default());
    let dialog_registry = Arc::new(DialogRegistry::new());
    let exec_approvals = Arc::new(ExecApprovalGate::default());
    registry.register(Arc::new(BrowserTool::with_cdp_config(
        Arc::clone(&browser_sessions),
        BrowserUrlPolicy::default(),
        resolve_cdp_config(secrets),
    )));
    registry.register(Arc::new(BrowserDialogTool::with_registry(
        Arc::clone(&browser_sessions),
        Arc::clone(&dialog_registry),
    )));
    registry.register(Arc::new(BrowserExecTool::with_tokio_runner(Arc::clone(
        &exec_approvals,
    ))));
    registry.register(Arc::new(ComputerUseTool::new(
        Arc::new(LazyCdpDesktopBackend::new(resolve_cdp_config(secrets))),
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
    Ok(NativeTooling {
        registry,
        browser_sessions,
        dialog_registry,
        exec_approvals,
    })
}

fn resolve_cdp_config(secrets: &SecretScope) -> CdpConfig {
    secrets
        .get("HERMES_BROWSER_CDP_URL")
        .or_else(|| secrets.get("HERMES_CDP_ENDPOINT"))
        .map_or_else(CdpConfig::default, |endpoint| {
            CdpConfig::new(endpoint.as_str())
        })
}

fn validate_custom_cloud_sandbox_api_url(env_key: &str, secrets: &SecretScope) -> HermesResult<()> {
    let Some(raw_url) = secrets.get(env_key) else {
        return Ok(());
    };
    let url = hermes_security::SsrfPolicy::validate_url(raw_url.as_str(), false).map_err(|_| {
        HermesError::Security(format!(
            "{env_key} must be a public HTTPS URL without userinfo or a private, loopback, or metadata destination"
        ))
    })?;
    if url.scheme() != "https" || !url.username().is_empty() || url.password().is_some() {
        return Err(HermesError::Security(format!(
            "{env_key} must be a public HTTPS URL without userinfo or a private, loopback, or metadata destination"
        )));
    }
    Ok(())
}

/// Construct any of the 7 supported terminal/cloud-sandbox backends.
pub(crate) fn build_terminal_backend(
    config: &HermesConfig,
    secrets: &SecretScope,
    workspace_root: PathBuf,
) -> HermesResult<Arc<dyn TerminalBackend>> {
    match config.terminal.backend {
        TerminalBackendKind::Modal => {
            validate_custom_cloud_sandbox_api_url("HERMES_MODAL_API_URL", secrets)?;
        }
        TerminalBackendKind::Daytona => {
            validate_custom_cloud_sandbox_api_url("HERMES_DAYTONA_API_URL", secrets)?;
        }
        TerminalBackendKind::Vercel => {
            validate_custom_cloud_sandbox_api_url("HERMES_VERCEL_API_URL", secrets)?;
        }
        TerminalBackendKind::Local
        | TerminalBackendKind::Docker
        | TerminalBackendKind::Ssh
        | TerminalBackendKind::Kubernetes => {}
    }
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

/// Resolve the React 19 dashboard static bundle directory from CLI override,
/// environment, trusted installed locations, or the current workspace.
pub(crate) fn resolve_web_dist_dir(explicit: Option<&Path>) -> PathBuf {
    let environment_bundle = std::env::var_os("HERMES_WEB_DIST_DIR").map(PathBuf::from);
    let trusted_install = PathBuf::from(SYSTEM_WEB_DIST_DIR);
    let executable_parent = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let workspace_bundle = PathBuf::from("web/dist");
    resolve_web_dist_dir_with(
        explicit,
        environment_bundle,
        &trusted_install,
        executable_parent.as_deref(),
        &workspace_bundle,
    )
}

/// Resolve a dashboard bundle with explicit inputs, preserving precedence:
/// CLI override, non-empty environment override, trusted system install,
/// executable-adjacent bundle, and only then the untrusted current directory.
///
/// Every candidate must pass [`is_safe_web_dist_dir`]. Caller-supplied
/// overrides (`explicit` or non-empty `HERMES_WEB_DIST_DIR`) fail closed when
/// missing or unsafe: they emit an error without logging their paths and
/// return a non-serving sentinel beneath `trusted_install` instead of silently
/// falling back to a system or CWD bundle. When no override is supplied, an
/// untrusted CWD bundle can never shadow an installed one.
pub(crate) fn resolve_web_dist_dir_with(
    explicit: Option<&Path>,
    environment_bundle: Option<PathBuf>,
    trusted_install: &Path,
    executable_parent: Option<&Path>,
    workspace_bundle: &Path,
) -> PathBuf {
    if let Some(candidate) = explicit {
        if let Some(dir) = validated_web_dist_override(Some(candidate), "explicit") {
            return dir.to_path_buf();
        }
        return trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL);
    }
    if let Some(dir) = environment_bundle.filter(|path| !path.as_os_str().is_empty()) {
        if validated_web_dist_override(Some(dir.as_path()), "HERMES_WEB_DIST_DIR").is_some() {
            return dir;
        }
        return trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL);
    }
    if is_safe_web_dist_dir(trusted_install) {
        return trusted_install.to_path_buf();
    }
    if let Some(dir) = executable_parent {
        for candidate in [dir.join("web/dist"), dir.join("share/hermes/web")] {
            if is_safe_web_dist_dir(&candidate) {
                return candidate;
            }
        }
    }
    if is_safe_web_dist_dir(workspace_bundle) {
        return workspace_bundle.to_path_buf();
    }
    trusted_install.join(WEB_DIST_UNAVAILABLE_SENTINEL)
}

/// Accept only a fully validated caller-supplied dashboard bundle.
fn validated_web_dist_override<'a>(
    candidate: Option<&'a Path>,
    source: &'static str,
) -> Option<&'a Path> {
    match candidate {
        Some(dir) if is_safe_web_dist_dir(dir) => Some(dir),
        Some(_) => {
            tracing::error!(
                override_source = source,
                "rejecting unsafe web dashboard override (path redacted); expected a non-root real directory without symlinks or parent components and a regular index.html"
            );
            None
        }
        None => None,
    }
}

/// Validate that `path` is a real dashboard directory containing a real
/// regular `index.html`, without symlinks or `..` components anywhere.
pub(crate) fn is_safe_web_dist_dir(path: &Path) -> bool {
    if path.as_os_str().is_empty() {
        return false;
    }
    let (anchor, tail) = hermes_core::paths::split_trusted_os_prefix(path);
    let mut current = anchor;
    let mut saw_component = false;
    for component in tail.components() {
        match component {
            std::path::Component::Normal(part) => {
                saw_component = true;
                current.push(part);
                let Ok(metadata) = std::fs::symlink_metadata(&current) else {
                    return false;
                };
                if metadata.file_type().is_symlink() || !metadata.is_dir() {
                    return false;
                }
            }
            std::path::Component::CurDir => {}
            std::path::Component::Prefix(_)
            | std::path::Component::RootDir
            | std::path::Component::ParentDir => return false,
        }
    }
    if !saw_component {
        return false;
    }
    let index = current.join("index.html");
    std::fs::symlink_metadata(&index)
        .is_ok_and(|metadata| !metadata.file_type().is_symlink() && metadata.is_file())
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

/// Return a server's CIMD metadata URL from profile-local secrets only.
///
/// `SecretScope::get` falls back to the launching process environment for the
/// default profile. An ambient `HERMES_MCP_OAUTH_CIMD_*` variable must never
/// activate CIMD for a server whose parsed configuration omitted `oauth`, so
/// only keys explicitly present in this scope are consulted.
pub(crate) fn mcp_oauth_cimd_setting(secrets: &SecretScope, server_name: &str) -> Option<String> {
    let key = mcp_oauth_cimd_secret_key(server_name);
    if !secrets.keys().contains(&key) {
        return None;
    }
    secrets
        .get_respecting_empty(&key)
        .filter(|value| !value.is_empty())
        .map(|value| value.to_string())
}

fn clear_mcp_oauth_cimd_settings<'a>(
    secrets: &mut SecretScope,
    server_names: impl Iterator<Item = &'a String>,
) {
    for name in server_names {
        secrets.remove(&mcp_oauth_cimd_secret_key(name));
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

/// Sanitize one MCP diagnostic fragment for logging.
///
/// Profile-scoped secrets and credential-shaped values are redacted first.
/// Control characters and Unicode bidirectional overrides are then stripped
/// before a second scoped redaction, so a secret split by such characters is
/// reassembled and redacted rather than emitted. Length capping and any
/// remaining controls are handled by [`sanitize_mcp_error_text`] only after
/// both redaction passes.
pub(crate) fn sanitize_mcp_diagnostic(text: &str, secrets: &SecretScope) -> String {
    let redacted = crate::output::redact_display_text(text, secrets);
    let stripped: String = redacted
        .chars()
        .filter(|character| !character.is_control() && !is_bidi_control(*character))
        .collect();
    let redacted_again = crate::output::redact_display_text(&stripped, secrets);
    sanitize_mcp_error_text(&redacted_again)
}

/// Whether `character` is a Unicode bidirectional formatting control.
pub(crate) fn is_bidi_control(character: char) -> bool {
    matches!(
        character,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

/// Log one sanitized MCP server error without exposing secrets or control text.
pub(crate) fn warn_mcp_error(
    server: &str,
    error: &HermesError,
    secrets: &SecretScope,
    message: &str,
) {
    let server = sanitize_mcp_diagnostic(server, secrets);
    let error = sanitize_mcp_diagnostic(&error.to_string(), secrets);
    tracing::warn!(server = %server, %error, "{message}");
}

/// Discover and register tools from enabled stdio or HTTP/SSE MCP servers.
///
/// Unreachable servers, invalid endpoints, and tools that fail pin verification
/// are logged and skipped without hiding their names or pin failures. Stdio
/// credentials are passed only to the child environment; HTTP credentials use
/// an authorization header and are never placed in the URL.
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
            mcp_server_prefix(name, &prefix_counts, &mut used_server_prefixes, secrets)
        else {
            continue;
        };
        let log_server = sanitize_mcp_diagnostic(name, secrets);
        let transport = server.transport.trim().to_ascii_lowercase();
        let Some(client) =
            build_mcp_transport_client(name, server, &transport, secrets, env_require_pins)
        else {
            continue;
        };
        let descriptors =
            match tokio::time::timeout(MCP_DISCOVERY_TIMEOUT, client.list_tools()).await {
                Ok(Ok(descriptors)) => descriptors,
                Ok(Err(error)) => {
                    let m = "MCP server unreachable; continuing without its tools";
                    warn_mcp_error(name, &error, secrets, m);
                    continue;
                }
                Err(_) => {
                    tracing::warn!(
                        server = %log_server,
                        "MCP discovery timed out; continuing without its tools"
                    );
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
                secrets,
            ));
        }
        tracing::info!(server = %log_server, tools = count, transport = %transport, "registered MCP tools");
    }
}

/// Build the transport client for one enabled MCP server.
///
/// The bearer credential is resolved from the profile secret scope: stdio
/// servers receive it only through the child environment, while HTTP/SSE
/// servers carry it as an authorization header and never in the URL. Returns
/// `None` after logging a warning when the server must be skipped because its
/// configured credential is missing or unsafe, its stdio command or HTTP URL is
/// absent, or its transport is unsupported.
fn build_mcp_transport_client(
    name: &str,
    server: &hermes_core::McpServerConfig,
    transport: &str,
    secrets: &SecretScope,
    env_require_pins: bool,
) -> Option<Arc<dyn McpClient>> {
    let log_server = sanitize_mcp_diagnostic(name, secrets);
    let token_env = mcp_token_env(name, server);
    let credential = if let Some(key) = token_env {
        let token = secrets.get(&key);
        if token.is_none() && server.bearer_token_env.is_some() {
            tracing::warn!(
                server = %log_server,
                env_key = %sanitize_mcp_diagnostic(&key, secrets),
                "skipping MCP server with missing configured bearer credential"
            );
            return None;
        }
        token.map(|token| (key, token))
    } else {
        if server.bearer_token_env.is_some() {
            tracing::warn!(
                server = %log_server,
                "skipping MCP server with blank or unsafe configured bearer credential"
            );
            return None;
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
    let oauth_cimd = mcp_oauth_cimd_setting(secrets, name);
    let client_result: HermesResult<Arc<dyn McpClient>> = match transport {
        "stdio" => {
            let command = server.command.clone().ok_or_else(|| {
                HermesError::Config(format!("MCP stdio server '{name}' has no command"))
            });
            command.map(|command| {
                let mut client = McpStdioClient::new(command, server.args.clone())
                    .with_pin_store(pins)
                    .with_allowed_tools(allowed_tools);
                if let Some((key, token)) = credential {
                    client =
                        client.with_environment(std::collections::BTreeMap::from([(key, token)]));
                }
                Arc::new(client) as Arc<dyn McpClient>
            })
        }
        "http" | "https" | "sse" => {
            let url = server
                .url
                .as_deref()
                .ok_or_else(|| HermesError::Config(format!("MCP HTTP server '{name}' has no URL")));
            url.and_then(|url| {
                let client = if server.allow_private {
                    McpHttpClient::new_allow_private(url)?
                } else {
                    McpHttpClient::new(url)?
                };
                let scoped_secrets = mcp_http_secret_scope(
                    name,
                    credential
                        .as_ref()
                        .map(|(key, token)| (key.as_str(), token.as_str())),
                    oauth_cimd.as_deref(),
                )?;
                let mut client = client
                    .with_pin_store(pins)
                    .with_allowed_tools(allowed_tools)
                    .with_sse(transport == "sse")
                    .with_secret_scope(Arc::new(scoped_secrets));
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
    match client_result {
        Ok(client) => Some(client),
        Err(error) => {
            let m = "skipping MCP server with invalid transport configuration";
            warn_mcp_error(name, &error, secrets, m);
            None
        }
    }
}

fn mcp_server_prefix(
    name: &str,
    prefix_counts: &std::collections::BTreeMap<String, usize>,
    used_server_prefixes: &mut std::collections::BTreeSet<String>,
    secrets: &SecretScope,
) -> Option<String> {
    let base_prefix = match McpToolAdapter::sanitize_server_segment(name) {
        Ok(prefix) => prefix,
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "skipping MCP server with invalid name",
            );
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
            server_prefix = %sanitize_mcp_diagnostic(&effective_server_name, secrets),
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
    secrets: &SecretScope,
) -> bool {
    let log_server = sanitize_mcp_diagnostic(name, secrets);
    if !server.allowed_tools.is_empty() && !server.allowed_tools.contains(&descriptor.name) {
        tracing::info!(
            server = %log_server,
            tool = %sanitize_mcp_diagnostic(&descriptor.name, secrets),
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
                    server = %log_server,
                    tool = %sanitize_mcp_diagnostic(&exposed_tool, secrets),
                    "skipping MCP tool whose namespaced name collides with an existing tool"
                );
                false
            }
        }
        Err(error) => {
            warn_mcp_error(
                name,
                &error,
                secrets,
                "skipping MCP tool that failed validation or pin verification",
            );
            false
        }
    }
}

fn mcp_http_secret_scope(
    name: &str,
    credential: Option<(&str, &str)>,
    oauth_cimd: Option<&str>,
) -> HermesResult<SecretScope> {
    let mut scoped = SecretScope::in_memory();
    if let Some((key, token)) = credential {
        scoped.set(key, token)?;
    }
    if let Some(cimd) = oauth_cimd {
        scoped.set(&mcp_oauth_cimd_secret_key(name), cimd)?;
    }
    Ok(scoped)
}

pub(crate) fn mcp_token_env(_name: &str, server: &hermes_core::McpServerConfig) -> Option<String> {
    let is_stdio = server.transport.trim().eq_ignore_ascii_case("stdio");
    server
        .bearer_token_env
        .as_deref()
        .map(str::trim)
        .filter(|key| hermes_core::config::is_valid_mcp_bearer_token_env(key, is_stdio))
        .map(str::to_owned)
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

/// Approximate the persisted size of one transcript row using the same
/// accounting as `hermes-storage` bounded message paging.
fn message_storage_bytes(message: &Message) -> usize {
    let tool_bytes = message
        .tool_calls
        .iter()
        .map(|call| {
            call.id
                .len()
                .saturating_add(call.name.len())
                .saturating_add(call.arguments.to_string().len())
        })
        .fold(0_usize, usize::saturating_add);
    let image_bytes = message.images.iter().fold(0_usize, |total, image| {
        total
            .saturating_add(image.media_type.len())
            .saturating_add(image.data_base64.len())
            .saturating_add(image.detail.as_ref().map_or(0, String::len))
    });
    message
        .content
        .len()
        .saturating_add(message.reasoning.as_ref().map_or(0, String::len))
        .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
        .saturating_add(message.name.as_ref().map_or(0, String::len))
        .saturating_add(message.uid.as_ref().map_or(0, String::len))
        .saturating_add(message.display_kind.as_ref().map_or(0, String::len))
        .saturating_add(tool_bytes)
        .saturating_add(image_bytes)
}

/// Load one complete interactive transcript only when both hard limits admit it.
fn load_tui_messages_bounded(
    store: &StateStore,
    session_id: &SessionId,
    message_limit: usize,
    byte_limit: usize,
) -> HermesResult<Vec<Message>> {
    let page = store.load_messages_page_bounded(session_id, None, 0, message_limit, byte_limit)?;
    // `load_messages_page_bounded` always retains the first row so cursor
    // pagination can advance; re-check the accounting total here so a single
    // oversized message cannot bypass the TUI's hard byte cap.
    let total_bytes = page
        .messages
        .iter()
        .map(message_storage_bytes)
        .fold(0_usize, usize::saturating_add);
    if page.has_more || total_bytes > byte_limit {
        return Err(HermesError::Validation(
            "session transcript exceeds the interactive history limit".to_owned(),
        ));
    }
    Ok(page.messages)
}

/// Project persisted messages into the TUI's initial application state.
pub(crate) fn initial_tui_state(
    home: &HermesHome,
    config: &HermesConfig,
    no_color: bool,
    session: &SessionMetadata,
    store: &StateStore,
    secrets: &SecretScope,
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

    for message in load_tui_messages_bounded(
        store,
        &session.id,
        MAX_TUI_HISTORY_MESSAGES,
        MAX_TUI_HISTORY_BYTES,
    )? {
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
        secrets,
    ))
}

/// Redact a locale catalog load failure for logging.
///
/// Catalog errors may quote file paths or parse fragments from locale files,
/// so profile-scoped secrets, credential-shaped values, and URL userinfo are
/// stripped before the message reaches logs.
fn redact_i18n_error(error: &HermesError, secrets: &SecretScope) -> String {
    sanitize_mcp_diagnostic(&error.to_string(), secrets)
}

/// Attach the terminal UI translation catalog, falling back to English when the
/// configured language catalog cannot be loaded.
fn attach_tui_i18n_catalog(
    state: AppState,
    home: &HermesHome,
    bundled_locales_dir: Option<&Path>,
    language: &str,
    secrets: &SecretScope,
) -> AppState {
    match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, language) {
        Ok(catalog) => state.with_i18n_catalog(catalog),
        Err(error) => {
            let error = redact_i18n_error(&error, secrets);
            let language = sanitize_mcp_diagnostic(language, secrets);
            tracing::warn!(
                %error,
                %language,
                "failed to load terminal UI translation catalog"
            );
            if normalize_language(&language) == "en" {
                return state;
            }
            match I18nCatalog::load_with_tui_overlay(home, bundled_locales_dir, "en") {
                Ok(catalog) => state.with_i18n_catalog(catalog),
                Err(english_error) => {
                    let english_error = redact_i18n_error(&english_error, secrets);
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

/// Generate a fresh, valid session identifier for one scheduled execution.
fn cron_run_session_id(job_id: &str) -> HermesResult<SessionId> {
    let session_id = SessionId(format!("cron-run-{job_id}-{}", SessionId::generate()));
    validate_session_id(session_id.as_str())?;
    Ok(session_id)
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
            let session_id = cron_run_session_id(&job.id)?;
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
    let empty_secrets = SecretScope::in_memory();
    let redaction_secrets = secrets.as_deref().unwrap_or(&empty_secrets);
    let document: serde_json::Value = serde_json::from_str(raw).map_err(|error| {
        let detail = sanitize_mcp_diagnostic(&error.to_string(), redaction_secrets);
        HermesError::Validation(format!("invalid HERMES_MCP_SERVERS_JSON: {detail}"))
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
    let mut oauth_cimd = std::collections::BTreeMap::new();
    for (name, value) in entries {
        let (server, cimd) = parse_mcp_server(&name, value, redaction_secrets)?;
        oauth_cimd.insert(name.clone(), cimd);
        merged.insert(name, server);
    }
    let mut candidate = config.clone();
    candidate.mcp_servers = merged;
    candidate
        .validate()
        .map_err(|error| redact_mcp_validation_error(error, redaction_secrets))?;
    config.mcp_servers = candidate.mcp_servers;
    if let Some(secrets) = secrets {
        clear_mcp_oauth_cimd_settings(secrets, oauth_cimd.keys());
        for (name, cimd) in oauth_cimd {
            if let Some(cimd) = cimd {
                secrets.set(&mcp_oauth_cimd_secret_key(&name), cimd)?;
            }
        }
    }
    Ok(())
}

fn redact_mcp_validation_error(error: HermesError, secrets: &SecretScope) -> HermesError {
    match error {
        HermesError::Validation(message) => {
            HermesError::Validation(sanitize_mcp_diagnostic(&message, secrets))
        }
        HermesError::Config(message) => {
            HermesError::Config(sanitize_mcp_diagnostic(&message, secrets))
        }
        HermesError::Serialization(message) => {
            HermesError::Serialization(sanitize_mcp_diagnostic(&message, secrets))
        }
        other => other,
    }
}

fn parse_mcp_server(
    server_name: &str,
    value: serde_json::Value,
    secrets: &SecretScope,
) -> HermesResult<(hermes_core::McpServerConfig, Option<String>)> {
    parse_mcp_server_inner(server_name, value)
        .map_err(|error| redact_mcp_validation_error(error, secrets))
}

fn parse_mcp_server_inner(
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
        if fields.contains_key("type") && fields.contains_key("transport") {
            return Err(HermesError::Validation(
                "MCP server must not specify both 'type' and 'transport'".to_owned(),
            ));
        }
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
    if let Some(key) = server.bearer_token_env.as_deref() {
        let is_stdio = server.transport.trim().eq_ignore_ascii_case("stdio");
        if !hermes_core::config::is_valid_mcp_bearer_token_env(key, is_stdio) {
            return Err(HermesError::Validation(format!(
                "MCP server '{server_name}' has an invalid or unsafe bearer_token_env"
            )));
        }
    }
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
        return Err(HermesError::Validation(
            "invalid session ID; expected 1..=128 ASCII letters, digits, '-', '_', or '.'"
                .to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::ffi::OsString;
    use std::path::PathBuf;
    use std::sync::Arc;

    use hermes_core::{
        HermesConfig, HermesError, HermesHome, Message, SecretScope, SessionId, SessionMetadata,
        ThemeName, TokenUsage, ToolsetsConfig,
    };
    use hermes_storage::StateStore;
    use hermes_tui::AppState;
    use tempfile::tempdir;

    /// Child-process marker proving the ambient-CIMD regression branch ran.
    const AMBIENT_CIMD_TEST_MARKER: &str = "HERMES_APP_SEC_TEST_AMBIENT_CIMD_CHILD";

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

    fn test_session_metadata(id: &str) -> SessionMetadata {
        let now = time::OffsetDateTime::now_utc();
        SessionMetadata {
            id: SessionId(id.to_owned()),
            title: format!("Session {id}"),
            platform: "cli".to_owned(),
            provider: "test-provider".to_owned(),
            model: "test-model".to_owned(),
            cwd: "/workspace".to_owned(),
            parent_session_id: None,
            usage: TokenUsage::default(),
            message_count: 0,
            created_at: now,
            updated_at: now,
        }
    }

    fn write_test_web_dist(path: &std::path::Path) {
        std::fs::create_dir_all(path).unwrap();
        std::fs::write(path.join("index.html"), "<html></html>").unwrap();
    }

    #[test]
    fn whitespace_only_mcp_token_environment_name_is_absent() {
        let mut server = hermes_core::McpServerConfig {
            transport: "http".to_owned(),
            bearer_token_env: Some(" \t\r\n ".to_owned()),
            ..hermes_core::McpServerConfig::default()
        };
        assert_eq!(super::mcp_token_env("server", &server), None);

        server.bearer_token_env = Some(" HERMES_MCP_TOKEN ".to_owned());
        assert_eq!(
            super::mcp_token_env("server", &server),
            Some("HERMES_MCP_TOKEN".to_owned())
        );

        server.transport = "stdio".to_owned();
        assert_eq!(super::mcp_token_env("server", &server), None);
    }

    #[test]
    fn mcp_ingestion_rejects_unsafe_credentials_and_transport_conflicts() {
        let mut server = hermes_core::McpServerConfig {
            transport: "https".to_owned(),
            url: Some("https://mcp.example.invalid/mcp".to_owned()),
            ..hermes_core::McpServerConfig::default()
        };
        for rejected in [
            "OPENAI_API_KEY",
            "AWS_SECRET_ACCESS_KEY",
            "HERMES_MCP_SERVERS_JSON",
            "HERMES_GATEWAY_TOKEN",
            "MCP_TOKÉN",
        ] {
            server.bearer_token_env = Some(rejected.to_owned());
            assert_eq!(super::mcp_token_env("server", &server), None);
            assert!(
                super::build_mcp_transport_client(
                    "server",
                    &server,
                    "https",
                    &SecretScope::in_memory(),
                    false,
                )
                .is_none()
            );

            let raw = serde_json::json!({
                "server": {
                    "transport": "https",
                    "url": "https://mcp.example.invalid/mcp",
                    "bearer_token_env": rejected
                }
            })
            .to_string();
            let mut config = HermesConfig::default();
            assert!(super::merge_mcp_servers_json(&mut config, &raw).is_err());
            assert_eq!(config.mcp_servers.len(), 0);
        }
        server.transport = "stdio".to_owned();
        server.command = Some("/bin/echo".to_owned());
        server.bearer_token_env = Some("HERMES_MCP_TOKEN".to_owned());
        assert_eq!(super::mcp_token_env("server", &server), None);

        let mut config = HermesConfig::default();
        let error = super::merge_mcp_servers_json(
            &mut config,
            r#"{"server":{"type":"http","transport":"https","url":"https://mcp.example.invalid/mcp"}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("both 'type' and 'transport'"), "{error}");
        assert_eq!(config.mcp_servers.len(), 0);
    }

    #[test]
    fn mcp_parse_errors_redact_profile_secrets_and_log_controls() {
        let scoped_secret = concat!("mcp-json-", "fixture-secret");
        let field_name = format!("{scoped_secret}\n\u{202e}");
        let mut secrets = SecretScope::in_memory();
        secrets.set("MCP_APP_FIXTURE_TOKEN", scoped_secret).unwrap();
        let mut fields = serde_json::Map::new();
        fields.insert(
            "transport".to_owned(),
            serde_json::Value::String("http".to_owned()),
        );
        fields.insert(
            "url".to_owned(),
            serde_json::Value::String("https://mcp.example.invalid/mcp".to_owned()),
        );
        fields.insert(field_name, serde_json::Value::Bool(true));
        let raw = serde_json::json!({"server": fields}).to_string();
        let mut config = HermesConfig::default();

        let error = super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &raw)
            .unwrap_err()
            .to_string();
        assert!(!error.contains(scoped_secret), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.chars().any(char::is_control), "{error:?}");
        assert!(!error.chars().any(super::is_bidi_control), "{error:?}");
        assert_eq!(config.mcp_servers.len(), 0);
    }

    #[test]
    fn duplicate_mcp_entries_clear_cimd_without_wiping_untouched_servers() {
        let client_id = "https://first.example.com/oauth/client-metadata.json";
        let untouched_id = "https://untouched.example.com/oauth/client-metadata.json";
        let duplicate_key = super::mcp_oauth_cimd_secret_key("duplicate");
        let untouched_key = super::mcp_oauth_cimd_secret_key("yaml-only");
        let mut config = HermesConfig::default();
        let mut secrets = SecretScope::in_memory();
        secrets.set(&untouched_key, untouched_id).unwrap();

        let omitted = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/final"
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &omitted).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            secrets.get(&untouched_key).map(|value| value.to_string()),
            Some(untouched_id.to_owned())
        );

        let switched = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "stdio",
                "command": "/bin/echo"
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &switched).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            config.mcp_servers.get("duplicate").map(|server| {
                (
                    server.transport.as_str(),
                    server.command.as_deref(),
                    server.url.as_deref(),
                )
            }),
            Some(("stdio", Some("/bin/echo"), None))
        );

        let disabled = serde_json::json!([
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/mcp",
                "oauth": {"client_metadata_url": client_id}
            },
            {
                "name": "duplicate",
                "transport": "http",
                "url": "https://mcp.example.invalid/final",
                "oauth": {"cimd": false}
            }
        ])
        .to_string();
        super::merge_mcp_servers_json_with_oauth(&mut config, &mut secrets, &disabled).unwrap();
        assert!(secrets.get(&duplicate_key).is_none());
        assert_eq!(
            secrets.get(&untouched_key).map(|value| value.to_string()),
            Some(untouched_id.to_owned())
        );
    }

    #[test]
    fn mcp_http_scope_contains_only_the_server_token_and_cimd() {
        let token = concat!("mcp-scoped-", "fixture-token");
        let cimd = "https://client.example.com/oauth/client-metadata.json";
        let scoped = super::mcp_http_secret_scope(
            "scoped-server",
            Some(("MCP_SCOPED_TOKEN", token)),
            Some(cimd),
        )
        .unwrap();
        let cimd_key = super::mcp_oauth_cimd_secret_key("scoped-server");

        assert_eq!(scoped.keys().len(), 2);
        assert_eq!(
            scoped
                .get("MCP_SCOPED_TOKEN")
                .map(|value| value.to_string()),
            Some(token.to_owned())
        );
        assert_eq!(
            scoped.get(&cimd_key).map(|value| value.to_string()),
            Some(cimd.to_owned())
        );
        assert!(scoped.get("OPENAI_API_KEY").is_none());
        assert_eq!(
            super::mcp_http_secret_scope("empty", None, None)
                .unwrap()
                .keys()
                .len(),
            0
        );
    }

    #[test]
    fn custom_cloud_sandbox_urls_require_public_https() {
        for (backend, env_key, credential_key) in [
            (
                hermes_core::TerminalBackendKind::Modal,
                "HERMES_MODAL_API_URL",
                "MODAL_BEARER_TOKEN",
            ),
            (
                hermes_core::TerminalBackendKind::Daytona,
                "HERMES_DAYTONA_API_URL",
                "DAYTONA_API_KEY",
            ),
            (
                hermes_core::TerminalBackendKind::Vercel,
                "HERMES_VERCEL_API_URL",
                "VERCEL_TOKEN",
            ),
        ] {
            for rejected in [
                "http://8.8.8.8/api",
                "https://127.0.0.1/api",
                "https://10.0.0.1/api",
                "https://169.254.169.254/latest/meta-data",
                concat!(
                    "https://user:fixture-password",
                    "@",
                    "8.8.8.8/api?reflect=fixture-sensitive"
                ),
            ] {
                let mut config = HermesConfig::default();
                config.terminal.backend = backend;
                let mut secrets = SecretScope::in_memory();
                secrets.set(env_key, rejected).unwrap();
                secrets
                    .set(credential_key, "fixture-cloud-credential")
                    .unwrap();
                let Err(error) = super::build_terminal_backend(
                    &config,
                    &secrets,
                    PathBuf::from("/host/workspace"),
                ) else {
                    panic!("{backend:?} accepted unsafe URL {rejected}")
                };
                assert!(matches!(error, HermesError::Security(_)), "{error}");
                assert!(!error.to_string().contains("fixture-sensitive"));
                assert!(!error.to_string().contains("fixture-password"));
            }

            let mut config = HermesConfig::default();
            config.terminal.backend = backend;
            let mut secrets = SecretScope::in_memory();
            secrets.set(env_key, "https://8.8.8.8/api").unwrap();
            secrets
                .set(credential_key, "fixture-cloud-credential")
                .unwrap();
            assert!(
                super::build_terminal_backend(&config, &secrets, PathBuf::from("/host/workspace"),)
                    .is_ok(),
                "{backend:?} rejected a public HTTPS API URL"
            );
        }
    }

    #[test]
    fn cdp_resolution_uses_one_precedence_and_session_errors_are_sanitized() {
        let primary = "http://127.0.0.1:9222";
        let fallback = "http://127.0.0.1:9333";
        let mut secrets = SecretScope::in_memory();
        secrets.set("HERMES_BROWSER_CDP_URL", primary).unwrap();
        secrets.set("HERMES_CDP_ENDPOINT", fallback).unwrap();
        assert_eq!(super::resolve_cdp_config(&secrets).endpoint, primary);
        secrets.remove("HERMES_BROWSER_CDP_URL");
        assert_eq!(super::resolve_cdp_config(&secrets).endpoint, fallback);
        secrets.remove("HERMES_CDP_ENDPOINT");
        assert_eq!(
            super::resolve_cdp_config(&secrets).endpoint,
            super::CdpConfig::default().endpoint
        );

        let identifier = ["session", "example.invalid"].join("@");
        let error = super::validate_session_id(&format!("{identifier}\n\u{202e}"))
            .unwrap_err()
            .to_string();
        assert!(!error.contains(&identifier), "{error}");
        assert!(!error.chars().any(char::is_control), "{error:?}");
        assert!(!error.chars().any(super::is_bidi_control), "{error:?}");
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

    #[test]
    fn configured_directory_rejects_component_less_and_relative_paths() {
        for rejected in ["", ".", "./", "/", "relative-directory"] {
            assert_eq!(
                super::configured_directory(Some(OsString::from(rejected))),
                None,
                "unsafe configured directory was accepted: {rejected:?}"
            );
        }

        let valid = tempdir().unwrap();
        assert_eq!(
            super::configured_directory(Some(valid.path().as_os_str().to_os_string())),
            Some(valid.path().to_path_buf())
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
    fn web_dist_resolution_prefers_trusted_installs_over_cwd_bundle() {
        let root = tempdir().unwrap();
        let installed_bundle = root.path().join("system-web");
        let executable_parent = root.path().join("bin");
        let adjacent_bundle = executable_parent.join("web/dist");
        let shared_bundle = executable_parent.join("share/hermes/web");
        let workspace_bundle = root.path().join("cwd-web");
        write_test_web_dist(&installed_bundle);
        write_test_web_dist(&adjacent_bundle);
        write_test_web_dist(&shared_bundle);
        write_test_web_dist(&workspace_bundle);

        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            installed_bundle
        );

        std::fs::remove_dir_all(&installed_bundle).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            adjacent_bundle
        );

        std::fs::remove_dir_all(&adjacent_bundle).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            shared_bundle
        );

        std::fs::remove_dir_all(&executable_parent).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle
            ),
            workspace_bundle
        );

        let explicit_bundle = root.path().join("explicit-web");
        write_test_web_dist(&explicit_bundle);
        assert_eq!(
            super::resolve_web_dist_dir_with(
                Some(&explicit_bundle),
                Some(workspace_bundle.clone()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            explicit_bundle
        );

        let environment_bundle = root.path().join("env-web");
        write_test_web_dist(&environment_bundle);
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                Some(environment_bundle.clone()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            environment_bundle
        );
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                Some(PathBuf::new()),
                &installed_bundle,
                Some(&executable_parent),
                &workspace_bundle,
            ),
            workspace_bundle
        );
    }

    #[test]
    fn web_dist_overrides_reject_missing_root_and_non_regular_targets() {
        let root = tempdir().unwrap();
        let trusted_bundle = root.path().join("trusted-web");
        let workspace_bundle = root.path().join("workspace-web");
        let real_bundle = root.path().join("real-web");
        write_test_web_dist(&trusted_bundle);
        write_test_web_dist(&workspace_bundle);
        write_test_web_dist(&real_bundle);

        let non_regular_index = root.path().join("directory-index-web");
        std::fs::create_dir_all(non_regular_index.join("index.html")).unwrap();
        let not_a_directory = root.path().join("file-web");
        std::fs::write(&not_a_directory, "not a directory").unwrap();
        let rejected = [
            root.path().join("missing-web"),
            PathBuf::from("/"),
            PathBuf::from("."),
            non_regular_index,
            not_a_directory,
            real_bundle.join("..").join("real-web"),
        ];

        let fallback = trusted_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        for unsafe_bundle in rejected {
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    Some(&unsafe_bundle),
                    None,
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback,
                "explicit override bypassed validation: {unsafe_bundle:?}"
            );
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    None,
                    Some(unsafe_bundle.clone()),
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback,
                "environment override bypassed validation: {unsafe_bundle:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn web_dist_overrides_reject_symlinked_directories_and_index() {
        let root = tempdir().unwrap();
        let real_bundle = root.path().join("real-web");
        let trusted_bundle = root.path().join("trusted-web");
        let workspace_bundle = root.path().join("workspace-web");
        write_test_web_dist(&real_bundle);
        write_test_web_dist(&trusted_bundle);
        write_test_web_dist(&workspace_bundle);

        let linked_dist = root.path().join("linked-web");
        std::os::unix::fs::symlink(&real_bundle, &linked_dist).unwrap();
        let linked_index = root.path().join("linked-index-web");
        std::fs::create_dir_all(&linked_index).unwrap();
        std::os::unix::fs::symlink(
            real_bundle.join("index.html"),
            linked_index.join("index.html"),
        )
        .unwrap();

        let fallback = trusted_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        for unsafe_bundle in [linked_dist, linked_index] {
            assert!(unsafe_bundle.join("index.html").is_file());
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    Some(&unsafe_bundle),
                    None,
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback
            );
            assert_eq!(
                super::resolve_web_dist_dir_with(
                    None,
                    Some(unsafe_bundle.clone()),
                    &trusted_bundle,
                    None,
                    &workspace_bundle,
                ),
                fallback
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn web_dist_resolution_rejects_symlinked_cwd_bundle_and_index() {
        let root = tempdir().unwrap();
        let real = root.path().join("real-web");
        write_test_web_dist(&real);

        // A trusted install that is itself a symlink is rejected, yet probing
        // through it with `join("index.html").is_file()` would follow the link.
        let installed_bundle = root.path().join("system-web");
        std::os::unix::fs::symlink(&real, &installed_bundle).unwrap();
        let fallback = installed_bundle.join(super::WEB_DIST_UNAVAILABLE_SENTINEL);
        assert!(installed_bundle.join("index.html").is_file());

        let linked_dist = root.path().join("linked-web");
        std::os::unix::fs::symlink(&real, &linked_dist).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(None, None, &installed_bundle, None, &linked_dist),
            fallback
        );
        assert_ne!(fallback, installed_bundle);
        assert!(!fallback.join("index.html").is_file());

        let index_dir = root.path().join("index-web");
        std::fs::create_dir_all(&index_dir).unwrap();
        std::os::unix::fs::symlink(real.join("index.html"), index_dir.join("index.html")).unwrap();
        assert_eq!(
            super::resolve_web_dist_dir_with(None, None, &installed_bundle, None, &index_dir),
            fallback
        );

        let parent_component = real.join("..").join("real-web");
        assert_eq!(
            super::resolve_web_dist_dir_with(
                None,
                None,
                &installed_bundle,
                None,
                &parent_component
            ),
            fallback
        );
    }

    #[test]
    fn cron_registries_isolate_browser_dialog_and_execution_approval_state() {
        let root = tempdir().unwrap();
        let secrets = SecretScope::in_memory();
        let interactive = super::build_native_tooling_with_vision(
            &root.path().join("interactive-kernel"),
            &root.path().join("interactive-kanban.json"),
            &secrets,
            Some(&ToolsetsConfig::default()),
            None,
        )
        .unwrap();
        let cron = super::build_native_tooling_with_vision(
            &root.path().join("cron-kernel"),
            &root.path().join("cron-kanban.json"),
            &secrets,
            Some(&ToolsetsConfig::default()),
            None,
        )
        .unwrap();

        for tooling in [&interactive, &cron] {
            assert_eq!(Arc::strong_count(&tooling.browser_sessions), 3);
            assert_eq!(Arc::strong_count(&tooling.dialog_registry), 3);
            assert_eq!(Arc::strong_count(&tooling.exec_approvals), 2);
        }
        assert!(!Arc::ptr_eq(
            &interactive.browser_sessions,
            &cron.browser_sessions
        ));
        assert!(!Arc::ptr_eq(
            &interactive.dialog_registry,
            &cron.dialog_registry
        ));
        assert!(!Arc::ptr_eq(
            &interactive.exec_approvals,
            &cron.exec_approvals
        ));
        for name in ["browser", "browser_dialog", "browser_exec"] {
            let interactive_tool = interactive.registry.get(name).unwrap();
            let cron_tool = cron.registry.get(name).unwrap();
            assert!(
                !Arc::ptr_eq(&interactive_tool, &cron_tool),
                "cron and interactive agents share the {name} tool"
            );
        }

        let workspace = std::fs::canonicalize(root.path()).unwrap();
        let request_for = |call_id: &str| {
            hermes_browser::exec_harness::ExecApprovalRequest::new(
                "test-session",
                workspace.clone(),
                "ab".repeat(32),
                "cd".repeat(32),
                call_id,
            )
        };
        let interactive_request = request_for("interactive-call");
        let _interactive_grant = interactive
            .exec_approvals
            .issue(interactive_request.clone())
            .unwrap();
        assert!(cron.exec_approvals.consume(&interactive_request).is_err());
        drop(
            interactive
                .exec_approvals
                .consume(&interactive_request)
                .unwrap(),
        );

        let cron_request = request_for("cron-call");
        let _cron_grant = cron.exec_approvals.issue(cron_request.clone()).unwrap();
        assert!(interactive.exec_approvals.consume(&cron_request).is_err());
        drop(cron.exec_approvals.consume(&cron_request).unwrap());
    }

    #[test]
    fn cron_run_session_ids_are_unique_prefixed_and_validated() {
        let first = super::cron_run_session_id("job-42").unwrap();
        let second = super::cron_run_session_id("job-42").unwrap();

        assert_ne!(first, second);
        for session_id in [&first, &second] {
            assert!(session_id.as_str().starts_with("cron-run-job-42-"));
            assert!(session_id.as_str().len() <= 128);
            assert!(super::validate_session_id(session_id.as_str()).is_ok());
        }
        assert!(super::cron_run_session_id(&"x".repeat(120)).is_err());
    }

    #[test]
    fn tui_history_loading_enforces_message_and_byte_limits() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("bounded-history");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("first"))
            .unwrap();
        store
            .append_message(&session.id, &Message::user("second"))
            .unwrap();

        let messages = super::load_tui_messages_bounded(&store, &session.id, 10, 4096).unwrap();
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].content, "first");
        assert_eq!(messages[1].content, "second");
        assert_eq!(super::MAX_TUI_HISTORY_BYTES, 32 * 1024 * 1024);

        for (message_limit, byte_limit) in [(1, 4096), (10, 1)] {
            let error =
                super::load_tui_messages_bounded(&store, &session.id, message_limit, byte_limit)
                    .unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error}");
            assert!(error.to_string().contains("interactive history limit"));
        }
    }

    #[test]
    fn tui_history_loading_rejects_single_message_exceeding_byte_limit() {
        let store = StateStore::open_in_memory().unwrap();
        let session = test_session_metadata("oversized-history");
        store.create_session(&session).unwrap();
        store
            .append_message(&session.id, &Message::user("x".repeat(256)))
            .unwrap();

        // The storage pager retains the first oversized row so cursor
        // pagination can advance; the TUI loader must still fail closed.
        let page = store
            .load_messages_page_bounded(&session.id, None, 0, 10, 64)
            .unwrap();
        assert_eq!(page.messages.len(), 1);
        assert!(!page.has_more);

        let error = super::load_tui_messages_bounded(&store, &session.id, 10, 64).unwrap_err();
        assert!(matches!(&error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("interactive history limit"));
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

        let state = super::attach_tui_i18n_catalog(
            test_tui_state(),
            &home,
            Some(&bundled),
            "fr",
            &SecretScope::in_memory(),
        );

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

        let state = super::attach_tui_i18n_catalog(
            test_tui_state(),
            &home,
            Some(&bundled),
            "fr",
            &SecretScope::in_memory(),
        );

        assert_eq!(state.translate("greeting", "fallback"), "Hello");
        assert_eq!(state.translate("missing", "fallback"), "fallback");
    }

    #[test]
    fn i18n_error_redaction_uses_profile_secret_scope() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("test-app-", "fixture-i18n-secret");
        secrets.set("I18N_TEST_TOKEN", secret).unwrap();
        let error = HermesError::Config(format!(
            "failed to parse locale containing {secret}\n\u{202e}"
        ));

        let redacted = super::redact_i18n_error(&error, &secrets);

        assert!(!redacted.contains(secret));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.chars().any(char::is_control));
        assert!(!redacted.chars().any(super::is_bidi_control));
    }

    #[test]
    fn mcp_diagnostics_redact_secrets_controls_bidi_and_cap_length() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("test-app-", "fixture-mcp-secret");
        secrets.set("MCP_TEST_TOKEN", secret).unwrap();
        let raw = format!("remote error {secret}\u{0007}\u{001b}\u{202e}\u{2066}tail");

        let sanitized = super::sanitize_mcp_diagnostic(&raw, &secrets);

        assert!(!sanitized.contains(secret));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(sanitized.contains("tail"));
        assert!(!sanitized.chars().any(char::is_control));
        assert!(!sanitized.chars().any(super::is_bidi_control));

        let capped = super::sanitize_mcp_diagnostic(&"x".repeat(400), &secrets);
        assert_eq!(capped.chars().count(), 300);
    }

    #[test]
    fn mcp_diagnostics_redact_secret_split_by_control_or_bidi_characters() {
        let mut secrets = SecretScope::in_memory();
        let secret = concat!("mcp-split-", "fixture-val");
        secrets.set("MCP_SPLIT_TOKEN", secret).unwrap();
        let (left, right) = secret.split_at(secret.len() / 2);

        for separator in ['\u{202E}', '\u{0007}'] {
            let raw = format!("remote error {left}{separator}{right} tail");
            let sanitized = super::sanitize_mcp_diagnostic(&raw, &secrets);

            assert!(
                !sanitized.contains(secret),
                "secret split by {separator:?} was reassembled: {sanitized}"
            );
            assert!(sanitized.contains("[REDACTED]"));
            assert!(sanitized.contains("tail"));
            assert!(!sanitized.chars().any(char::is_control));
            assert!(!sanitized.chars().any(super::is_bidi_control));
        }

        // The second redaction must run before the 300-character cap, so a
        // secret reassembled across that boundary is redacted, not truncated.
        let padding = "p".repeat(285);
        let across_cap = format!("{padding}{left}\u{0007}{right}");
        let sanitized = super::sanitize_mcp_diagnostic(&across_cap, &secrets);
        assert_eq!(sanitized, format!("{padding}[REDACTED]"));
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
    fn ambient_cimd_environment_cannot_activate_unconfigured_server() {
        let server = "ambient-cimd-server";
        let key = super::mcp_oauth_cimd_secret_key(server);
        let url = "https://client.example.com/oauth/client-metadata.json";

        if std::env::var_os(AMBIENT_CIMD_TEST_MARKER).is_some() {
            let root = tempdir().unwrap();
            let mut scope = SecretScope::load(&root.path().join(".env"), true).unwrap();
            // The ambient value is visible through the process-env fallback...
            assert_eq!(scope.get(&key).unwrap().as_str(), url);
            // ...but CIMD stays disabled because the server config has no `oauth`.
            assert_eq!(super::mcp_oauth_cimd_setting(&scope, server), None);

            scope.set(&key, url).unwrap();
            assert_eq!(
                super::mcp_oauth_cimd_setting(&scope, server).as_deref(),
                Some(url)
            );
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("app::tests::ambient_cimd_environment_cannot_activate_unconfigured_server")
            .arg("--exact")
            .arg("--nocapture")
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env(AMBIENT_CIMD_TEST_MARKER, "1")
            .env(key.as_str(), url)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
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
