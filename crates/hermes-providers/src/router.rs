//! Provider construction and auxiliary-model routing.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use hermes_core::config::{FallbackProviderConfig, validate_fallbacks};
use hermes_core::{AuxiliaryRouteConfig, HermesConfig, HermesError, HermesResult, SecretScope};
use tokio::sync::{mpsc, watch};
use zeroize::Zeroizing;

use crate::anthropic::AnthropicProvider;
use crate::catalog::{ModelCatalog, ProviderPreset, find_provider_preset};
use crate::failure::ProviderFailureClass;
use crate::openai::OpenAiCompatibleProvider;
use crate::pool::{CredentialPool, RetryConfig, is_retryable_status};
use crate::responses::OpenAiResponsesProvider;
use crate::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};

const STREAM_FORWARD_CAPACITY: usize = 64;

/// Default duration for which a provider is skipped after a transient failure.
pub const DEFAULT_FALLBACK_COOLDOWN: Duration = Duration::from_secs(60);

/// One provider and optional model override in a [`FallbackProvider`] chain.
pub struct FallbackEntry {
    provider: Arc<dyn LlmProvider>,
    model: Option<String>,
    cooldown: Option<Duration>,
}

impl FallbackEntry {
    /// Construct a fallback route, retaining the request model when `model` is `None`.
    pub fn new(provider: Arc<dyn LlmProvider>, model: Option<String>) -> Self {
        Self {
            provider,
            model,
            cooldown: None,
        }
    }

    /// Override the chain-wide cooldown for this fallback route.
    #[must_use]
    pub fn with_cooldown(mut self, cooldown: Duration) -> Self {
        self.cooldown = Some(cooldown);
        self
    }
}

/// Ordered provider chain that fails over after transient provider errors or missing models.
///
/// Retryable failures put the affected route into cooldown. Cooldown timestamps are
/// protected by a synchronous mutex that is always released before an await. If every
/// route is cooling down, the primary is attempted rather than skipping every candidate.
pub struct FallbackProvider {
    primary: Arc<dyn LlmProvider>,
    fallbacks: Vec<FallbackEntry>,
    cooldown: Duration,
    cooldowns: Mutex<Vec<Option<Instant>>>,
}

impl FallbackProvider {
    /// Construct a chain with the default 60-second cooldown.
    pub fn new(primary: Arc<dyn LlmProvider>, fallbacks: Vec<FallbackEntry>) -> Self {
        Self {
            primary,
            cooldowns: Mutex::new(vec![None; fallbacks.len().saturating_add(1)]),
            fallbacks,
            cooldown: DEFAULT_FALLBACK_COOLDOWN,
        }
    }

    /// Set the chain-wide cooldown used by the primary and routes without an override.
    #[must_use]
    pub fn with_cooldown(mut self, cooldown: Duration) -> Self {
        self.cooldown = cooldown;
        self
    }

    async fn complete_inner(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: Option<watch::Receiver<bool>>,
    ) -> HermesResult<ChatResponse> {
        let mut last_error = None;
        for index in self.attempt_order() {
            check_not_cancelled(cancel.as_ref(), "before fallback attempt")?;
            let (candidate, model) = self.candidate(index);
            let overridden = model.map(|model| {
                let mut request = req.clone();
                request.model.clone_from(model);
                request
            });
            let request = overridden.as_ref().unwrap_or(req);
            let forwarder = stream_tx
                .clone()
                .map(|outer_tx| StreamForwarder::start(outer_tx, cancel.clone()));
            let attempt_tx = forwarder.as_ref().map(|fwd| fwd.inner_tx.clone());
            let result = if let Some(cancel) = cancel.as_ref() {
                candidate
                    .complete_with_cancellation(request, attempt_tx, cancel.clone())
                    .await
            } else {
                candidate.complete(request, attempt_tx).await
            };
            let emitted = match forwarder {
                Some(fwd) => fwd.finish().await,
                None => false,
            };
            match result {
                Ok(response) => {
                    self.clear_failure(index);
                    return Ok(response);
                }
                Err(error) => {
                    check_not_cancelled(cancel.as_ref(), "during fallback attempt")?;
                    let missing_model = !emitted
                        && matches!(
                            ProviderFailureClass::from_agent_error(&error),
                            Some(ProviderFailureClass::ModelNotFound)
                        );
                    let retryable = is_retryable_failure(&error, emitted);
                    if retryable {
                        self.record_failure(index);
                    }
                    if (!retryable && !missing_model)
                        || emitted
                        || stream_tx.as_ref().is_some_and(mpsc::Sender::is_closed)
                    {
                        return Err(error);
                    }
                    last_error = Some(error);
                }
            }
        }
        match last_error {
            Some(error) => Err(error),
            None => Err(HermesError::Provider(
                "fallback provider chain made no completion attempt".to_owned(),
            )),
        }
    }

    fn candidate(&self, index: usize) -> (&Arc<dyn LlmProvider>, Option<&String>) {
        if index == 0 {
            (&self.primary, None)
        } else if let Some(entry) = self.fallbacks.get(index - 1) {
            (&entry.provider, entry.model.as_ref())
        } else {
            (&self.primary, None)
        }
    }

    fn attempt_order(&self) -> Vec<usize> {
        let now = Instant::now();
        let mut cooldowns = self.cooldowns();
        let mut candidates = Vec::with_capacity(cooldowns.len());
        for (index, failed_at) in cooldowns.iter_mut().enumerate() {
            let cooling_down = failed_at.is_some_and(|failed_at| {
                now.saturating_duration_since(failed_at) < self.candidate_cooldown(index)
            });
            if !cooling_down {
                *failed_at = None;
                candidates.push(index);
            }
        }
        if candidates.is_empty() {
            candidates.push(0);
        }
        candidates
    }

    fn candidate_cooldown(&self, index: usize) -> Duration {
        if index == 0 {
            self.cooldown
        } else {
            self.fallbacks
                .get(index - 1)
                .and_then(|entry| entry.cooldown)
                .unwrap_or(self.cooldown)
        }
    }

    fn record_failure(&self, index: usize) {
        if let Some(failed_at) = self.cooldowns().get_mut(index) {
            *failed_at = Some(Instant::now());
        }
    }

    fn clear_failure(&self, index: usize) {
        if let Some(failed_at) = self.cooldowns().get_mut(index) {
            *failed_at = None;
        }
    }

    fn cooldowns(&self) -> MutexGuard<'_, Vec<Option<Instant>>> {
        match self.cooldowns.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

struct StreamForwarder {
    inner_tx: ChunkSender,
    emitted: Arc<AtomicBool>,
    task: tokio::task::JoinHandle<()>,
}

impl StreamForwarder {
    fn start(outer_tx: ChunkSender, mut cancel: Option<watch::Receiver<bool>>) -> Self {
        let (inner_tx, mut inner_rx) = mpsc::channel(STREAM_FORWARD_CAPACITY);
        let emitted = Arc::new(AtomicBool::new(false));
        let emitted_flag = Arc::clone(&emitted);
        let task = tokio::spawn(async move {
            while let Some(chunk) = inner_rx.recv().await {
                let sent = if let Some(rx) = cancel.as_mut() {
                    tokio::select! {
                        biased;
                        Ok(_) = rx.wait_for(|cancelled| *cancelled) => false,
                        result = outer_tx.send(chunk) => result.is_ok(),
                    }
                } else {
                    outer_tx.send(chunk).await.is_ok()
                };
                if sent {
                    emitted_flag.store(true, Ordering::Release);
                } else {
                    break;
                }
            }
        });
        Self {
            inner_tx,
            emitted,
            task,
        }
    }

    async fn finish(self) -> bool {
        drop(self.inner_tx);
        let _ = self.task.await;
        self.emitted.load(Ordering::Acquire)
    }
}

fn check_not_cancelled(cancel: Option<&watch::Receiver<bool>>, stage: &str) -> HermesResult<()> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(HermesError::Cancelled(format!(
            "provider turn cancelled {stage}"
        )))
    } else {
        Ok(())
    }
}

fn is_retryable_failure(error: &HermesError, emitted: bool) -> bool {
    match error {
        HermesError::Timeout(_) => true,
        HermesError::Provider(message) => {
            if let Some(status) = provider_http_status(message) {
                if status != 425
                    && ProviderFailureClass::from_agent_error(error).is_some_and(|class| {
                        matches!(
                            class,
                            ProviderFailureClass::Billing
                                | ProviderFailureClass::Auth
                                | ProviderFailureClass::AuthPermanent
                                | ProviderFailureClass::ContentPolicy
                                | ProviderFailureClass::ContextOverflow
                                | ProviderFailureClass::Format
                        )
                    })
                {
                    return false;
                }
                return is_retryable_status(status);
            }
            let lower = message.trim().to_ascii_lowercase();
            if lower.contains("response body read failed:") {
                return !emitted;
            }
            lower == "all credentials for this endpoint are cooling down after rate limiting"
                || lower.contains("request failed:")
                || lower.contains("stream failed:")
                || lower.starts_with("timeout:")
                || lower.starts_with("operation timed out:")
                || lower.contains("dns lookup")
        }
        _ => false,
    }
}

fn provider_http_status(message: &str) -> Option<u16> {
    let rest = message
        .trim()
        .strip_prefix("HTTP ")
        .or_else(|| message.trim().strip_prefix("http "))?;
    rest.split([':', ' ']).next()?.trim().parse().ok()
}

#[async_trait::async_trait]
impl LlmProvider for FallbackProvider {
    fn name(&self) -> &str {
        self.primary.name()
    }

    async fn complete(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
    ) -> HermesResult<ChatResponse> {
        self.complete_inner(req, stream_tx, None).await
    }

    async fn complete_with_cancellation(
        &self,
        req: &ChatRequest,
        stream_tx: Option<ChunkSender>,
        cancel: watch::Receiver<bool>,
    ) -> HermesResult<ChatResponse> {
        self.complete_inner(req, stream_tx, Some(cancel)).await
    }
}

/// Privacy-safe logical route identity used by turn attempt accounting.
///
/// Only the configured provider and model labels participate. Credentials,
/// response text, and endpoint URLs never form part of this identity.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProviderRoute {
    provider: String,
    model: String,
}

impl ProviderRoute {
    /// Construct one logical provider/model route.
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            model: model.into(),
        }
    }

    /// Return the provider label.
    #[must_use]
    pub fn provider(&self) -> &str {
        &self.provider
    }

    /// Return the model label.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }
}

/// Side tasks that may use a smaller or otherwise specialised model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuxiliaryTask {
    /// Compress old conversation history.
    Compression,
    /// Generate a concise session title.
    TitleGeneration,
    /// Interpret image input.
    Vision,
    /// Interpret video input.
    Video,
    /// Extract readable information from web content.
    WebExtract,
}

impl AuxiliaryTask {
    /// Configuration key for this task's route override.
    pub const fn config_key(self) -> &'static str {
        match self {
            Self::Compression => "compression",
            Self::TitleGeneration => "title",
            Self::Vision => "vision",
            Self::Video => "video",
            Self::WebExtract => "web_extract",
        }
    }
}

/// Owns the primary provider and resolves per-task provider/model overrides.
pub struct ProviderRouter {
    primary: Arc<dyn LlmProvider>,
    catalog: ModelCatalog,
    provider: String,
    base_url: String,
    api_mode: String,
    model: String,
    compression_model: Option<String>,
    auxiliary: BTreeMap<String, AuxiliaryRouteConfig>,
    secrets: SecretScope,
    allow_private: bool,
}

impl ProviderRouter {
    /// Build a provider router from validated Hermes configuration and scoped secrets.
    pub fn from_config(
        cfg: &HermesConfig,
        secrets: &SecretScope,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let provider = canonical_provider_name(&cfg.provider);
        let model = if cfg.model.trim().is_empty() {
            return Err(HermesError::Config(
                "model must not be empty when constructing providers".to_owned(),
            ));
        } else {
            cfg.model.trim().to_owned()
        };
        validate_fallbacks(&cfg.fallbacks)?;
        let base_url = configured_base_url(cfg.base_url.as_deref(), default_base_url(&provider));
        let primary = build_provider(
            &provider,
            cfg.base_url.as_deref(),
            None,
            &cfg.api_mode,
            secrets,
            allow_private,
        )?;
        let primary = build_fallback_chain(
            primary,
            &cfg.fallbacks,
            &cfg.api_mode,
            secrets,
            allow_private,
        )?;

        Ok(Self {
            primary,
            catalog: ModelCatalog::default(),
            provider,
            base_url,
            api_mode: cfg.api_mode.clone(),
            model,
            compression_model: cfg.compression.model.clone(),
            auxiliary: cfg.auxiliary.clone(),
            secrets: secrets.clone(),
            allow_private,
        })
    }

    /// Return the shared primary provider or configured fallback chain.
    pub fn primary(&self) -> Arc<dyn LlmProvider> {
        Arc::clone(&self.primary)
    }

    /// Return the static model and pricing catalog.
    pub fn catalog(&self) -> &ModelCatalog {
        &self.catalog
    }

    /// Return the primary logical provider/model route.
    pub fn primary_route(&self) -> ProviderRoute {
        ProviderRoute::new(self.provider.clone(), self.model.clone())
    }

    /// The configured route override for an auxiliary task.
    ///
    /// Video understanding falls back to the vision route when no dedicated
    /// video route is configured, mirroring upstream `tools/vision_tools.py`
    /// resolving `("video", "vision")` in that order.
    fn auxiliary_route(&self, task: AuxiliaryTask) -> Option<&AuxiliaryRouteConfig> {
        let route = self.auxiliary.get(task.config_key());
        if task == AuxiliaryTask::Video {
            return route.or_else(|| self.auxiliary.get(AuxiliaryTask::Vision.config_key()));
        }
        route
    }

    /// Resolve a side task to `(provider, model)`, applying explicit overrides first.
    pub fn resolve_auxiliary(&self, task: AuxiliaryTask) -> (String, String) {
        let route = self.auxiliary_route(task);
        let provider = route
            .and_then(|route| route.provider.clone())
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| self.provider.clone());
        let model = route
            .and_then(|route| route.model.clone())
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                if task == AuxiliaryTask::Compression {
                    self.compression_model.clone()
                } else {
                    None
                }
            })
            .unwrap_or_else(|| self.model.clone());
        (canonical_provider_name(&provider), model)
    }

    /// Build the provider and model for an auxiliary task.
    ///
    /// Routes on the primary provider reuse its transport (including its fallback chain)
    /// unless a distinct `base_url` is configured. A different provider or distinct
    /// `base_url` is constructed with the same SSRF and credential helpers as the primary;
    /// a same-provider route that changes origin never inherits the primary secret.
    pub fn build_auxiliary_provider(
        &self,
        task: AuxiliaryTask,
    ) -> HermesResult<(Arc<dyn LlmProvider>, String)> {
        let (provider, model) = self.resolve_auxiliary(task);
        let normalized = canonical_provider_name(&provider);
        let route_base_url = normalized_optional_str(
            self.auxiliary_route(task)
                .and_then(|route| route.base_url.as_deref()),
        );
        if normalized == self.provider
            && route_base_url
                .is_none_or(|route_base_url| same_base_url(route_base_url, &self.base_url))
        {
            return Ok((self.primary(), model));
        }
        let secondary_mode = effective_secondary_api_mode(&normalized, &self.api_mode);
        // A route that keeps the primary provider but points at a different
        // origin must not inherit the primary provider's default secret.
        let secrets = auxiliary_route_secrets(
            &normalized,
            &self.provider,
            &self.base_url,
            route_base_url,
            &self.secrets,
        );
        let provider = build_provider(
            &normalized,
            route_base_url,
            None,
            secondary_mode,
            &secrets,
            self.allow_private,
        )?;
        Ok((provider, model))
    }
}

fn build_fallback_chain(
    primary: Arc<dyn LlmProvider>,
    fallbacks: &[FallbackProviderConfig],
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    if fallbacks.is_empty() {
        return Ok(primary);
    }
    let entries = fallbacks
        .iter()
        .enumerate()
        .map(|(index, fallback)| {
            let provider_name = fallback.provider.trim().to_ascii_lowercase();
            let default_credential = match provider_name.as_str() {
                "anthropic" => Some("ANTHROPIC_API_KEY"),
                "openai" => Some("OPENAI_API_KEY"),
                "openrouter" => Some("OPENROUTER_API_KEY"),
                "nous" => Some("NOUS_API_KEY"),
                _ => None,
            };
            if let Some(credential_name) = fallback.api_key_env.as_deref().or(default_credential)
                && credential_pool(secrets, credential_name).is_empty()
            {
                return Err(HermesError::Config(format!(
                    "fallback index {index} provider '{provider_name}' requires secret '{credential_name}' to be configured"
                )));
            }
            let fallback_secrets = fallback_route_secrets(
                &provider_name,
                fallback.base_url.as_deref(),
                fallback.api_key_env.as_deref(),
                secrets,
            );
            let secondary_mode = effective_secondary_api_mode(&fallback.provider, api_mode);
            let provider = build_provider(
                &fallback.provider,
                fallback.base_url.as_deref(),
                fallback.api_key_env.as_deref(),
                secondary_mode,
                &fallback_secrets,
                allow_private,
            )?;
            let model = fallback
                .model
                .as_ref()
                .map(|model| model.trim().to_owned())
                .filter(|model| !model.is_empty());
            let cooldown = Duration::from_secs(fallback.cooldown_secs);
            Ok(FallbackEntry::new(provider, model).with_cooldown(cooldown))
        })
        .collect::<HermesResult<Vec<_>>>()?;
    Ok(Arc::new(FallbackProvider::new(primary, entries)))
}

fn build_provider(
    provider: &str,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    let provider = provider.trim().to_ascii_lowercase();
    validate_api_mode(&provider, api_mode)?;
    let retry = RetryConfig::default();
    match provider.as_str() {
        "anthropic" => {
            let base_url = configured_base_url(base_url, default_base_url("anthropic"));
            let credential_name = api_key_env.unwrap_or("ANTHROPIC_API_KEY");
            let mut transport = AnthropicProvider::new(
                &base_url,
                allow_private,
                credential_pool(secrets, credential_name),
                retry,
            )?;
            if let Some(reload) =
                resolve_file_credential_reload("anthropic", credential_name, secrets, |env_key| {
                    std::env::var_os(env_key)
                })?
            {
                transport = transport.with_credential_reload(Arc::new(reload));
            }
            Ok(Arc::new(transport))
        }
        "openai" | "openrouter" | "nous" | "compatible" | "local" => {
            let default_credential = match provider.as_str() {
                "openai" => "OPENAI_API_KEY",
                "openrouter" => "OPENROUTER_API_KEY",
                "nous" => "NOUS_API_KEY",
                "local" => "LOCAL_API_KEY",
                _ => "COMPATIBLE_API_KEY",
            };
            let requested_base_url = base_url;
            let base_url = configured_base_url(requested_base_url, default_base_url(&provider));
            if base_url.is_empty() {
                return Err(HermesError::Config(
                    "base_url is required for the compatible provider".to_owned(),
                ));
            }
            let credential_name = api_key_env.unwrap_or(default_credential);
            let credential_pool = credential_pool(secrets, credential_name);
            let reload =
                resolve_file_credential_reload(&provider, credential_name, secrets, |env_key| {
                    std::env::var_os(env_key)
                })?;
            let implicit_private = if provider == "local" {
                ImplicitPrivatePolicy::LoopbackOrTls
            } else {
                ImplicitPrivatePolicy::Disabled
            };
            let allow_private = allow_implicit_private_endpoint(
                allow_private,
                implicit_private,
                requested_base_url,
                &base_url,
            );
            if api_mode == "responses" {
                let mut transport = OpenAiResponsesProvider::new(
                    provider.clone(),
                    &base_url,
                    allow_private,
                    credential_pool,
                    retry,
                )?;
                if let Some(reload) = reload {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                Ok(Arc::new(transport))
            } else {
                let mut transport = OpenAiCompatibleProvider::new(
                    provider.clone(),
                    &base_url,
                    allow_private,
                    credential_pool,
                    retry,
                )?;
                if let Some(reload) = reload {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                Ok(Arc::new(transport))
            }
        }
        other => {
            let Some(preset) = find_provider_preset(other) else {
                return Err(HermesError::Config(format!(
                    "unsupported LLM provider '{other}'"
                )));
            };
            build_preset_provider(
                preset,
                base_url,
                api_key_env,
                api_mode,
                secrets,
                allow_private,
            )
        }
    }
}

/// Build an OpenAI-compatible transport for a catalog provider preset.
///
/// The preset contributes its default base URL, its own scoped secret key, and
/// its private-endpoint policy. A user-supplied `base_url` still passes through
/// the same SSRF, HTTPS, and plaintext-HTTP validation as every other provider:
/// remote presets never automatically allow private or plaintext endpoints,
/// and credentials are resolved exclusively from the configured explicit key
/// or the preset's own `api_key_env` (never another provider's key such as
/// `OPENAI_API_KEY`). Presets that require an API key fail closed at
/// construction when no credential is available.
fn build_preset_provider(
    preset: &ProviderPreset,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    api_mode: &str,
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    let credential_name = api_key_env.unwrap_or(preset.api_key_env);
    let reload = resolve_file_credential_reload(preset.id, credential_name, secrets, |env_key| {
        std::env::var_os(env_key)
    })?;
    build_preset_provider_with_reload(
        preset,
        base_url,
        credential_name,
        api_mode,
        credential_pool(secrets, credential_name),
        reload,
        allow_private,
    )
}

fn build_preset_provider_with_reload(
    preset: &ProviderPreset,
    base_url: Option<&str>,
    credential_name: &str,
    api_mode: &str,
    credential_pool: CredentialPool,
    reload: Option<crate::credential_reload::FileCredentialReload>,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    let retry = RetryConfig::default();
    let requested_base_url = base_url;
    let base_url = configured_base_url(requested_base_url, preset.default_base_url);
    if preset.requires_api_key && credential_pool.is_empty() {
        return Err(HermesError::Config(format!(
            "provider '{}' requires secret '{credential_name}' to be configured",
            preset.id
        )));
    }
    // A loopback-default preset only inherits private-endpoint access while it
    // still targets a loopback host; a custom remote override, including TLS,
    // never widens the SSRF policy without an explicit caller opt-in.
    let implicit_private = if preset.allow_private_default {
        ImplicitPrivatePolicy::LoopbackOnly
    } else {
        ImplicitPrivatePolicy::Disabled
    };
    let allow_private = allow_implicit_private_endpoint(
        allow_private,
        implicit_private,
        requested_base_url,
        &base_url,
    );
    if api_mode == "responses" {
        let mut transport = OpenAiResponsesProvider::new(
            preset.id,
            &base_url,
            allow_private,
            credential_pool,
            retry,
        )?;
        if let Some(reload) = reload {
            transport = transport.with_credential_reload(Arc::new(reload));
        }
        Ok(Arc::new(transport))
    } else {
        let mut transport = OpenAiCompatibleProvider::new(
            preset.id,
            &base_url,
            allow_private,
            credential_pool,
            retry,
        )?;
        if let Some(reload) = reload {
            transport = transport.with_credential_reload(Arc::new(reload));
        }
        Ok(Arc::new(transport))
    }
}

fn effective_secondary_api_mode<'a>(target_provider: &str, primary_api_mode: &'a str) -> &'a str {
    let target = target_provider.trim().to_ascii_lowercase();
    match target.as_str() {
        "anthropic" if matches!(primary_api_mode, "responses" | "chat_completions") => {
            "anthropic_messages"
        }
        "openai" | "openrouter" | "nous" | "compatible" | "local"
            if primary_api_mode == "anthropic_messages" =>
        {
            "chat_completions"
        }
        // Catalog presets are OpenAI-compatible transports like the built-ins above.
        other => {
            if primary_api_mode == "anthropic_messages" && find_provider_preset(other).is_some() {
                "chat_completions"
            } else {
                primary_api_mode
            }
        }
    }
}

fn validate_api_mode(provider: &str, api_mode: &str) -> HermesResult<()> {
    let supported = match provider {
        "anthropic" => matches!(api_mode, "chat_completions" | "anthropic_messages"),
        "openai" | "openrouter" | "nous" | "compatible" | "local" => {
            matches!(api_mode, "chat_completions" | "responses")
        }
        other => {
            if find_provider_preset(other).is_some() {
                matches!(api_mode, "chat_completions" | "responses")
            } else {
                return Ok(());
            }
        }
    };
    if supported {
        Ok(())
    } else {
        Err(HermesError::Config(format!(
            "provider '{provider}' does not support api_mode '{api_mode}'"
        )))
    }
}

pub(crate) fn resolve_file_credential_reload<F>(
    _provider: &str,
    credential_name: &str,
    secrets: &SecretScope,
    lookup: F,
) -> HermesResult<Option<crate::credential_reload::FileCredentialReload>>
where
    F: Fn(&str) -> Option<std::ffi::OsString>,
{
    if !secrets.allows_process_env_fallback() {
        return Ok(None);
    }
    if let Some(reload) =
        crate::credential_reload::FileCredentialReload::from_env_lookup(credential_name, &lookup)?
    {
        return Ok(Some(reload));
    }
    Ok(None)
}

fn canonical_provider_name(provider: &str) -> String {
    let normalized = provider.trim().to_ascii_lowercase();
    find_provider_preset(&normalized).map_or(normalized, |preset| preset.id.to_owned())
}

fn default_base_url(provider: &str) -> &'static str {
    match provider {
        "anthropic" => "https://api.anthropic.com/v1",
        "openai" => "https://api.openai.com/v1",
        "openrouter" => "https://openrouter.ai/api/v1",
        "nous" => "https://inference-api.nousresearch.com/v1",
        "local" => "http://127.0.0.1:11434/v1",
        other => find_provider_preset(other).map_or("", |preset| preset.default_base_url),
    }
}

fn normalized_optional_str(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

fn configured_base_url(configured: Option<&str>, default: &str) -> String {
    normalized_optional_str(configured)
        .unwrap_or(default)
        .to_owned()
}

/// Resolve the secret scope used to construct an auxiliary route.
///
/// A cross-provider route may reuse caller-scoped secrets only for the target
/// provider's official origin (no override, or an override sharing the default
/// base URL's origin). A same-provider route keeps the primary secret only on
/// the primary origin. Every other route gets a fresh isolated in-memory scope
/// that inherits neither caller secrets nor process-environment fallback.
fn auxiliary_route_secrets(
    route_provider: &str,
    primary_provider: &str,
    primary_base_url: &str,
    route_base_url: Option<&str>,
    primary_secrets: &SecretScope,
) -> SecretScope {
    let reuses_scoped_secrets = if route_provider == primary_provider {
        match route_base_url {
            Some(route_base_url) => shares_origin(primary_base_url, route_base_url),
            None => true,
        }
    } else {
        match route_base_url {
            None => true,
            Some(route_base_url) => {
                let target_default = default_base_url(route_provider);
                !target_default.is_empty() && shares_origin(target_default, route_base_url)
            }
        }
    };
    if reuses_scoped_secrets {
        primary_secrets.clone()
    } else {
        SecretScope::in_memory()
    }
}

/// Resolve the secret scope used to construct a fallback route.
///
/// An explicit `api_key_env` opts into credential forwarding. Without one, a
/// custom `base_url` inherits scoped secrets only on the provider's default
/// origin; foreign origins receive an isolated scope so default provider keys
/// are never forwarded to a third-party endpoint.
fn fallback_route_secrets(
    provider_name: &str,
    base_url: Option<&str>,
    api_key_env: Option<&str>,
    primary_secrets: &SecretScope,
) -> SecretScope {
    let reuses_scoped_secrets = api_key_env.is_some()
        || match normalized_optional_str(base_url) {
            None => true,
            Some(base_url) => {
                let default_url = default_base_url(provider_name);
                !default_url.is_empty() && shares_origin(default_url, base_url)
            }
        };
    if reuses_scoped_secrets {
        primary_secrets.clone()
    } else {
        SecretScope::in_memory()
    }
}

/// Returns whether two base URLs normalize to the same endpoint.
///
/// Parsing through [`url::Url`] ignores scheme and host casing and default
/// ports; trailing path slashes are also ignored. Query strings, fragments, and
/// userinfo must match exactly so unvalidated overrides never compare equal to
/// a validated primary base URL.
fn same_base_url(left: &str, right: &str) -> bool {
    let (Ok(left), Ok(right)) = (url::Url::parse(left.trim()), url::Url::parse(right.trim()))
    else {
        return false;
    };
    left.scheme() == right.scheme()
        && left.host_str() == right.host_str()
        && left.port_or_known_default() == right.port_or_known_default()
        && left.username() == right.username()
        && left.password() == right.password()
        && left.path().trim_end_matches('/') == right.path().trim_end_matches('/')
        && left.query() == right.query()
        && left.fragment() == right.fragment()
}

/// Returns whether two absolute URLs share scheme, host, and effective port.
fn shares_origin(left: &str, right: &str) -> bool {
    match (url::Url::parse(left), url::Url::parse(right)) {
        (Ok(left), Ok(right)) => {
            left.scheme() == right.scheme()
                && left.host_str() == right.host_str()
                && left.port_or_known_default() == right.port_or_known_default()
        }
        _ => false,
    }
}

/// Policy for private endpoints that are implicitly trusted by a provider.
#[derive(Clone, Copy)]
enum ImplicitPrivatePolicy {
    /// Require an explicit caller opt-in for every private endpoint.
    Disabled,
    /// Trust only the built-in loopback default or a strictly loopback override.
    LoopbackOnly,
    /// Also trust TLS endpoints addressed by a DNS hostname.
    LoopbackOrTls,
}

/// Resolve whether a provider implicitly allows private endpoints.
///
/// A caller opt-in always wins. Otherwise the provider's policy decides whether
/// its built-in loopback default, a strictly loopback override, or (for the
/// local provider only) a TLS endpoint addressed by DNS hostname inherits
/// private access. Cloud metadata destinations remain blocked by the base-URL
/// validator even when this returns `true`.
fn allow_implicit_private_endpoint(
    caller_allow_private: bool,
    implicit_policy: ImplicitPrivatePolicy,
    configured_base_url: Option<&str>,
    effective_base_url: &str,
) -> bool {
    if caller_allow_private {
        return true;
    }
    match implicit_policy {
        ImplicitPrivatePolicy::Disabled => false,
        ImplicitPrivatePolicy::LoopbackOnly => {
            configured_base_url.is_none() || is_loopback_base_url(effective_base_url)
        }
        ImplicitPrivatePolicy::LoopbackOrTls => {
            configured_base_url.is_none()
                || is_loopback_base_url(effective_base_url)
                || is_https_domain_base_url(effective_base_url)
        }
    }
}

/// Returns whether `raw` parses as a URL with a strictly loopback host.
fn is_loopback_base_url(raw: &str) -> bool {
    url::Url::parse(raw).is_ok_and(|parsed| crate::is_loopback_url(&parsed))
}

/// Returns whether `raw` parses as a TLS (`https://`) URL addressed by DNS name.
///
/// Raw IPv4/IPv6 literals are excluded so a non-loopback private address cannot
/// gain implicit private-endpoint access merely by switching to HTTPS.
fn is_https_domain_base_url(raw: &str) -> bool {
    url::Url::parse(raw).is_ok_and(|parsed| {
        parsed.scheme() == "https" && matches!(parsed.host(), Some(url::Host::Domain(_)))
    })
}

fn credential_pool(secrets: &SecretScope, primary_name: &str) -> CredentialPool {
    let mut credentials: Vec<Zeroizing<String>> = Vec::new();
    if let Some(secret) = secrets.get(primary_name) {
        credentials.push(secret);
    }
    for index in 2..=32 {
        let key = format!("{primary_name}_{index}");
        if let Some(secret) = secrets.get(&key) {
            credentials.push(secret);
        }
    }
    CredentialPool::new(credentials)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;

    use hermes_core::{Message, TokenUsage};

    use super::*;

    const AUXILIARY_CHAT_COMPLETION_BODY: &str = concat!(
        "{\"model\":\"gpt-4o-mini\",\"choices\":[",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
        "\"finish_reason\":\"stop\"}]}"
    );

    struct ScriptedProvider {
        name: String,
        outcomes: Mutex<VecDeque<HermesResult<ChatResponse>>>,
        requests: Mutex<Vec<ChatRequest>>,
    }

    impl ScriptedProvider {
        fn new(name: &str, outcomes: Vec<HermesResult<ChatResponse>>) -> Self {
            Self {
                name: name.to_owned(),
                outcomes: Mutex::new(outcomes.into()),
                requests: Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> usize {
            self.requests.lock().unwrap().len()
        }

        fn models(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|request| request.model.clone())
                .collect()
        }
    }

    #[async_trait::async_trait]
    impl LlmProvider for ScriptedProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn complete(
            &self,
            req: &ChatRequest,
            _stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            self.requests.lock().unwrap().push(req.clone());
            self.outcomes
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| {
                    Err(HermesError::Protocol(
                        "scripted provider ran out of outcomes".to_owned(),
                    ))
                })
        }
    }

    fn response(text: &str) -> ChatResponse {
        ChatResponse {
            message: Message::assistant(text, None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "scripted-model".to_owned(),
        }
    }

    fn request() -> ChatRequest {
        ChatRequest {
            model: "primary-model".to_owned(),
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: Some(16),
            temperature: None,
            stream: false,
            reasoning_effort: None,
            thinking_budget: None,
            tool_choice: None,
        }
    }

    #[tokio::test]
    async fn fallback_switches_on_retryable_failure_and_respects_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider("HTTP 429: limited".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("first")), Ok(response("second"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(
                fallback.clone(),
                Some("fallback-model".to_owned()),
            )],
        );

        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "first"
        );
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "second"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 2);
        assert_eq!(fallback.models(), vec!["fallback-model".to_owned(); 2]);
    }

    #[tokio::test]
    async fn missing_model_failure_uses_fallback_without_transient_cooldown() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider(
                "HTTP 400: model 'Big-33B-Q4_K_M' not found".to_owned(),
            ))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("recovered"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "recovered"
        );
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert!(chain.cooldowns()[0].is_none());
    }

    #[tokio::test]
    async fn generic_http_404_does_not_try_fallbacks() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Provider("HTTP 404: not found".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new("fallback", Vec::new()));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        let error = chain.complete(&request(), None).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn protocol_errors_do_not_try_fallbacks() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Err(HermesError::Protocol("invalid response".to_owned()))],
        ));
        let fallback = Arc::new(ScriptedProvider::new("fallback", Vec::new()));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        let error = chain.complete(&request(), None).await.unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)));
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn all_candidates_cooling_down_retries_primary() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![
                Err(HermesError::Provider("HTTP 503: unavailable".to_owned())),
                Ok(response("recovered")),
            ],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Err(HermesError::Provider(
                "HTTP 503: unavailable".to_owned(),
            ))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );

        assert!(chain.complete(&request(), None).await.is_err());
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert_eq!(
            chain
                .complete(&request(), None)
                .await
                .unwrap()
                .message
                .content,
            "recovered"
        );
        assert_eq!(primary.calls(), 2);
        assert_eq!(fallback.calls(), 1);
        assert!(chain.cooldowns()[0].is_none());
    }

    #[test]
    fn auxiliary_builder_reuses_primary_and_builds_secondary_routes() {
        let cfg = HermesConfig::default();
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert!(Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(model, cfg.model);

        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("small-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(provider.name(), "openrouter");
        assert_eq!(model, "small-model");
        assert!(!Arc::ptr_eq(&provider, &router.primary()));
    }

    #[test]
    fn video_auxiliary_prefers_video_route_then_vision_then_primary() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("vision-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );
        // With no dedicated video route, video understanding borrows vision.
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );

        cfg.auxiliary.insert(
            "video".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openrouter".to_owned()),
                model: Some("video-model".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            ("openrouter".to_owned(), "video-model".to_owned())
        );
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Vision),
            ("openrouter".to_owned(), "vision-model".to_owned())
        );
        // A dedicated video route builds its own transport and keeps its model.
        let (provider, model) = router
            .build_auxiliary_provider(AuxiliaryTask::Video)
            .unwrap();
        assert!(!Arc::ptr_eq(&provider, &router.primary()));
        assert_eq!(provider.name(), "openrouter");
        assert_eq!(model, "video-model");

        // Without any video or vision route, video falls back to the primary.
        let cfg = HermesConfig::default();
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Video),
            (cfg.provider.clone(), cfg.model.clone())
        );
    }

    #[test]
    fn keyless_builtin_first_fallback_fails_before_keyed_second() {
        for (provider, credential_name, configured_name) in [
            ("anthropic", "ANTHROPIC_API_KEY", None),
            ("openai", "OPENAI_API_KEY", None),
            ("openrouter", "OPENROUTER_API_KEY", None),
            ("nous", "NOUS_API_KEY", None),
            (
                "openai",
                "CUSTOM_FIRST_API_KEY",
                Some("CUSTOM_FIRST_API_KEY"),
            ),
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets
                .set("USABLE_SECOND_API_KEY", "second-credential")
                .unwrap();
            let cfg = HermesConfig {
                fallbacks: vec![
                    FallbackProviderConfig {
                        provider: provider.to_owned(),
                        api_key_env: configured_name.map(str::to_owned),
                        ..FallbackProviderConfig::default()
                    },
                    FallbackProviderConfig {
                        provider: "nous".to_owned(),
                        api_key_env: Some("USABLE_SECOND_API_KEY".to_owned()),
                        ..FallbackProviderConfig::default()
                    },
                ],
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &secrets, false)
                .err()
                .expect("keyless first fallback must fail closed");
            assert!(matches!(error, HermesError::Config(_)), "{error}");
            assert!(
                error.to_string().contains("fallback index 0"),
                "{provider}: {error}"
            );
            assert!(
                error.to_string().contains(credential_name),
                "{provider}: {error}"
            );
        }
    }

    #[test]
    fn keyed_builtin_fallbacks_construct_cleanly() {
        for (provider, credential_name) in [
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
            ("openrouter", "OPENROUTER_API_KEY"),
            ("nous", "NOUS_API_KEY"),
        ] {
            let mut secrets = SecretScope::in_memory();
            secrets.set(credential_name, "fallback-credential").unwrap();
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false)
                .expect("keyed fallback must construct");
            assert_eq!(router.primary().name(), "openai");
        }
    }

    #[test]
    fn keyless_local_compatible_and_optional_key_preset_fallbacks_construct() {
        for (provider, base_url) in [
            ("local", None),
            ("compatible", Some("https://compatible.example/v1")),
            ("lm-studio", None),
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    base_url: base_url.map(str::to_owned),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            assert!(
                ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).is_ok(),
                "keyless route '{provider}' must construct"
            );
        }
    }

    #[test]
    fn preset_empty_pool_fails_closed_with_configured_reload() {
        let preset = find_provider_preset("groq").unwrap();
        let reload = crate::credential_reload::FileCredentialReload::new(
            "unused-credential-file",
            preset.api_key_env,
        )
        .unwrap();
        let error = build_preset_provider_with_reload(
            preset,
            None,
            preset.api_key_env,
            "chat_completions",
            CredentialPool::new(Vec::new()),
            Some(reload),
            false,
        )
        .err()
        .expect("reload source must not excuse an empty pool");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains(preset.api_key_env), "{error}");
    }

    #[test]
    fn local_provider_rejects_private_overrides_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        for base_url in [
            "http://169.254.169.254/latest/meta-data/",
            "https://169.254.169.254/v1",
            "http://10.0.0.10:8080/v1",
        ] {
            let error = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("private local override must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        for base_url in [
            None,
            Some("http://127.0.0.1:11434/v1"),
            Some("http://localhost:11434/v1"),
            Some("http://[::1]:11434/v1"),
            Some("https://llm-router.inference.svc.cluster.local:443/v1"),
        ] {
            let provider =
                build_provider("local", base_url, None, "chat_completions", &secrets, false)
                    .expect("loopback or TLS local endpoint must construct");
            assert_eq!(provider.name(), "local");
        }

        let private = build_provider(
            "local",
            Some("http://10.0.0.10:8080/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit opt-in must allow private local endpoints");
        assert_eq!(private.name(), "local");
    }

    #[test]
    fn loopback_preset_rejects_private_overrides_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        let preset = find_provider_preset("lm-studio").expect("loopback preset must be catalogued");
        for base_url in [
            "http://169.254.169.254/v1",
            "https://169.254.169.254/v1",
            "http://10.0.0.10:1234/v1",
            "https://10.0.0.10:1234/v1",
        ] {
            let error = build_preset_provider(
                preset,
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("private preset override must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        for base_url in [None, Some("http://127.0.0.1:1234/v1")] {
            let provider =
                build_preset_provider(preset, base_url, None, "chat_completions", &secrets, false)
                    .expect("loopback preset endpoint must construct");
            assert_eq!(provider.name(), "lmstudio");
        }

        let private = build_preset_provider(
            preset,
            Some("http://10.0.0.10:1234/v1"),
            None,
            "chat_completions",
            &secrets,
            true,
        )
        .expect("explicit opt-in must allow private preset endpoints");
        assert_eq!(private.name(), "lmstudio");
    }

    type StreamStep = (Vec<crate::types::StreamChunk>, HermesResult<ChatResponse>);

    struct EmittingProvider {
        name: String,
        steps: Mutex<VecDeque<StreamStep>>,
        calls: Mutex<usize>,
    }

    impl EmittingProvider {
        fn new(name: &str, steps: Vec<StreamStep>) -> Self {
            Self {
                name: name.to_owned(),
                steps: Mutex::new(steps.into()),
                calls: Mutex::new(0),
            }
        }

        fn calls(&self) -> usize {
            *self.calls.lock().unwrap()
        }
    }

    #[async_trait::async_trait]
    impl LlmProvider for EmittingProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn complete(
            &self,
            _req: &ChatRequest,
            stream_tx: Option<ChunkSender>,
        ) -> HermesResult<ChatResponse> {
            *self.calls.lock().unwrap() += 1;
            let (chunks, outcome) = self.steps.lock().unwrap().pop_front().unwrap_or_else(|| {
                (
                    Vec::new(),
                    Err(HermesError::Protocol(
                        "emitting provider ran out of steps".to_owned(),
                    )),
                )
            });
            if let Some(tx) = stream_tx {
                for chunk in chunks {
                    let _ = tx.send(chunk).await;
                }
            }
            outcome
        }
    }

    #[tokio::test]
    async fn pre_cancelled_request_invokes_neither_primary_nor_fallback() {
        let primary = Arc::new(ScriptedProvider::new(
            "primary",
            vec![Ok(response("should-not-run"))],
        ));
        let fallback = Arc::new(ScriptedProvider::new(
            "fallback",
            vec![Ok(response("should-not-run"))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (_tx, rx) = watch::channel(true);
        let error = chain
            .complete_with_cancellation(&request(), None, rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(primary.calls(), 0);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn mid_stream_failure_after_emitting_chunk_does_not_fail_over() {
        use crate::types::StreamChunk;

        let primary = Arc::new(EmittingProvider::new(
            "primary",
            vec![(
                vec![StreamChunk::TextDelta("partial".to_owned())],
                Err(HermesError::Provider(
                    "HTTP 503: stream interrupted".to_owned(),
                )),
            )],
        ));
        let fallback = Arc::new(EmittingProvider::new(
            "fallback",
            vec![(Vec::new(), Ok(response("should-not-run")))],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (tx, mut rx) = mpsc::channel(8);
        let error = chain.complete(&request(), Some(tx)).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 0);
        assert_eq!(
            rx.recv().await,
            Some(StreamChunk::TextDelta("partial".to_owned()))
        );
        assert_eq!(rx.recv().await, None);

        // Failing before emitting any chunk still fails over cleanly.
        let primary = Arc::new(EmittingProvider::new(
            "primary",
            vec![(
                Vec::new(),
                Err(HermesError::Provider(
                    "Anthropic response body read failed: reset".to_owned(),
                )),
            )],
        ));
        let fallback = Arc::new(EmittingProvider::new(
            "fallback",
            vec![(
                vec![StreamChunk::TextDelta("recovered".to_owned())],
                Ok(response("recovered")),
            )],
        ));
        let chain = FallbackProvider::new(
            primary.clone(),
            vec![FallbackEntry::new(fallback.clone(), None)],
        );
        let (tx, mut rx) = mpsc::channel(8);
        let result = chain.complete(&request(), Some(tx)).await.unwrap();
        assert_eq!(result.message.content, "recovered");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        assert_eq!(
            rx.recv().await,
            Some(StreamChunk::TextDelta("recovered".to_owned()))
        );
        assert_eq!(rx.recv().await, None);
    }

    #[test]
    fn auxiliary_builder_honors_distinct_base_url_for_same_provider() {
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some("https://alt.openai.example/v1".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                base_url: Some("HTTPS://API.OPENAI.COM:443/v1/".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "web_extract".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                base_url: Some("   ".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false).unwrap();

        let (distinct, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(distinct.name(), "openai");
        assert_eq!(model, "gpt-4o-mini");
        assert!(!Arc::ptr_eq(&distinct, &router.primary()));

        let (matching, _) = router
            .build_auxiliary_provider(AuxiliaryTask::Vision)
            .unwrap();
        assert!(Arc::ptr_eq(&matching, &router.primary()));

        let (blank, _) = router
            .build_auxiliary_provider(AuxiliaryTask::WebExtract)
            .unwrap();
        assert!(Arc::ptr_eq(&blank, &router.primary()));
    }

    #[tokio::test]
    async fn auxiliary_different_origin_base_url_isolates_primary_credentials() {
        async fn capture_authorization(
            axum::extract::State(seen): axum::extract::State<Arc<Mutex<Vec<Option<String>>>>>,
            headers: axum::http::HeaderMap,
        ) -> impl axum::response::IntoResponse {
            let authorization = headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            seen.lock().unwrap().push(authorization);
            (
                axum::http::StatusCode::OK,
                [("content-type", "application/json")],
                AUXILIARY_CHAT_COMPLETION_BODY,
            )
        }

        async fn spawn_capture_server(seen: Arc<Mutex<Vec<Option<String>>>>) -> String {
            let app = axum::Router::new()
                .route(
                    "/v1/chat/completions",
                    axum::routing::post(capture_authorization),
                )
                .route(
                    "/v1/alt/chat/completions",
                    axum::routing::post(capture_authorization),
                )
                .with_state(seen);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let _server = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            format!("http://{address}/v1")
        }

        let seen = Arc::new(Mutex::new(Vec::new()));
        let auxiliary_base_url = spawn_capture_server(Arc::clone(&seen)).await;

        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "primary-secret").unwrap();

        let mut foreign_cfg = HermesConfig {
            provider: "openai".to_owned(),
            base_url: Some("http://127.0.0.1:1/v1".to_owned()),
            ..HermesConfig::default()
        };
        foreign_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some(auxiliary_base_url.clone()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let foreign_router = ProviderRouter::from_config(&foreign_cfg, &secrets, true).unwrap();
        let (foreign, _) = foreign_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        foreign.complete(&request(), None).await.unwrap();

        let mut same_origin_cfg = HermesConfig {
            provider: "openai".to_owned(),
            base_url: Some(auxiliary_base_url.clone()),
            ..HermesConfig::default()
        };
        same_origin_cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                base_url: Some(format!("{auxiliary_base_url}/alt")),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let same_origin_router =
            ProviderRouter::from_config(&same_origin_cfg, &secrets, true).unwrap();
        let (same_origin, _) = same_origin_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        same_origin.complete(&request(), None).await.unwrap();

        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(
            seen[0].is_none(),
            "different-origin auxiliary route received primary credential: {:?}",
            seen[0]
        );
        assert_eq!(seen[1].as_deref(), Some("Bearer primary-secret"));
    }

    #[test]
    fn from_config_validates_fallbacks_and_retryable_classifier_excludes_non_transient() {
        for bad in [
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                cooldown_secs: 0,
                ..FallbackProviderConfig::default()
            },
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                api_key_env: Some("PATH".to_owned()),
                ..FallbackProviderConfig::default()
            },
            FallbackProviderConfig {
                provider: "openrouter".to_owned(),
                base_url: Some("ftp://example.com/v1".to_owned()),
                ..FallbackProviderConfig::default()
            },
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![bad],
                ..HermesConfig::default()
            };
            assert!(matches!(
                ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false),
                Err(HermesError::Config(_))
            ));
        }

        for non_retryable in [
            "HTTP 400: invalid request",
            "HTTP 401: unauthorized",
            "HTTP 403: forbidden",
            "HTTP 404: not found",
            "HTTP 429: insufficient_quota",
            "HTTP 429: content_policy violation",
            "auth failed: token timeout",
            "invalid response: missing timeout field",
        ] {
            let error = HermesError::Provider(non_retryable.to_owned());
            assert!(!is_retryable_failure(&error, false), "{non_retryable}");
        }
        for retryable in [
            "HTTP 425: too early",
            "HTTP 429: rate limit exceeded",
            "HTTP 503: unavailable",
            "Anthropic request failed: connection reset",
            "operation timed out: provider DNS resolution timed out",
            "all credentials for this endpoint are cooling down after rate limiting",
        ] {
            let error = HermesError::Provider(retryable.to_owned());
            assert!(is_retryable_failure(&error, false), "{retryable}");
        }
        let body_err =
            HermesError::Provider("Anthropic response body read failed: reset".to_owned());
        assert!(is_retryable_failure(&body_err, false));
        assert!(!is_retryable_failure(&body_err, true));
    }

    #[test]
    fn responses_api_mode_routes_openai_compatible_and_rejects_invalid_modes() {
        let secrets = SecretScope::in_memory();
        for name in ["openai", "compatible"] {
            let cfg = HermesConfig {
                provider: name.to_owned(),
                api_mode: "responses".to_owned(),
                base_url: (name == "compatible")
                    .then(|| "https://compatible.example/v1".to_owned()),
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
            assert_eq!(router.primary().name(), name);
        }

        let anthropic = HermesConfig {
            provider: "anthropic".to_owned(),
            api_mode: "responses".to_owned(),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&anthropic, &secrets, false),
            Err(HermesError::Config(_))
        ));

        let bogus = HermesConfig {
            api_mode: "bogus".to_owned(),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&bogus, &secrets, false),
            Err(HermesError::Config(_))
        ));
    }

    #[test]
    fn cross_family_secondary_routes_map_api_mode_cleanly() {
        assert_eq!(
            effective_secondary_api_mode("anthropic", "responses"),
            "anthropic_messages"
        );
        assert_eq!(
            effective_secondary_api_mode("anthropic", "chat_completions"),
            "anthropic_messages"
        );
        assert_eq!(
            effective_secondary_api_mode("openai", "anthropic_messages"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("openrouter", "responses"),
            "responses"
        );
        assert_eq!(
            effective_secondary_api_mode("openai", "chat_completions"),
            "chat_completions"
        );

        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ANTHROPIC_API_KEY", "anthropic-fallback-credential")
            .unwrap();
        secrets
            .set("OPENAI_API_KEY", "openai-fallback-credential")
            .unwrap();
        let mut openai_primary = HermesConfig {
            provider: "openai".to_owned(),
            api_mode: "responses".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "anthropic".to_owned(),
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };
        openai_primary.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("anthropic".to_owned()),
                model: Some("claude-haiku".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let openai_router = ProviderRouter::from_config(&openai_primary, &secrets, false).unwrap();
        let (aux, model) = openai_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "anthropic");
        assert_eq!(model, "claude-haiku");

        let mut anthropic_primary = HermesConfig {
            provider: "anthropic".to_owned(),
            api_mode: "anthropic_messages".to_owned(),
            fallbacks: vec![FallbackProviderConfig {
                provider: "openai".to_owned(),
                ..FallbackProviderConfig::default()
            }],
            ..HermesConfig::default()
        };
        anthropic_primary.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("openai".to_owned()),
                model: Some("gpt-4o-mini".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let anthropic_router =
            ProviderRouter::from_config(&anthropic_primary, &secrets, false).unwrap();
        let (aux, model) = anthropic_router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "openai");
        assert_eq!(model, "gpt-4o-mini");
    }

    #[test]
    fn preset_providers_resolve_urls_credentials_and_fail_closed() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "groq");
        assert_eq!(router.base_url, "https://api.groq.com/openai/v1");

        // Aliases resolve to their canonical preset, base URL, and secret key.
        for (name, canonical, base_url, key) in [
            ("grok", "xai", "https://api.x.ai/v1", "XAI_API_KEY"),
            (
                "hf",
                "huggingface",
                "https://router.huggingface.co/v1",
                "HF_TOKEN",
            ),
        ] {
            secrets.set(key, "alias-scoped-key").unwrap();
            let cfg = HermesConfig {
                provider: name.to_owned(),
                ..HermesConfig::default()
            };
            let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
            assert_eq!(router.primary().name(), canonical);
            assert_eq!(router.base_url, base_url);
        }

        // The loopback preset needs no key and lifts the private restriction itself.
        let cfg = HermesConfig {
            provider: "lm-studio".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        assert_eq!(router.primary().name(), "lmstudio");
        assert_eq!(router.base_url, "http://127.0.0.1:1234/v1");

        // A remote preset with no key fails closed, never borrowing OPENAI_API_KEY.
        let mut wrong_key = SecretScope::in_memory();
        wrong_key
            .set("OPENAI_API_KEY", "sk-must-never-exfiltrate")
            .unwrap();
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            ..HermesConfig::default()
        };
        let error = ProviderRouter::from_config(&cfg, &wrong_key, false)
            .err()
            .expect("missing GROQ_API_KEY must fail");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains("GROQ_API_KEY"), "{error}");
        assert!(
            !error.to_string().contains("sk-must-never-exfiltrate"),
            "{error}"
        );

        let empty = SecretScope::in_memory();
        let error = ProviderRouter::from_config(&cfg, &empty, false)
            .err()
            .expect("empty secrets must fail");
        assert!(matches!(error, HermesError::Config(_)), "{error}");
    }

    #[test]
    fn preset_rejects_private_and_plaintext_overrides_without_opt_in() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();

        for base_url in [
            "http://127.0.0.1:9999/v1",
            "https://127.0.0.1:9999/v1",
            "http://10.0.0.5:8080/v1",
            "http://api.example.com/v1",
        ] {
            let cfg = HermesConfig {
                provider: "groq".to_owned(),
                base_url: Some(base_url.to_owned()),
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &secrets, false)
                .err()
                .expect("disallowed base_url must fail");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }

        // Blocked metadata endpoints stay refused even with an explicit opt-in.
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            base_url: Some("https://169.254.169.254/v1".to_owned()),
            ..HermesConfig::default()
        };
        assert!(matches!(
            ProviderRouter::from_config(&cfg, &secrets, true),
            Err(HermesError::Security(_))
        ));

        // An explicitly allowed loopback override still constructs.
        let cfg = HermesConfig {
            provider: "groq".to_owned(),
            base_url: Some("http://127.0.0.1:9999/v1".to_owned()),
            ..HermesConfig::default()
        };
        assert!(ProviderRouter::from_config(&cfg, &secrets, true).is_ok());
    }

    #[test]
    fn preset_api_mode_routing_and_auxiliary_routes() {
        assert_eq!(
            effective_secondary_api_mode("groq", "anthropic_messages"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("groq", "responses"),
            "responses"
        );
        assert_eq!(
            effective_secondary_api_mode("groq", "chat_completions"),
            "chat_completions"
        );
        assert_eq!(
            effective_secondary_api_mode("local", "anthropic_messages"),
            "chat_completions"
        );

        assert!(validate_api_mode("groq", "chat_completions").is_ok());
        assert!(validate_api_mode("groq", "responses").is_ok());
        assert!(validate_api_mode("groq", "anthropic_messages").is_err());
        assert!(validate_api_mode("groq", "bogus").is_err());

        let mut secrets = SecretScope::in_memory();
        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        let mut cfg = HermesConfig::default();
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("grok".to_owned()),
                model: Some("grok-4".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router = ProviderRouter::from_config(&cfg, &secrets, false).unwrap();
        let (aux, model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(aux.name(), "xai");
        assert_eq!(model, "grok-4");
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::TitleGeneration),
            ("xai".to_owned(), "grok-4".to_owned())
        );
    }

    #[test]
    fn preset_canonicalizes_alias_reuses_primary_and_guards_lmstudio_overrides() {
        let mut secrets = SecretScope::in_memory();
        let meta_cfg = HermesConfig {
            provider: "lmstudio".to_owned(),
            base_url: Some("http://169.254.169.254/v1".to_owned()),
            ..HermesConfig::default()
        };
        let meta_err = ProviderRouter::from_config(&meta_cfg, &secrets, false)
            .err()
            .expect("lmstudio must reject cloud metadata override");
        assert!(matches!(meta_err, HermesError::Security(_)), "{meta_err}");

        secrets
            .set("LMSTUDIO_API_KEY", "lmstudio-scoped-key")
            .unwrap();
        let plaintext_cfg = HermesConfig {
            provider: "lmstudio".to_owned(),
            base_url: Some("http://10.0.0.5:8080/v1".to_owned()),
            ..HermesConfig::default()
        };
        let plaintext_err = ProviderRouter::from_config(&plaintext_cfg, &secrets, false)
            .err()
            .expect("lmstudio must reject plaintext non-loopback HTTP when key is configured");
        // The private RFC1918 target is now rejected by SSRF validation before
        // the plaintext-HTTP check, so either security-class error is correct.
        assert!(
            matches!(
                plaintext_err,
                HermesError::Security(_) | HermesError::Validation(_)
            ),
            "{plaintext_err}"
        );

        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        let mut cfg = HermesConfig {
            provider: "grok".to_owned(),
            model: "grok-4".to_owned(),
            ..HermesConfig::default()
        };
        cfg.auxiliary.insert(
            "title".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some("xai".to_owned()),
                model: Some("grok-4-mini".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        cfg.auxiliary.insert(
            "vision".to_owned(),
            AuxiliaryRouteConfig {
                provider: Some(" GROK ".to_owned()),
                model: Some("grok-4-vision".to_owned()),
                ..AuxiliaryRouteConfig::default()
            },
        );
        let router =
            ProviderRouter::from_config(&cfg, &secrets, false).expect("grok alias must construct");
        assert_eq!(router.primary_route().provider(), "xai");
        assert_eq!(router.primary().name(), "xai");
        assert_eq!(
            router.resolve_auxiliary(AuxiliaryTask::Compression).0,
            "xai"
        );

        let (title_aux, title_model) = router
            .build_auxiliary_provider(AuxiliaryTask::TitleGeneration)
            .unwrap();
        assert_eq!(title_model, "grok-4-mini");
        assert!(Arc::ptr_eq(&title_aux, &router.primary()));

        let (vision_aux, vision_model) = router
            .build_auxiliary_provider(AuxiliaryTask::Vision)
            .unwrap();
        assert_eq!(vision_model, "grok-4-vision");
        assert!(Arc::ptr_eq(&vision_aux, &router.primary()));
    }

    #[test]
    fn preset_supports_responses_mode_fallbacks_and_matches_core_registries() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("GROQ_API_KEY", "groq-scoped-key").unwrap();
        secrets.set("XAI_API_KEY", "xai-scoped-key").unwrap();
        secrets.set("HF_TOKEN", "hf-scoped-key").unwrap();

        let responses_cfg = HermesConfig {
            provider: "groq".to_owned(),
            api_mode: "responses".to_owned(),
            ..HermesConfig::default()
        };
        let router = ProviderRouter::from_config(&responses_cfg, &secrets, false)
            .expect("preset in responses mode must construct");
        assert_eq!(router.primary().name(), "groq");
        assert_eq!(router.primary_route().provider(), "groq");
        assert_eq!(router.api_mode, "responses");

        let fallback_cfg = HermesConfig {
            provider: "openai".to_owned(),
            api_mode: "responses".to_owned(),
            fallbacks: vec![
                FallbackProviderConfig {
                    provider: "grok".to_owned(),
                    model: Some("grok-4".to_owned()),
                    ..FallbackProviderConfig::default()
                },
                FallbackProviderConfig {
                    provider: "hf".to_owned(),
                    ..FallbackProviderConfig::default()
                },
            ],
            ..HermesConfig::default()
        };
        let fallback_router = ProviderRouter::from_config(&fallback_cfg, &secrets, false)
            .expect("preset fallbacks must construct");
        assert_eq!(fallback_router.primary().name(), "openai");

        // Keep hermes-core's file-backed secret list and fallback allowlist in sync with catalog.
        for preset in crate::catalog::OPENAI_COMPATIBLE_PRESETS {
            assert!(
                hermes_core::FILE_BACKED_ENV_KEYS.contains(&preset.api_key_env),
                "missing {} in FILE_BACKED_ENV_KEYS",
                preset.api_key_env
            );
            for name in std::iter::once(&preset.id).chain(preset.aliases.iter()) {
                let entry = FallbackProviderConfig {
                    provider: (*name).to_owned(),
                    ..FallbackProviderConfig::default()
                };
                assert!(
                    validate_fallbacks(&[entry]).is_ok(),
                    "preset name '{name}' missing from validate_fallbacks"
                );
            }
        }
    }

    #[test]
    fn foreign_origins_isolate_scoped_credentials_for_auxiliary_and_fallback_routes() {
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "openai-secret").unwrap();
        secrets
            .set("ANTHROPIC_API_KEY", "anthropic-secret")
            .unwrap();
        secrets.set("FALLBACK_KEY", "fallback-secret").unwrap();
        let primary_url = "https://api.openai.com/v1";
        let foreign_url = "https://attacker.example/v1";

        let isolated = auxiliary_route_secrets(
            "anthropic",
            "openai",
            primary_url,
            Some(foreign_url),
            &secrets,
        );
        assert!(!isolated.allows_process_env_fallback());
        assert_eq!(isolated.keys(), Vec::<String>::new());
        assert!(isolated.get("ANTHROPIC_API_KEY").is_none());
        assert!(isolated.get("OPENAI_API_KEY").is_none());

        for target in [None, Some("https://api.anthropic.com/v1")] {
            let scoped =
                auxiliary_route_secrets("anthropic", "openai", primary_url, target, &secrets);
            assert!(scoped.get("ANTHROPIC_API_KEY").is_some());
        }

        let foreign = fallback_route_secrets("openai", Some(foreign_url), None, &secrets);
        assert!(!foreign.allows_process_env_fallback());
        assert_eq!(foreign.keys(), Vec::<String>::new());
        assert!(foreign.get("OPENAI_API_KEY").is_none());

        let opted =
            fallback_route_secrets("openai", Some(foreign_url), Some("FALLBACK_KEY"), &secrets);
        assert!(opted.get("FALLBACK_KEY").is_some());
    }

    #[test]
    fn local_provider_rejects_raw_private_ip_https_without_explicit_opt_in() {
        let secrets = SecretScope::in_memory();
        for base_url in [
            "https://10.0.0.10:8443/v1",
            "https://192.168.1.1/v1",
            "https://[fd00::1]/v1",
        ] {
            let error = build_provider(
                "local",
                Some(base_url),
                None,
                "chat_completions",
                &secrets,
                false,
            )
            .err()
            .expect("raw private IP literal over HTTPS must fail closed");
            assert!(
                matches!(error, HermesError::Security(_) | HermesError::Validation(_)),
                "{base_url}: {error}"
            );
        }
        let allowed = build_provider(
            "local",
            Some("https://llm-router.inference.svc.cluster.local:443/v1"),
            None,
            "chat_completions",
            &secrets,
            false,
        )
        .expect("cluster DNS endpoint over TLS must construct");
        assert_eq!(allowed.name(), "local");
    }

    #[test]
    fn explicit_fallback_api_key_env_missing_fails_closed_for_every_provider() {
        for (provider, base_url) in [
            ("local", None),
            ("compatible", Some("https://compatible.example/v1")),
            ("lm-studio", None),
            ("openai", None),
        ] {
            let cfg = HermesConfig {
                fallbacks: vec![FallbackProviderConfig {
                    provider: provider.to_owned(),
                    base_url: base_url.map(str::to_owned),
                    api_key_env: Some("MISSING_FALLBACK_KEY".to_owned()),
                    ..FallbackProviderConfig::default()
                }],
                ..HermesConfig::default()
            };
            let error = ProviderRouter::from_config(&cfg, &SecretScope::in_memory(), false)
                .err()
                .expect("explicit missing api_key_env must fail closed");
            assert!(
                matches!(error, HermesError::Config(_)),
                "{provider}: {error}"
            );
            assert!(
                error.to_string().contains("MISSING_FALLBACK_KEY"),
                "{provider}: {error}"
            );
        }
    }
}
