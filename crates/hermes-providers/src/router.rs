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
use crate::catalog::ModelCatalog;
use crate::failure::ProviderFailureClass;
use crate::openai::OpenAiCompatibleProvider;
use crate::pool::{CredentialPool, RetryConfig, is_retryable_status};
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

/// Ordered provider chain that fails over only after transient provider errors.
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
                    let retryable = is_retryable_failure(&error, emitted);
                    if retryable {
                        self.record_failure(index);
                    }
                    if !retryable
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
        let provider = cfg.provider.trim().to_ascii_lowercase();
        let model = if cfg.model.trim().is_empty() {
            return Err(HermesError::Config(
                "model must not be empty when constructing providers".to_owned(),
            ));
        } else {
            cfg.model.trim().to_owned()
        };
        if matches!(
            provider.as_str(),
            "openai" | "openrouter" | "nous" | "compatible" | "local"
        ) && cfg.api_mode != "chat_completions"
        {
            return Err(HermesError::Config(format!(
                "provider '{provider}' requires api_mode 'chat_completions', got '{}'",
                cfg.api_mode
            )));
        }
        validate_fallbacks(&cfg.fallbacks)?;
        let base_url = configured_base_url(cfg.base_url.as_deref(), default_base_url(&provider));
        let primary = build_provider(
            &provider,
            cfg.base_url.as_deref(),
            None,
            secrets,
            allow_private,
        )?;
        let primary = build_fallback_chain(primary, &cfg.fallbacks, secrets, allow_private)?;

        Ok(Self {
            primary,
            catalog: ModelCatalog::default(),
            provider,
            base_url,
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

    /// Resolve a side task to `(provider, model)`, applying explicit overrides first.
    pub fn resolve_auxiliary(&self, task: AuxiliaryTask) -> (String, String) {
        let route = self.auxiliary.get(task.config_key());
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
        (provider, model)
    }

    /// Build the provider and model for an auxiliary task.
    ///
    /// Routes on the primary provider reuse its transport (including its fallback chain)
    /// unless a distinct `base_url` is configured. A different provider or distinct
    /// `base_url` is constructed with the same SSRF and credential helpers as the primary.
    pub fn build_auxiliary_provider(
        &self,
        task: AuxiliaryTask,
    ) -> HermesResult<(Arc<dyn LlmProvider>, String)> {
        let (provider, model) = self.resolve_auxiliary(task);
        let normalized = provider.trim().to_ascii_lowercase();
        let route_base_url = normalized_optional_str(
            self.auxiliary
                .get(task.config_key())
                .and_then(|route| route.base_url.as_deref()),
        );
        if normalized == self.provider
            && (route_base_url.is_none() || route_base_url == Some(self.base_url.as_str()))
        {
            return Ok((self.primary(), model));
        }
        let provider = build_provider(
            &normalized,
            route_base_url,
            None,
            &self.secrets,
            self.allow_private,
        )?;
        Ok((provider, model))
    }
}

fn build_fallback_chain(
    primary: Arc<dyn LlmProvider>,
    fallbacks: &[FallbackProviderConfig],
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    if fallbacks.is_empty() {
        return Ok(primary);
    }
    let entries = fallbacks
        .iter()
        .map(|fallback| {
            let provider = build_provider(
                &fallback.provider,
                fallback.base_url.as_deref(),
                fallback.api_key_env.as_deref(),
                secrets,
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
    secrets: &SecretScope,
    allow_private: bool,
) -> HermesResult<Arc<dyn LlmProvider>> {
    let provider = provider.trim().to_ascii_lowercase();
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
            let base_url = configured_base_url(base_url, default_base_url(&provider));
            if base_url.is_empty() {
                return Err(HermesError::Config(
                    "base_url is required for the compatible provider".to_owned(),
                ));
            }
            let credential_name = api_key_env.unwrap_or(default_credential);
            let mut transport = OpenAiCompatibleProvider::new(
                provider.clone(),
                &base_url,
                allow_private || provider == "local",
                credential_pool(secrets, credential_name),
                retry,
            )?;
            if let Some(reload) =
                resolve_file_credential_reload(&provider, credential_name, secrets, |env_key| {
                    std::env::var_os(env_key)
                })?
            {
                transport = transport.with_credential_reload(Arc::new(reload));
            }
            Ok(Arc::new(transport))
        }
        other => Err(HermesError::Config(format!(
            "unsupported LLM provider '{other}'"
        ))),
    }
}

pub(crate) fn resolve_file_credential_reload<F>(
    provider: &str,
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
    if provider == "local" {
        return crate::credential_reload::FileCredentialReload::from_env_lookup(
            "MAD_ROUTER_API_KEY",
            &lookup,
        );
    }
    Ok(None)
}

fn default_base_url(provider: &str) -> &'static str {
    match provider {
        "anthropic" => "https://api.anthropic.com/v1",
        "openai" => "https://api.openai.com/v1",
        "openrouter" => "https://openrouter.ai/api/v1",
        "nous" => "https://inference-api.nousresearch.com/v1",
        "local" => "http://127.0.0.1:11434/v1",
        _ => "",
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
                base_url: Some("https://api.openai.com/v1".to_owned()),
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
}
