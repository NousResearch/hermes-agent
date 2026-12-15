//! Provider construction and auxiliary-model routing.

use std::collections::BTreeMap;
use std::sync::Arc;

use hermes_core::{AuxiliaryRouteConfig, HermesConfig, HermesError, HermesResult, SecretScope};
use zeroize::Zeroizing;

use crate::anthropic::AnthropicProvider;
use crate::catalog::ModelCatalog;
use crate::openai::OpenAiCompatibleProvider;
use crate::pool::{CredentialPool, RetryConfig};
use crate::types::LlmProvider;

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
    model: String,
    compression_model: Option<String>,
    auxiliary: BTreeMap<String, AuxiliaryRouteConfig>,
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
        let retry = RetryConfig::default();
        let primary: Arc<dyn LlmProvider> = match provider.as_str() {
            "anthropic" => {
                let base_url = configured_base_url(cfg, "https://api.anthropic.com/v1");
                let mut provider = AnthropicProvider::new(
                    &base_url,
                    allow_private,
                    credential_pool(secrets, "ANTHROPIC_API_KEY"),
                    retry,
                )?;
                if let Some(reload) = resolve_file_credential_reload(
                    "anthropic",
                    "ANTHROPIC_API_KEY",
                    secrets,
                    |env_key| std::env::var_os(env_key),
                )? {
                    provider = provider.with_credential_reload(Arc::new(reload));
                }
                Arc::new(provider)
            }
            "openai" | "openrouter" | "nous" | "compatible" | "local" => {
                if cfg.api_mode != "chat_completions" {
                    return Err(HermesError::Config(format!(
                        "provider '{provider}' requires api_mode 'chat_completions', got '{}'",
                        cfg.api_mode
                    )));
                }
                let (default_url, secret_name) = match provider.as_str() {
                    "openai" => ("https://api.openai.com/v1", "OPENAI_API_KEY"),
                    "openrouter" => ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
                    "nous" => ("https://inference-api.nousresearch.com/v1", "NOUS_API_KEY"),
                    "local" => ("http://127.0.0.1:11434/v1", "LOCAL_API_KEY"),
                    _ => ("", "COMPATIBLE_API_KEY"),
                };
                let effective_allow_private = allow_private || provider == "local";
                let base_url = match configured_base_url(cfg, default_url) {
                    value if value.is_empty() => {
                        return Err(HermesError::Config(
                            "base_url is required for the compatible provider".to_owned(),
                        ));
                    }
                    value => value,
                };
                let mut credential_name = secret_name;
                let mut pool = credential_pool(secrets, secret_name);
                if (provider == "compatible" || provider == "local") && pool.is_empty() {
                    pool = credential_pool(secrets, "OPENAI_API_KEY");
                    credential_name = "OPENAI_API_KEY";
                }
                let mut transport = OpenAiCompatibleProvider::new(
                    provider.clone(),
                    &base_url,
                    effective_allow_private,
                    pool,
                    retry,
                )?;
                if let Some(reload) = resolve_file_credential_reload(
                    &provider,
                    credential_name,
                    secrets,
                    |env_key| std::env::var_os(env_key),
                )? {
                    transport = transport.with_credential_reload(Arc::new(reload));
                }
                Arc::new(transport)
            }
            other => {
                return Err(HermesError::Config(format!(
                    "unsupported LLM provider '{other}'"
                )));
            }
        };

        Ok(Self {
            primary,
            catalog: ModelCatalog::default(),
            provider: cfg.provider.clone(),
            model,
            compression_model: cfg.compression.model.clone(),
            auxiliary: cfg.auxiliary.clone(),
        })
    }

    /// Return the shared primary provider.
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

fn configured_base_url(cfg: &HermesConfig, default: &str) -> String {
    cfg.base_url
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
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
