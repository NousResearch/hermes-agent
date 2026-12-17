//! Curated model metadata, provider presets, catalog lookup, and cost estimation.
#![forbid(unsafe_code)]

use hermes_core::TokenUsage;

/// Default context window used when a model is not present in the catalog.
const DEFAULT_CONTEXT_WINDOW: usize = 128_000;

/// Static metadata for a model available through a configured provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    /// Provider-specific model identifier.
    pub id: String,
    /// Stable provider identifier such as `openai`, `ollama`, or `vllm`.
    pub provider: String,
    /// Human-readable label suitable for menus and status displays.
    pub display_name: String,
    /// Maximum input context size in tokens.
    pub context_window: usize,
    /// Maximum number of completion tokens the model can emit.
    pub max_output_tokens: usize,
    /// Whether the model accepts tool/function definitions.
    pub supports_tools: bool,
    /// Whether the model exposes a reasoning or thinking channel.
    pub supports_reasoning: bool,
    /// Input cost in US dollars per million tokens.
    pub input_cost_per_mtok: f64,
    /// Output cost in US dollars per million tokens.
    pub output_cost_per_mtok: f64,
}

/// In-memory catalog of curated model metadata.
#[derive(Debug, Clone)]
pub struct ModelCatalog {
    /// Models in display preference order.
    models: Vec<ModelInfo>,
}

impl ModelCatalog {
    /// Builds the curated catalog spanning hosted and local providers.
    #[allow(clippy::too_many_lines)]
    pub fn default_catalog() -> Self {
        Self {
            models: vec![
                ModelInfo {
                    id: "openrouter/auto".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "OpenRouter Auto".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "deepseek/deepseek-v4.1-flash-1214".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1214 (OpenRouter)".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "anthropic/claude-sonnet-4.5".to_owned(),
                    provider: "openrouter".to_owned(),
                    display_name: "Claude Sonnet 4.5 (OpenRouter)".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 3.0,
                    output_cost_per_mtok: 15.0,
                },
                ModelInfo {
                    id: "claude-opus-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Opus 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 5.0,
                    output_cost_per_mtok: 25.0,
                },
                ModelInfo {
                    id: "claude-opus-4-1".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Opus 4.1".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 15.0,
                    output_cost_per_mtok: 75.0,
                },
                ModelInfo {
                    id: "claude-sonnet-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Sonnet 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 3.0,
                    output_cost_per_mtok: 15.0,
                },
                ModelInfo {
                    id: "claude-haiku-4-5".to_owned(),
                    provider: "anthropic".to_owned(),
                    display_name: "Claude Haiku 4.5".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.0,
                    output_cost_per_mtok: 5.0,
                },
                ModelInfo {
                    id: "gpt-5.2".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-5.2".to_owned(),
                    context_window: 400_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.75,
                    output_cost_per_mtok: 14.0,
                },
                ModelInfo {
                    id: "gpt-5".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-5".to_owned(),
                    context_window: 400_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 1.25,
                    output_cost_per_mtok: 10.0,
                },
                ModelInfo {
                    id: "gpt-4.1".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-4.1".to_owned(),
                    context_window: 1_047_576,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 2.0,
                    output_cost_per_mtok: 8.0,
                },
                ModelInfo {
                    id: "gpt-4o".to_owned(),
                    provider: "openai".to_owned(),
                    display_name: "GPT-4o".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 2.5,
                    output_cost_per_mtok: 10.0,
                },
                ModelInfo {
                    id: "kimi-k2".to_owned(),
                    provider: "kimi".to_owned(),
                    display_name: "Kimi K2".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.5,
                },
                ModelInfo {
                    id: "kimi-k2-thinking".to_owned(),
                    provider: "kimi".to_owned(),
                    display_name: "Kimi K2 Thinking".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 64_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.5,
                },
                ModelInfo {
                    id: "deepseek-chat".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek Chat".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "deepseek-reasoner".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek Reasoner".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "deepseek-v3.2".to_owned(),
                    provider: "deepseek".to_owned(),
                    display_name: "DeepSeek V3.2".to_owned(),
                    context_window: 163_840,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.28,
                    output_cost_per_mtok: 0.42,
                },
                ModelInfo {
                    id: "glm-4.6".to_owned(),
                    provider: "glm".to_owned(),
                    display_name: "GLM-4.6".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 128_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.6,
                    output_cost_per_mtok: 2.2,
                },
                ModelInfo {
                    id: "glm-4.5-air".to_owned(),
                    provider: "glm".to_owned(),
                    display_name: "GLM-4.5 Air".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 96_000,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.2,
                    output_cost_per_mtok: 1.1,
                },
                ModelInfo {
                    id: "deepseek/deepseek-v4.1-flash-1214".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "DeepSeek V4.1 Flash 1214 (Nous)".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "nousresearch/hermes-4-405b".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "Nous Hermes 4 405B".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.9,
                    output_cost_per_mtok: 0.9,
                },
                ModelInfo {
                    id: "nousresearch/hermes-4-70b".to_owned(),
                    provider: "nous".to_owned(),
                    display_name: "Nous Hermes 4 70B".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.13,
                    output_cost_per_mtok: 0.4,
                },
                ModelInfo {
                    id: "grok-4".to_owned(),
                    provider: "xai".to_owned(),
                    display_name: "Grok 4".to_owned(),
                    context_window: 200_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "llama-3.3-70b-versatile".to_owned(),
                    provider: "groq".to_owned(),
                    display_name: "Llama 3.3 70B Versatile (Groq)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "accounts/fireworks/models/deepseek-v3".to_owned(),
                    provider: "fireworks".to_owned(),
                    display_name: "DeepSeek V3 (Fireworks)".to_owned(),
                    context_window: 163_840,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    provider: "deepinfra".to_owned(),
                    display_name: "Llama 3.3 70B Instruct (DeepInfra)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "meta-llama/Llama-3.3-70B-Instruct-Turbo".to_owned(),
                    provider: "together".to_owned(),
                    display_name: "Llama 3.3 70B Instruct Turbo (Together)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 16_384,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "Qwen/Qwen2.5-72B-Instruct".to_owned(),
                    provider: "huggingface".to_owned(),
                    display_name: "Qwen 2.5 72B Instruct (Hugging Face)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "qwen-plus".to_owned(),
                    provider: "alibaba".to_owned(),
                    display_name: "Qwen Plus (DashScope)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "MiniMax-M1".to_owned(),
                    provider: "minimax".to_owned(),
                    display_name: "MiniMax M1".to_owned(),
                    context_window: 1_048_576,
                    max_output_tokens: 65_536,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "glm-4.5".to_owned(),
                    provider: "zai".to_owned(),
                    display_name: "GLM-4.5".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "llama3.3".to_owned(),
                    provider: "ollama-cloud".to_owned(),
                    display_name: "Llama 3.3 (Ollama Cloud)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "ollama/llama3.3".to_owned(),
                    provider: "ollama".to_owned(),
                    display_name: "Llama 3.3 (Ollama)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "ollama/qwen3-coder".to_owned(),
                    provider: "ollama".to_owned(),
                    display_name: "Qwen3 Coder (Ollama)".to_owned(),
                    context_window: 262_144,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "vllm/local".to_owned(),
                    provider: "vllm".to_owned(),
                    display_name: "Local vLLM Model".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "vllm/qwen3-32b".to_owned(),
                    provider: "vllm".to_owned(),
                    display_name: "Qwen3 32B (vLLM)".to_owned(),
                    context_window: 131_072,
                    max_output_tokens: 32_768,
                    supports_tools: true,
                    supports_reasoning: true,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
                ModelInfo {
                    id: "local-model".to_owned(),
                    provider: "lmstudio".to_owned(),
                    display_name: "Local Model (LM Studio)".to_owned(),
                    context_window: 128_000,
                    max_output_tokens: 8_192,
                    supports_tools: true,
                    supports_reasoning: false,
                    input_cost_per_mtok: 0.0,
                    output_cost_per_mtok: 0.0,
                },
            ],
        }
    }

    /// Looks up a model by bare or provider-qualified identifier, case-insensitively.
    pub fn lookup(&self, model_id: &str) -> Option<&ModelInfo> {
        let needle = model_id.trim();
        if let Some(model) = self
            .models
            .iter()
            .find(|model| model.id.eq_ignore_ascii_case(needle))
        {
            return Some(model);
        }

        let (provider, id) = needle.split_once('/')?;
        self.models.iter().find(|model| {
            model.provider.eq_ignore_ascii_case(provider) && model.id.eq_ignore_ascii_case(id)
        })
    }

    /// Lists models in catalog order, optionally filtered by provider.
    pub fn list(&self, provider_filter: Option<&str>) -> Vec<&ModelInfo> {
        match provider_filter {
            Some(provider) => {
                let provider = provider.trim();
                self.models
                    .iter()
                    .filter(|model| model.provider.eq_ignore_ascii_case(provider))
                    .collect()
            }
            None => self.models.iter().collect(),
        }
    }

    /// Estimates the US-dollar cost of a usage record, or zero for unknown models.
    #[allow(clippy::cast_precision_loss)]
    pub fn estimate_cost_usd(&self, model_id: &str, usage: TokenUsage) -> f64 {
        match self.lookup(model_id) {
            Some(model) => {
                let input_cost = model.input_cost_per_mtok * usage.input_tokens as f64;
                let output_cost = model.output_cost_per_mtok * usage.output_tokens as f64;
                (input_cost + output_cost) / 1_000_000.0
            }
            None => 0.0,
        }
    }

    /// Returns a model's context window, defaulting to 128,000 tokens when unknown.
    pub fn context_window_for(&self, model_id: &str) -> usize {
        self.lookup(model_id)
            .map_or(DEFAULT_CONTEXT_WINDOW, |model| model.context_window)
    }
}

impl Default for ModelCatalog {
    fn default() -> Self {
        Self::default_catalog()
    }
}

/// Curated description of one OpenAI-compatible provider preset.
///
/// A preset carries only static, non-secret wiring: the canonical provider
/// slug, its default API root, the scoped-secret key holding its API key, and
/// its private-endpoint policy. Credentials are always resolved through the
/// scoped secret store under `api_key_env`; presets never read ambient
/// environment variables directly and never fall back to another provider's
/// key (such as `OPENAI_API_KEY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderPreset {
    /// Canonical lowercase provider slug (`deepseek`, `groq`, `lmstudio`, ...).
    pub id: &'static str,
    /// Human-readable provider label suitable for menus and diagnostics.
    pub display_name: &'static str,
    /// Alternative lowercase lookup names resolved exactly like the canonical id.
    pub aliases: &'static [&'static str],
    /// Default API root used when no `base_url` is configured.
    ///
    /// Remote presets always use HTTPS; only the local-loopback `lmstudio`
    /// preset uses a plaintext `http://127.0.0.1` endpoint.
    pub default_base_url: &'static str,
    /// Scoped-secret key holding this provider's API key.
    pub api_key_env: &'static str,
    /// Model identifier used when none is configured.
    pub default_model: &'static str,
    /// Whether loopback and private-network endpoints are permitted by default.
    ///
    /// `true` only for the local-loopback `lmstudio` preset; every remote
    /// preset keeps the SSRF default of refusing private endpoints unless the
    /// user explicitly opts in through the `allow_private` configuration flag.
    pub allow_private_default: bool,
    /// Whether constructing the provider fails closed when no key is configured.
    pub requires_api_key: bool,
}

/// Curated registry of OpenAI-compatible provider presets.
pub const OPENAI_COMPATIBLE_PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "deepseek",
        display_name: "DeepSeek",
        aliases: &[],
        default_base_url: "https://api.deepseek.com/v1",
        api_key_env: "DEEPSEEK_API_KEY",
        default_model: "deepseek-chat",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "xai",
        display_name: "xAI (Grok)",
        aliases: &["grok"],
        default_base_url: "https://api.x.ai/v1",
        api_key_env: "XAI_API_KEY",
        default_model: "grok-4",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "groq",
        display_name: "Groq",
        aliases: &[],
        default_base_url: "https://api.groq.com/openai/v1",
        api_key_env: "GROQ_API_KEY",
        default_model: "llama-3.3-70b-versatile",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "fireworks",
        display_name: "Fireworks AI",
        aliases: &["fireworks-ai"],
        default_base_url: "https://api.fireworks.ai/inference/v1",
        api_key_env: "FIREWORKS_API_KEY",
        default_model: "accounts/fireworks/models/deepseek-v3",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "deepinfra",
        display_name: "DeepInfra",
        aliases: &[],
        default_base_url: "https://api.deepinfra.com/v1/openai",
        api_key_env: "DEEPINFRA_API_KEY",
        default_model: "meta-llama/Llama-3.3-70B-Instruct",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "together",
        display_name: "Together AI",
        aliases: &["together-ai"],
        default_base_url: "https://api.together.xyz/v1",
        api_key_env: "TOGETHER_API_KEY",
        default_model: "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "huggingface",
        display_name: "Hugging Face",
        aliases: &["hf"],
        default_base_url: "https://router.huggingface.co/v1",
        api_key_env: "HF_TOKEN",
        default_model: "Qwen/Qwen2.5-72B-Instruct",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "alibaba",
        display_name: "Alibaba DashScope",
        aliases: &["dashscope", "qwen"],
        default_base_url: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        api_key_env: "DASHSCOPE_API_KEY",
        default_model: "qwen-plus",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "minimax",
        display_name: "MiniMax",
        aliases: &[],
        default_base_url: "https://api.minimax.io/v1",
        api_key_env: "MINIMAX_API_KEY",
        default_model: "MiniMax-M1",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "zai",
        display_name: "Z.ai (Zhipu)",
        aliases: &["z.ai", "zhipu"],
        default_base_url: "https://api.z.ai/api/paas/v4",
        api_key_env: "ZAI_API_KEY",
        default_model: "glm-4.5",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "ollama-cloud",
        display_name: "Ollama Cloud",
        aliases: &[],
        default_base_url: "https://ollama.com/v1",
        api_key_env: "OLLAMA_API_KEY",
        default_model: "llama3.3",
        allow_private_default: false,
        requires_api_key: true,
    },
    ProviderPreset {
        id: "lmstudio",
        display_name: "LM Studio",
        aliases: &["lm-studio"],
        default_base_url: "http://127.0.0.1:1234/v1",
        api_key_env: "LMSTUDIO_API_KEY",
        default_model: "local-model",
        allow_private_default: true,
        requires_api_key: false,
    },
];

/// Find a provider preset by canonical id or alias, ASCII case-insensitively.
///
/// Surrounding whitespace is ignored. Returns the first preset whose `id` or
/// one of its `aliases` matches the trimmed name.
#[must_use]
pub fn find_provider_preset(name: &str) -> Option<&'static ProviderPreset> {
    let needle = name.trim();
    OPENAI_COMPATIBLE_PRESETS.iter().find(|preset| {
        needle.eq_ignore_ascii_case(preset.id)
            || preset
                .aliases
                .iter()
                .any(|alias| needle.eq_ignore_ascii_case(alias))
    })
}

/// List every curated provider preset in registry order.
#[must_use]
pub const fn list_provider_presets() -> &'static [ProviderPreset] {
    OPENAI_COMPATIBLE_PRESETS
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn preset_registry_ids_are_unique() {
        let presets = list_provider_presets();
        assert_eq!(presets.len(), 12);
        for (index, preset) in presets.iter().enumerate() {
            assert_eq!(preset.id, preset.id.to_ascii_lowercase(), "{}", preset.id);
            assert!(!preset.id.is_empty(), "{}", preset.id);
            for other in &presets[index + 1..] {
                assert_ne!(preset.id, other.id, "duplicate preset id {}", preset.id);
            }
        }
    }

    #[test]
    fn presets_resolve_by_id_and_alias_case_insensitively() {
        for preset in list_provider_presets() {
            for name in [preset.id]
                .into_iter()
                .chain(preset.aliases.iter().copied())
            {
                let padded = format!("  {}  ", name.to_ascii_uppercase());
                let found = find_provider_preset(&padded);
                assert_eq!(
                    found.map(|found| found.id),
                    Some(preset.id),
                    "failed to resolve {name}"
                );
            }
        }
        assert!(find_provider_preset("").is_none());
        assert!(find_provider_preset("   ").is_none());
        assert!(find_provider_preset("not-a-preset").is_none());
        // Built-in router providers are intentionally not presets.
        assert!(find_provider_preset("openai").is_none());
        assert!(find_provider_preset("anthropic").is_none());
        assert!(find_provider_preset("openrouter").is_none());
        assert!(find_provider_preset("nous").is_none());
        assert!(find_provider_preset("compatible").is_none());
        assert!(find_provider_preset("local").is_none());
    }

    #[test]
    fn remote_presets_default_to_https_and_fail_closed() {
        for preset in list_provider_presets() {
            if preset.id == "lmstudio" {
                continue;
            }
            assert!(
                preset.default_base_url.starts_with("https://"),
                "{} must default to an HTTPS base URL",
                preset.id
            );
            assert!(
                !preset.allow_private_default,
                "{} must not allow private endpoints by default",
                preset.id
            );
            assert!(
                preset.requires_api_key,
                "{} must require an API key",
                preset.id
            );
        }
    }

    #[test]
    fn lmstudio_preset_targets_loopback_without_requiring_a_key() {
        let preset = find_provider_preset("lm-studio").unwrap();
        assert_eq!(preset.id, "lmstudio");
        assert_eq!(preset.default_base_url, "http://127.0.0.1:1234/v1");
        assert!(preset.allow_private_default);
        assert!(!preset.requires_api_key);
        assert_eq!(preset.api_key_env, "LMSTUDIO_API_KEY");
        assert_eq!(preset.default_model, "local-model");
    }

    #[test]
    fn preset_default_models_exist_in_the_model_catalog() {
        let catalog = ModelCatalog::default();
        for preset in list_provider_presets() {
            let Some(found) = catalog.lookup(preset.default_model) else {
                panic!("missing catalog entry for {}", preset.default_model);
            };
            assert_eq!(
                found.provider, preset.id,
                "{} default model must be listed under its preset",
                preset.id
            );
        }
    }
}
