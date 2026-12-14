//! Curated model metadata, catalog lookup, and cost estimation.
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
