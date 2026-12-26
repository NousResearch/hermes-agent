"""Gemini rules Hermes shares with a provider on the native Gemini API: model families, thinking, URLs, output budgets.

Every name loads from Hermes on first use, so importing this module is cheap.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.gemini_model_family import (
        GEMINI_DEFAULT_MAX_OUTPUT_TOKENS,
        build_gemini_thinking_config,
        effective_gemini_max_output_tokens,
        gemini_requires_tool_call_ids,
        gemini_sampling_deprecated,
        gemini_supports_multimodal_tool_responses,
        gemini_uses_thinking_level,
        gemini_version,
        normalize_gemini_thinking_config,
        snake_case_gemini_thinking_config,
        thinking_requests_output_headroom,
    )
    from agent.gemini_urls import (
        DEFAULT_GEMINI_BASE_URL,
        VERTEX_EXPRESS_BASE_URL,
        gemini_accepts_parameters_json_schema,
        is_gemini_openai_compat_base_url,
        is_gemini_studio_base_url,
        is_native_gemini_base_url,
        is_vertex_express_base_url,
        normalize_gemini_base_url,
        normalize_youtube_url,
    )
    from agent.output_budget_timeout import (
        OUTPUT_BUDGET_HOP_TOKENS,
        output_budget_hops,
        output_budget_stale_multiplier,
    )
    from agent.reasoning_effort import (
        bare_gemini_model_id,
        gemini_thinking_config,
        gemini_top_thinking_level,
    )

__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "GEMINI_DEFAULT_MAX_OUTPUT_TOKENS",
    "OUTPUT_BUDGET_HOP_TOKENS",
    "VERTEX_EXPRESS_BASE_URL",
    "bare_gemini_model_id",
    "build_gemini_thinking_config",
    "effective_gemini_max_output_tokens",
    "gemini_accepts_parameters_json_schema",
    "gemini_requires_tool_call_ids",
    "gemini_sampling_deprecated",
    "gemini_supports_multimodal_tool_responses",
    "gemini_thinking_config",
    "gemini_top_thinking_level",
    "gemini_uses_thinking_level",
    "gemini_version",
    "is_gemini_openai_compat_base_url",
    "is_gemini_studio_base_url",
    "is_native_gemini_base_url",
    "is_vertex_express_base_url",
    "normalize_gemini_base_url",
    "normalize_gemini_thinking_config",
    "normalize_youtube_url",
    "output_budget_hops",
    "output_budget_stale_multiplier",
    "snake_case_gemini_thinking_config",
    "thinking_requests_output_headroom",
]

_EXPORTS = {
    "DEFAULT_GEMINI_BASE_URL": "agent.gemini_urls",
    "GEMINI_DEFAULT_MAX_OUTPUT_TOKENS": "agent.gemini_model_family",
    "OUTPUT_BUDGET_HOP_TOKENS": "agent.output_budget_timeout",
    "VERTEX_EXPRESS_BASE_URL": "agent.gemini_urls",
    "bare_gemini_model_id": "agent.reasoning_effort",
    "build_gemini_thinking_config": "agent.gemini_model_family",
    "effective_gemini_max_output_tokens": "agent.gemini_model_family",
    "gemini_accepts_parameters_json_schema": "agent.gemini_urls",
    "gemini_requires_tool_call_ids": "agent.gemini_model_family",
    "gemini_sampling_deprecated": "agent.gemini_model_family",
    "gemini_supports_multimodal_tool_responses": "agent.gemini_model_family",
    "gemini_thinking_config": "agent.reasoning_effort",
    "gemini_top_thinking_level": "agent.reasoning_effort",
    "gemini_uses_thinking_level": "agent.gemini_model_family",
    "gemini_version": "agent.gemini_model_family",
    "is_gemini_openai_compat_base_url": "agent.gemini_urls",
    "is_gemini_studio_base_url": "agent.gemini_urls",
    "is_native_gemini_base_url": "agent.gemini_urls",
    "is_vertex_express_base_url": "agent.gemini_urls",
    "normalize_gemini_base_url": "agent.gemini_urls",
    "normalize_gemini_thinking_config": "agent.gemini_model_family",
    "normalize_youtube_url": "agent.gemini_urls",
    "output_budget_hops": "agent.output_budget_timeout",
    "output_budget_stale_multiplier": "agent.output_budget_timeout",
    "snake_case_gemini_thinking_config": "agent.gemini_model_family",
    "thinking_requests_output_headroom": "agent.gemini_model_family",
}


def __getattr__(name: str) -> object:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
