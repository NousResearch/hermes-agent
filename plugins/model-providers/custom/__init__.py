"""Custom / Ollama (local) provider profile: any endpoint registered as
provider="custom" (Ollama, vLLM, llama.cpp, GLM-5.2 on ARK, …)."""

import logging
from typing import Any

from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS, clamp_effort
from providers import register_provider
from providers.base import ProviderProfile, is_ollama_endpoint
from utils import base_url_host_matches


def _always_thinks(model: str | None) -> bool:
    """Models that reject ``reasoning_effort: "none"`` (MiniMax-M4 / M3.1-Flash via any OpenAI-compatible host)."""
    return str(model or "").strip().lower().rsplit("/", 1)[-1] in {"minimax-m4", "minimax-m3.1-flash"}


class CustomProfile(ProviderProfile):
    """Custom/Ollama local provider — think=false and num_ctx support."""

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        """The OpenAI-compat wire set, mirroring this profile's own chat-completions clamp.

        Without this declaration the Responses transport clamps onto the OpenAI
        per-model ladder (``codex_supported_efforts``), where ``max`` is gpt-5.6-only —
        so a custom relay's model had a configured ``max`` silently demoted to
        ``xhigh`` while the same provider over chat-completions forwarded ``max``
        unchanged (#114249). A custom endpoint's vocabulary is undiscoverable, so
        the widest OpenAI-compat set is the honest ceiling; ``ultra`` still clamps
        to ``max`` via the shared ``clamp_effort`` policy.
        """
        return OPENAI_COMPAT_WIRE_EFFORTS

    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        """Unset ``agent.reasoning_effort`` → ``medium``, as on the Nous / OpenRouter profiles.

        Leaving the field off lets the endpoint's own default apply, and for a hosted reasoning
        model that default can be its ceiling: kimi-k3 behind an OpenAI-compatible relay defaults
        to ``max`` — 3x the reasoning tokens and ~3x the latency of medium. The agent skips this
        default for models the catalog marks non-reasoning (``agent.reasoning_params``).
        """
        return {"enabled": True, "effort": "medium"}

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, ollama_num_ctx: int | None = None, **ctx: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        extra_body: dict[str, Any] = {}
        top_level: dict[str, Any] = {}
        if ollama_num_ctx:
            extra_body["options"] = {"num_ctx": ollama_num_ctx}
        # disabled -> top-level reasoning_effort="none" (Ollama's /v1 ignores
        # extra_body.think) plus a per-model thinking_field / thinking_subkey
        # override when configured, or think=False only on Ollama URLs;
        # enabled+effort -> top-level reasoning_effort clamped to the
        # OpenAI-compat wire (GLM/ARK, vLLM and SGLang all top out at "max";
        # "ultra" verbatim 400s); None -> omit so the server default applies
        # (auxiliary calls without an effort, and the main loop after the route
        # rejected the reasoning field — an unset main effort arrives here
        # already filled by default_reasoning_config). Never emit think=True
        # (Ollama-only flag).
        if reasoning_config and isinstance(reasoning_config, dict):
            effort = (reasoning_config.get("effort") or "").strip().lower()
            if effort == "none" or reasoning_config.get("enabled", True) is False:
                # See #14820. MiniMax-M4 / M3.1-Flash always think and 400 on "none", so they get the lowest level.
                top_level["reasoning_effort"] = "low" if _always_thinks(ctx.get("model")) else "none"
                self._emit_thinking_disabled(extra_body, ctx.get("model"), ctx.get("base_url"))
            elif effort and base_url_host_matches(str(ctx.get("base_url") or ""), "api.groq.com"):
                # Groq's OpenAI-compatible wire accepts top-level reasoning_effort only as
                # "none" / "default"; any graded level ("medium", "high") 400s (#75089).
                top_level["reasoning_effort"] = "default"
            elif effort:
                top_level["reasoning_effort"] = clamp_effort(effort, OPENAI_COMPAT_WIRE_EFFORTS)
        return extra_body, top_level

    @staticmethod
    def _emit_thinking_disabled(
        extra_body: dict[str, Any],
        model: str | None,
        base_url: str | None,
    ) -> None:
        """Set the thinking-off field in *extra_body*.

        Uses a per-model ``thinking_field`` / ``thinking_subkey`` override when
        configured (e.g. ``chat_template_kwargs.enable_thinking`` for Qwen on
        oMLX); otherwise emits ``think=False`` only on Ollama endpoints because
        strict hosts (Mistral, Groq) 422 on it.
        """
        thinking_cfg = None
        if model and base_url:
            try:
                from hermes_cli.config import get_custom_provider_thinking_field
                thinking_cfg = get_custom_provider_thinking_field(model, base_url)
            except Exception:
                logging.getLogger(__name__).debug(
                    "custom provider thinking field lookup failed for %s", model, exc_info=True
                )

        if thinking_cfg:
            field = thinking_cfg["field"]
            subkey = thinking_cfg.get("subkey")
            if subkey:
                nested = extra_body.get(field)
                merged = dict(nested) if isinstance(nested, dict) else {}
                merged[subkey] = False
                extra_body[field] = merged
            else:
                extra_body[field] = False
        elif is_ollama_endpoint(base_url):
            # ``think`` is Ollama-native; strict hosts (Mistral, Groq) 422 on it.
            extra_body["think"] = False

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """base_url is user-configured; fetch only if set."""
        if not (base_url or self.base_url):
            return None
        return super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)


custom = CustomProfile(
    name="custom", aliases=("ollama", "local", "vllm", "llamacpp", "llama.cpp", "llama-cpp"),
    env_vars=(),  # No fixed key — custom endpoint
    base_url="",  # User-configured
    # An arbitrary client ceiling can exceed a local server's actual output limit.
    # The endpoint owns its generation default.
    relay_aware_catalog=True,  # _custom_catalog lists the configured endpoint itself
)

register_provider(custom)
