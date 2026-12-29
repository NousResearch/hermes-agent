"""Custom / Ollama (local) provider profile: any endpoint registered as
provider="custom" (Ollama, vLLM, llama.cpp, GLM-5.2 on ARK, …)."""

from typing import Any
from urllib.parse import urlparse

from agent.reasoning_effort import (
    GROQ_GPT_OSS_EFFORTS,
    OPENAI_COMPAT_WIRE_EFFORTS,
    clamp_effort,
    is_groq_gpt_oss_model,
)
from providers import register_provider
from providers.base import ProviderProfile
from utils import base_url_host_matches


def _looks_like_ollama_endpoint(base_url: str | None) -> bool:
    """True only for explicit Ollama signatures (port 11434 or an ``ollama`` host label).
    ``think`` is Ollama-native; strict hosts (Mistral, Groq) 422 on it, and
    arbitrary localhost may be llama.cpp / vLLM / LM Studio."""
    raw = (base_url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"//{raw}")
    try:  # urlparse raises ValueError on malformed ports ("host:99999"); treat as not-Ollama.
        if parsed.port == 11434:
            return True
    except ValueError:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    return bool(host) and (host == "ollama.com" or host.endswith(".ollama.com") or "ollama" in host.split("."))


def _always_thinks(model: str | None) -> bool:
    """Models that reject ``reasoning_effort: "none"`` (MiniMax-M4 / M3.1-Flash via any OpenAI-compatible host)."""
    return str(model or "").strip().lower().rsplit("/", 1)[-1] in {"minimax-m4", "minimax-m3.1-flash"}


class CustomProfile(ProviderProfile):
    """Custom/Ollama local provider — think=false and num_ctx support."""

    def supported_reasoning_efforts(
        self, model: str | None, base_url: str | None = None
    ) -> tuple[str, ...]:
        """The OpenAI-compat wire set, mirroring this profile's own chat-completions clamp.

        Without this declaration the Responses transport clamps onto the OpenAI
        per-model ladder (``codex_supported_efforts``), where ``max`` is gpt-5.6-only —
        so a custom relay's model had a configured ``max`` silently demoted to
        ``xhigh`` while the same provider over chat-completions forwarded ``max``
        unchanged (#114249). A custom endpoint's vocabulary is undiscoverable, so
        the widest OpenAI-compat set is the honest ceiling; ``ultra`` still clamps
        to ``max`` via the shared ``clamp_effort`` policy.

        Groq's two GPT-OSS models are the one undiscoverable-endpoint exception with a
        known, narrower, model-specific vocabulary (low/medium/high) — declare it here
        too so this path and ``build_api_kwargs_extras`` agree (#121995). Scoped to the
        Groq host as well as the model name: this profile is the single shared instance
        behind every ``custom:<name>`` alias, so a same-named model on an unrelated
        relay (``custom:my-relay``) must not inherit Groq's narrower vocabulary just
        because the model string matches (#121995 review).
        """
        if is_groq_gpt_oss_model(model) and base_url_host_matches(str(base_url or ""), "api.groq.com"):
            return GROQ_GPT_OSS_EFFORTS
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
        # extra_body.think) plus think=False only on Ollama URLs; enabled+effort ->
        # top-level reasoning_effort clamped to the OpenAI-compat wire (GLM/ARK,
        # vLLM and SGLang all top out at "max"; "ultra" verbatim 400s); None ->
        # omit so the server default applies (auxiliary calls without an effort, and
        # the main loop after the route rejected the reasoning field — an unset main
        # effort arrives here already filled by default_reasoning_config). Never emit
        # think=True (Ollama-only flag).
        if reasoning_config and isinstance(reasoning_config, dict):
            effort = (reasoning_config.get("effort") or "").strip().lower()
            if effort == "none" or reasoning_config.get("enabled", True) is False:
                # See #14820. Groq's GPT-OSS family has no "none" in its own
                # low/medium/high vocabulary (400s on anything outside it) — omit the
                # field so the model's own default effort applies, same as the
                # Responses transport does when a route lacks "none" (codex.py).
                if is_groq_gpt_oss_model(ctx.get("model")) and base_url_host_matches(
                    str(ctx.get("base_url") or ""), "api.groq.com"
                ):
                    pass
                else:
                    # MiniMax-M4 / M3.1-Flash always think and 400 on "none", so they get the lowest level.
                    top_level["reasoning_effort"] = "low" if _always_thinks(ctx.get("model")) else "none"
                if _looks_like_ollama_endpoint(ctx.get("base_url")):
                    extra_body["think"] = False
            elif effort and is_groq_gpt_oss_model(ctx.get("model")) and base_url_host_matches(
                str(ctx.get("base_url") or ""), "api.groq.com"
            ):
                # GPT-OSS is Groq's one model family with its own graded reasoning_effort
                # knob (low/medium/high — console.groq.com/docs/reasoning); it 400s on
                # "default" itself, so it must be excluded from the blanket clamp below.
                # clamp_effort() returns an unrecognized level (e.g. "default", a typo)
                # verbatim by design, for providers with genuinely bespoke tiers — but this
                # family's wire vocabulary is exactly GROQ_GPT_OSS_EFFORTS, so anything that
                # escapes clamping still 400s. Re-validate and fall back to the family's
                # floor rather than shipping an out-of-vocabulary value (review on #124103).
                clamped = clamp_effort(effort, GROQ_GPT_OSS_EFFORTS)
                top_level["reasoning_effort"] = (
                    clamped if clamped in GROQ_GPT_OSS_EFFORTS else GROQ_GPT_OSS_EFFORTS[0]
                )
            elif effort and base_url_host_matches(str(ctx.get("base_url") or ""), "api.groq.com"):
                # Groq's OpenAI-compatible wire accepts top-level reasoning_effort only as
                # "none" / "default" for every other model; any graded level 400s (#75089).
                top_level["reasoning_effort"] = "default"
            elif effort:
                top_level["reasoning_effort"] = clamp_effort(effort, OPENAI_COMPAT_WIRE_EFFORTS)
        return extra_body, top_level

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
