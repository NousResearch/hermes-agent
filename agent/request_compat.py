from dataclasses import dataclass
import logging
from typing import Any, Literal
from urllib.parse import urlparse

logger = logging.getLogger(__name__)
_MISSING = object()


def request_compat_inputs(agent: Any, *, profile: Any = _MISSING) -> dict[str, Any]:
    provider = getattr(agent, "provider", "") or ""
    if profile is _MISSING:
        try:
            from providers import get_provider_profile
            profile = get_provider_profile(provider)
        except Exception:  # health: allow BLE001 -- match the builder's profile lookup fallback
            profile = None
    return {"model": getattr(agent, "model", "") or "", "provider": provider,
            "base_url": getattr(agent, "base_url", "") or "", "profile": profile}


@dataclass(frozen=True)
class RequestCompat:
    max_tokens_param: str | None
    system_role: Literal["system", "developer"]
    prompt_cache_key: bool
    unsupported_params: frozenset[str]


def _model_declarations(provider: str, model: str, profile: Any, config=None):
    from agent.models_dev import _explicit_model_override
    capabilities = getattr(profile, "model_capabilities", {}) if profile is not None else {}
    return (capabilities.get(model, {}) if isinstance(capabilities, dict) else {},
            _explicit_model_override(provider, model, config=config))


def _validated_declarations(layers, fields):
    result = {}
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        for key in fields:
            if key not in layer:
                continue
            value = layer[key]
            if key == "max_tokens_param":
                valid = isinstance(value, str) and value in ("max_tokens", "max_completion_tokens")
            elif key == "system_role":
                valid = value in ("system", "developer")
            elif key in ("prompt_cache_key", "stream_usage"):
                valid = isinstance(value, bool)
            else:
                valid = isinstance(value, (list, tuple, set, frozenset)) and all(
                    isinstance(item, str) and bool(item) for item in value)
                if valid:
                    for required in frozenset(value) & {"model", "messages"}:
                        logger.debug("Ignoring required request parameter in unsupported_params: %s", required)
                    value = frozenset(value) - {"model", "messages"}
            if valid:
                result[key] = value
            else:
                logger.debug("Ignoring invalid request compatibility override %s: %r", key, value)
    return result


def stream_usage_policy(agent: Any) -> tuple[bool, bool]:
    from agent.gemini_urls import is_native_gemini_base_url

    inputs = request_compat_inputs(agent)
    fields = _validated_declarations(_model_declarations(inputs["provider"], inputs["model"], inputs["profile"]),
                                      ("stream_usage", "unsupported_params"))
    remove = fields.get("stream_usage") is False or "stream_options" in fields.get("unsupported_params", ())
    add = not remove and not is_native_gemini_base_url(inputs["base_url"]) and not getattr(agent, "_stream_options_unsupported", False)
    return add, remove


def apply_stream_policy(kwargs: dict, agent: Any) -> None:
    add, remove = stream_usage_policy(agent)
    if add:
        kwargs["stream_options"] = {"include_usage": True}
    elif remove:
        kwargs.pop("stream_options", None)


def resolve_request_compat(*, model: str, provider: str = "", base_url: str = "", profile: Any = None,
                           supports_prompt_cache_key: bool = False, config: dict | None = None,
                           role_model: str | None = None) -> RequestCompat:
    """Resolve exact profile model declarations and alias/case-aware user overrides.

    Unsupported params filter optional top-level builder keys; middleware may reintroduce them.
    Stream usage is resolved separately at stream open from the current declarations.
    Matching max_tokens_param, system_role, prompt_cache_key, stream_usage or
    unsupported_params keys take effect even if previously ignored; without these
    declarations, request behavior stays unchanged.
    """
    from agent.prompt_builder import DEVELOPER_ROLE_MODELS

    role_name = role_model if role_model is not None else (model or "").lower()
    role = "developer" if any(p in role_name for p in DEVELOPER_ROLE_MODELS) else "system"
    try:
        cache_host = (urlparse(str(base_url or "").strip()).hostname or "").lower() == "api.openai.com"
    except (TypeError, ValueError):
        cache_host = False
    cache = bool(getattr(profile, "supports_prompt_cache_key", False)) if profile is not None else (
        bool(supports_prompt_cache_key) or cache_host)
    fields = _validated_declarations(_model_declarations(provider, model, profile, config=config),
                                      ("max_tokens_param", "system_role", "prompt_cache_key", "unsupported_params"))
    return RequestCompat(fields.get("max_tokens_param"), fields.get("system_role", role),
                         fields.get("prompt_cache_key", cache), fields.get("unsupported_params", frozenset()))
