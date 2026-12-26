"""Unified native multimodal routing mounted onto upstream ``agent.media_input`` and ``agent.models_dev``.

Audio and video capability decisions delegate directly to upstream's ``agent.media_input``
(``lookup_supports_audio`` / ``lookup_supports_video`` / ``decide_media_input_mode``), while
keeping ``andrew/live``'s exclusive Gemini/Anthropic route predicates and native PDF routing
isolated in an upstream-untouched module.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from agent import image_routing as _ir
from agent import media_input as _media_input

logger = logging.getLogger(__name__)

_VALID_MODES = frozenset({"auto", "native", "text"})
_MODE_ALIASES = {"auxiliary": "text"}
_GEMINI_NATIVE_VIDEO_PROVIDERS = frozenset({
    "google", "gemini", "google-gemini", "google-ai-studio", "google-vertex-gemini",
})
_ANTHROPIC_PDF_PROVIDERS = frozenset({"anthropic", "claude", "claude-oauth", "claude-code"})


def _coerce_modality_mode(raw: Any) -> str:
    """Normalize ``agent.<kind>_input_mode`` into ``auto`` | ``native`` | ``text`` (``auxiliary`` aliases ``text``)."""
    mode = raw.strip().lower() if isinstance(raw, str) else ""
    mode = _MODE_ALIASES.get(mode, mode)
    return mode if mode in _VALID_MODES else "auto"


_coerce_video_mode = _coerce_modality_mode
_coerce_audio_mode = _coerce_modality_mode
_coerce_pdf_mode = _coerce_modality_mode


def _scoped_env_value(name: str) -> str:
    """Profile-scoped env lookup (fails closed on UnscopedSecretError per agent/AGENTS.md)."""
    from agent.secret_scope import UnscopedSecretError, get_secret
    try:
        return _ir._clean_str(get_secret(name))
    except UnscopedSecretError:
        return ""


def _explicit_aux_video_override(cfg: Optional[dict[str, Any]]) -> bool:
    """True when the user explicitly configured ``auxiliary.video``, ``auxiliary.vision``,
    or profile-scoped ``AUXILIARY_VIDEO_MODEL`` (ignoring ``auto``/``none``/``off`` sentinels)."""
    if _scoped_env_value("AUXILIARY_VIDEO_MODEL"):
        return True
    _sentinels = ("", "auto", "none", "off", "default")
    aux = _ir._dict_or_empty(_ir._dict_or_empty(cfg).get("auxiliary"))
    for section in ("video", "vision"):
        block = aux.get(section)
        if not isinstance(block, dict):
            continue
        m = _ir._clean_str(block.get("model")).lower()
        p = _ir._clean_str(block.get("provider")).lower()
        u = _ir._clean_str(block.get("base_url"))
        if m not in _sentinels or p not in _sentinels or u:
            return True
    return False


def _entry_base_url(entry: dict[str, Any]) -> str:
    for key in ("base_url", "url", "api"):
        if val := _ir._clean_str(entry.get(key)):
            return val
    return ""


def _provider_base_url_for_video_route(
    cfg: Optional[dict[str, Any]], provider: str, base_url: str = "",
) -> str:
    """Resolve base URL for *provider* without leaking ``cfg['model']['base_url']`` from a different provider."""
    if explicit := _ir._clean_str(base_url):
        return explicit
    p_low = _ir._clean_str(provider).lower()
    if _ir._runtime_main("provider").lower() == p_low and (rt_url := _ir._runtime_main("base_url")):
        return rt_url
    if not isinstance(cfg, dict):
        return ""
    model_cfg = _ir._dict_or_empty(cfg.get("model"))
    cfg_provider = _ir._clean_str(model_cfg.get("provider")).lower()
    if (not cfg_provider or cfg_provider == p_low) and (m_url := _entry_base_url(model_cfg)):
        return m_url
    providers_cfg = _ir._dict_or_empty(cfg.get("providers"))
    names = [provider, p_low]
    if p_low in _GEMINI_NATIVE_VIDEO_PROVIDERS:
        names.extend(("gemini", "google"))
    for name in dict.fromkeys(filter(None, names)):
        if p_url := _entry_base_url(_ir._dict_or_empty(providers_cfg.get(name))):
            return p_url
    for entry in _ir._custom_provider_entries(cfg, (provider, p_low)):
        if c_url := _entry_base_url(entry):
            return c_url
    return ""


def _model_override_provider_keys(
    cfg: dict[str, Any], provider: str, *, requested_provider: str = "",
) -> list[str]:
    p_clean = _ir._clean_str(provider)
    p_low = p_clean.lower()
    req_clean = _ir._clean_str(requested_provider)
    req_low = req_clean.lower()
    canonical = _ir._canonical_provider(p_clean)
    from agent.models_dev import _models_dev_id
    mdev_id = _models_dev_id(canonical or p_low, config=cfg) or ""
    raw_keys: list[str] = []
    for candidate in (req_clean, req_low, p_clean, p_low, canonical, mdev_id):
        if not candidate:
            continue
        raw_keys.append(candidate)
        if candidate.lower().startswith("custom:") and candidate[len("custom:"):]:
            raw_keys.append(candidate[len("custom:"):])
    return list(dict.fromkeys(raw_keys))


def _model_override_modality(
    cfg: Optional[dict[str, Any]],
    provider: str,
    model: str,
    key: str,
    *,
    requested_provider: str = "",
    default_only: bool = False,
) -> Optional[bool]:
    """Read a ``model_overrides`` boolean flag (e.g. ``supports_pdf``) without patching ``models_dev.py``.

    ``default_only=False`` checks explicit per-model entries across all provider aliases (exact, then
    case-insensitive, skipping ``_default``). ``default_only=True`` checks fill-gap ``_default`` entries
    (provider-scoped, then global) for catalog misses only.
    """
    if not isinstance(cfg, dict):
        return None
    overrides = cfg.get("model_overrides")
    if not isinstance(overrides, dict):
        return None
    p_keys = _model_override_provider_keys(cfg, provider, requested_provider=requested_provider)
    if default_only:
        for p_key in p_keys:
            prov_map = overrides.get(p_key)
            if isinstance(prov_map, dict) and isinstance(entry := prov_map.get("_default"), dict) and key in entry:
                coerced = _ir._coerce_capability_bool(entry.get(key))
                if coerced is not None:
                    return coerced
        if isinstance(global_def := overrides.get("_default"), dict) and key in global_def:
            return _ir._coerce_capability_bool(global_def.get(key))
        return None
    m_clean = _ir._clean_str(model)
    m_low = m_clean.lower()
    if not m_clean:
        return None
    for p_key in p_keys:
        prov_map = overrides.get(p_key)
        if not isinstance(prov_map, dict):
            continue
        entry = prov_map.get(m_clean)
        if not isinstance(entry, dict):
            entry = next(
                (
                    val for mid, val in prov_map.items()
                    if isinstance(mid, str) and mid != "_default" and mid.lower() == m_low and isinstance(val, dict)
                ),
                None,
            )
        if isinstance(entry, dict) and key in entry:
            coerced = _ir._coerce_capability_bool(entry.get(key))
            if coerced is not None:
                return coerced
    return None


def _resolve_requested_provider(provider_clean: str, model_clean: str, requested_provider: str) -> str:
    requested_clean = _ir._clean_str(requested_provider)
    if (
        not requested_clean
        and _ir._runtime_main("provider").lower() == provider_clean.lower()
        and _ir._runtime_main("model") == model_clean
    ):
        requested_clean = _ir._runtime_main("requested_provider")
    return requested_clean


def _config_modality_override(
    cfg: Optional[dict[str, Any]],
    provider_clean: str,
    model_clean: str,
    *,
    requested_clean: str,
    canonical: str,
    keys: tuple[str, str],
) -> Optional[bool]:
    """Main-scoped ``model.supports_<kind>``, ``providers.<p>.models.<m>``, and legacy ``custom_providers``."""
    scoped_cfg = _media_input._main_scoped_cfg(cfg, provider_clean, model_clean, requested_clean, keys)
    override = _ir._supports_vision_override(
        scoped_cfg, provider_clean, model_clean, requested_provider=requested_clean, keys=keys,
    )
    if override is not None:
        return override
    if canonical and canonical != provider_clean:
        return _ir._supports_vision_override(
            scoped_cfg, canonical, model_clean, requested_provider=requested_clean, keys=keys,
        )
    return None


def _lookup_supports_pdf(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
    api_mode: str = "",
) -> Optional[bool]:
    """Return True/False when native PDF input capability is known, None if unknown."""
    provider_clean = _ir._clean_str(provider)
    model_clean = _ir._clean_str(model)
    requested_clean = _resolve_requested_provider(provider_clean, model_clean, requested_provider)
    canonical = _ir._canonical_provider(provider_clean)

    override = _config_modality_override(
        cfg, provider_clean, model_clean,
        requested_clean=requested_clean, canonical=canonical, keys=("supports_pdf", "pdf"),
    )
    if override is not None:
        return override
    mo_override = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_pdf", requested_provider=requested_clean,
    )
    if mo_override is not None:
        return mo_override
    if canonical and model_clean:
        lookup_model = model_clean
        if canonical == "openai-codex":
            from agent.model_metadata import strip_codex_context_variant_suffix
            lookup_model = strip_codex_context_variant_suffix(model_clean) or model_clean
        from agent.models_dev import get_model_info
        try:
            info = get_model_info(canonical, lookup_model, allow_network=allow_network)
        except (ImportError, OSError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            logger.debug("native_media_routing: pdf lookup failed for %s:%s — %s", provider_clean, model_clean, exc)
            info = None
        if info is not None:
            return info.supports_pdf()
    mo_default = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_pdf", requested_provider=requested_clean, default_only=True,
    )
    if mo_default is not None:
        return mo_default
    if (
        _is_native_gemini_user_media_route(provider_clean, model_clean, cfg, base_url=base_url)
        or _is_native_anthropic_pdf_route(provider_clean, model_clean, base_url=base_url, api_mode=api_mode)
    ):
        return True
    return None


def _lookup_supports_video(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> Optional[bool]:
    """Delegate video capability lookup to upstream ``agent.media_input.lookup_supports_video``
    with explicit config/model_overrides precedence and native Gemini fallback on catalog miss."""
    del allow_network  # upstream get_model_info defaults to allow_network=False (hot path)
    provider_clean = _ir._clean_str(provider)
    model_clean = _ir._clean_str(model)
    requested_clean = _resolve_requested_provider(provider_clean, model_clean, requested_provider)
    canonical = _ir._canonical_provider(provider_clean)

    override = _config_modality_override(
        cfg, provider_clean, model_clean,
        requested_clean=requested_clean, canonical=canonical, keys=("supports_video", "video"),
    )
    if override is not None:
        return override
    mo_override = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_video", requested_provider=requested_clean,
    )
    if mo_override is not None:
        return mo_override
    verdict = _media_input.lookup_supports_video(provider_clean, model_clean, cfg, requested_provider=requested_clean)
    if verdict is not None:
        return verdict
    mo_default = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_video", requested_provider=requested_clean, default_only=True,
    )
    if mo_default is not None:
        return mo_default
    if _is_native_gemini_user_media_route(provider_clean, model_clean, cfg, base_url=base_url):
        return True
    return None


def _lookup_supports_audio(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
) -> Optional[bool]:
    """Delegate audio capability lookup to upstream ``agent.media_input.lookup_supports_audio``
    with explicit config/model_overrides precedence and native Gemini fallback on catalog miss."""
    del allow_network
    provider_clean = _ir._clean_str(provider)
    model_clean = _ir._clean_str(model)
    requested_clean = _resolve_requested_provider(provider_clean, model_clean, requested_provider)
    canonical = _ir._canonical_provider(provider_clean)

    override = _config_modality_override(
        cfg, provider_clean, model_clean,
        requested_clean=requested_clean, canonical=canonical, keys=("supports_audio", "audio"),
    )
    if override is not None:
        return override
    mo_override = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_audio", requested_provider=requested_clean,
    )
    if mo_override is not None:
        return mo_override
    verdict = _media_input.lookup_supports_audio(provider_clean, model_clean, cfg, requested_provider=requested_clean)
    if verdict is not None:
        return verdict
    mo_default = _model_override_modality(
        cfg, provider_clean, model_clean, "supports_audio", requested_provider=requested_clean, default_only=True,
    )
    if mo_default is not None:
        return mo_default
    if _is_native_gemini_user_media_route(provider_clean, model_clean, cfg, base_url=base_url):
        return True
    return None


def is_native_gemini_video_route(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
) -> bool:
    """True when the active route speaks native Gemini REST/Interactions and the model supports multimodal tool parts."""
    p = _ir._clean_str(provider).lower()
    m = _ir._clean_str(model)
    if not p or not m:
        return False
    from providers import routed_model_rejects_vision_tool_messages
    if routed_model_rejects_vision_tool_messages(p, m):
        return False
    from agent.gemini_model_family import gemini_supports_multimodal_tool_responses
    from agent.gemini_urls import is_native_gemini_base_url
    if not gemini_supports_multimodal_tool_responses(m):
        return False
    resolved_url = _provider_base_url_for_video_route(cfg, p, base_url=base_url)
    if resolved_url:
        return is_native_gemini_base_url(resolved_url)
    return p in _GEMINI_NATIVE_VIDEO_PROVIDERS


def _is_native_gemini_user_media_route(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
) -> bool:
    """True when the route speaks native Gemini REST/Interactions for user-turn media (including Gemini 2.5+)."""
    p = _ir._clean_str(provider).lower()
    m = _ir._clean_str(model)
    if not p or not m:
        return False
    from agent.gemini_urls import is_native_gemini_base_url
    resolved_url = _provider_base_url_for_video_route(cfg, p, base_url=base_url)
    if resolved_url:
        return is_native_gemini_base_url(resolved_url)
    return p in _GEMINI_NATIVE_VIDEO_PROVIDERS


def _is_native_anthropic_pdf_route(
    provider: str,
    model: str,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """True only for genuine Anthropic / AnthropicBedrock Messages routes (never MiniMax or arbitrary proxies)."""
    if not _ir._clean_str(model):
        return False
    p = _ir._clean_str(provider).lower()
    clean_url = _ir._clean_str(base_url)
    if p in _ANTHROPIC_PDF_PROVIDERS:
        if api_mode and api_mode != "anthropic_messages":
            return False
        if clean_url:
            from utils import base_url_host_matches
            return base_url_host_matches(clean_url, "api.anthropic.com")
        return True
    if p == "bedrock" and api_mode == "anthropic_messages":
        return True
    if api_mode == "anthropic_messages" and clean_url:
        from utils import base_url_host_matches
        return base_url_host_matches(clean_url, "api.anthropic.com")
    return False


def supports_video_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts video media inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def supports_audio_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native audio inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def supports_pdf_in_tool_results(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native PDF documents inside tool-result messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return is_native_gemini_video_route(provider, model, cfg, base_url=base_url)


def supports_video_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native video inside user-turn messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def supports_audio_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native audio inside user-turn messages."""
    if api_mode in ("anthropic_messages", "bedrock_converse", "codex_responses"):
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def supports_pdf_in_user_turns(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]] = None,
    *,
    base_url: str = "",
    api_mode: str = "",
) -> bool:
    """Whether provider+model accepts native PDF documents inside user-turn messages."""
    if api_mode in ("bedrock_converse", "codex_responses"):
        return False
    if _is_native_anthropic_pdf_route(provider, model, base_url=base_url, api_mode=api_mode):
        return True
    if api_mode == "anthropic_messages":
        return False
    return _is_native_gemini_user_media_route(provider, model, cfg, base_url=base_url)


def decide_video_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
    api_mode: str = "",
) -> str:
    """Return ``"native"`` or ``"text"`` for video input routing (``"auxiliary"`` coerces to ``"text"``)."""
    del api_mode
    mode_cfg = _coerce_video_mode(_ir._dict_or_empty(_ir._dict_or_empty(cfg).get("agent")).get("video_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    if _explicit_aux_video_override(cfg):
        return "text"
    return (
        "native"
        if _lookup_supports_video(
            provider, model, cfg, requested_provider=requested_provider, allow_network=allow_network, base_url=base_url,
        ) is True
        else "text"
    )


def decide_audio_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
    api_mode: str = "",
) -> str:
    """Return ``"native"`` or ``"text"`` for audio input routing (``"auxiliary"`` coerces to ``"text"``)."""
    del api_mode
    mode_cfg = _coerce_audio_mode(_ir._dict_or_empty(_ir._dict_or_empty(cfg).get("agent")).get("audio_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    return (
        "native"
        if _lookup_supports_audio(
            provider, model, cfg, requested_provider=requested_provider, allow_network=allow_network, base_url=base_url,
        ) is True
        else "text"
    )


def decide_pdf_input_mode(
    provider: str,
    model: str,
    cfg: Optional[dict[str, Any]],
    *,
    requested_provider: str = "",
    allow_network: bool = True,
    base_url: str = "",
    api_mode: str = "",
) -> str:
    """Return ``"native"`` or ``"text"`` for PDF document routing."""
    mode_cfg = _coerce_pdf_mode(_ir._dict_or_empty(_ir._dict_or_empty(cfg).get("agent")).get("pdf_input_mode"))
    if mode_cfg != "auto":
        return mode_cfg
    return (
        "native"
        if _lookup_supports_pdf(
            provider,
            model,
            cfg,
            requested_provider=requested_provider,
            allow_network=allow_network,
            base_url=base_url,
            api_mode=api_mode,
        ) is True
        else "text"
    )


__all__ = [
    "_coerce_audio_mode",
    "_coerce_pdf_mode",
    "_coerce_video_mode",
    "_is_native_anthropic_pdf_route",
    "_is_native_gemini_user_media_route",
    "_lookup_supports_audio",
    "_lookup_supports_pdf",
    "_lookup_supports_video",
    "decide_audio_input_mode",
    "decide_pdf_input_mode",
    "decide_video_input_mode",
    "is_native_gemini_video_route",
    "supports_audio_in_tool_results",
    "supports_audio_in_user_turns",
    "supports_pdf_in_tool_results",
    "supports_pdf_in_user_turns",
    "supports_video_in_tool_results",
    "supports_video_in_user_turns",
]
