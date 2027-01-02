"""Canonical reasoning-effort vocabulary and wire clamping.

Hermes' internal effort ladder (``VALID_REASONING_EFFORTS`` plus ``none``) is wider than any
single provider wire accepts; hand-rolled per-transport maps leaked new levels (``ultra``) to
wires that 400 and inverted the ladder (unknown → weak default). Single source of truth:
:data:`EFFORT_LADDER` (low→high), :func:`clamp_effort` (verbatim if supported, else the
nearest WEAKER level; only when nothing weaker exists the weakest supported), and named
wire-vocabulary constants so call sites declare data. Rules: wire shape stays local, only the
vocabulary math lives here; unset stays unset (never invent an effort); when a provider
rejects a level fix its declared set, never a predicate.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

#: Matches ``k3`` as a delimited token (``k3``, ``k3-256k``, ``kimi-k3-cot``), never K2-era names (``kimi-k2.6``).
# From #76427 by @ruizanthony.
_KIMI_K3_SLUG_RE = re.compile(r"(?:^|[^a-z0-9])k3(?:[^a-z0-9]|$)")

# Canonical low→high ordering for nearest-level clamping. Includes "none" so an explicit
# disable can be clamped when a provider publishes it as a level. ``ultra`` (the Codex product
# tier) and ``persistent`` (long-running GPT-6.3 Astra mode) are Hermes-internal: no standard
# fixed-effort wire set accepts them verbatim, so every declared fixed-effort set stops at ``max``.
EFFORT_LADDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")

#: Widest OpenAI-compatible wire vocabulary (OpenRouter, Nous Portal).
OPENAI_COMPAT_WIRE_EFFORTS: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: OpenAI/Codex Responses per model generation (live-verified): ``minimal`` is rejected by
#: both (clamps to low); ``max`` is gpt-5.6 / gpt-6-tier only (legacy = 5.5 and older).
CODEX_GPT56_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh", "max")
CODEX_LEGACY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "xhigh")
# GPT-6 Astra is account-gated and its Responses API accepts no disable/minimal
# wire level; callers normalize those requests to ``low`` at the transport boundary.
CODEX_ASTRA_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
ASTRA_MODEL_IDS: frozenset[str] = frozenset({"gpt-6-astra", "gpt-6-astra-900k"})
GPT62_MODEL_IDS: frozenset[str] = frozenset({"gpt-6.2-astra", "gpt-6.2-sol"})
GPT63_ASTRA_MODEL_IDS: frozenset[str] = frozenset({"gpt-6.3-astra"})
#: GPT-6 Sol/Luna and GPT-6.1 Terra (the 5.6 successors; ``-pro``/``-900k``/dated snapshots share the
#: prefix). 6.1 Terra takes ``none`` AND ``max`` (model page + live Responses API, 2026-10-27).
GPT6_TIER_PREFIXES: tuple[str, ...] = ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra")
#: GPT-6.1 Sol takes Astra's ``low..max`` ladder (``none`` 400s, live 2026-09-29) without Astra's
#: account gating, so it stays in the static catalogs.
NO_DISABLE_TIER_PREFIXES: tuple[str, ...] = ("gpt-6.1-sol",)
DAYBREAK_MODEL_IDS: frozenset[str] = frozenset(
    {"gpt-daybreak-blue-latest", "gpt-daybreak-blue-latest-900k"}
)

#: xAI Responses — Grok 4.6+ accepts xhigh; older Grok tops out at high.
XAI_GROK46_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
XAI_LEGACY_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
#: Grok after 4.7 reaches max (grok-5-beta: documented, and low/xhigh/max accepted live 2027-01-01).
XAI_GROK5_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
#: Grok 4.7 and later: only a chosen effort is sent. Unset keeps the model's own default (``high`` on 4.7,
#: ``medium`` on 5), and a rejected level is retried without the field (#121796).
#: Levels per model: docs.grok.com/developers/model-capabilities/text/reasoning.
#: One minor digit under 4: grok-4.20 predates grok-4.3 and rejects the field, as non-reasoning variants do.
_GROK_CHOSEN_EFFORT_RE = re.compile(r"grok-(?:4\.[7-9]|[5-9](?:\.\d+)?)(?:-(?!.*non-?reasoning)|$)")

#: Actual Computer relays (SGLang/vLLM).
ACTUAL_RELAY_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "max")

#: Moonshot/Kimi K3 (server default high) vs K2-era models. K3 quirks: ``high`` is K3's
#: positional middle AND server default, so ``medium`` rounds to it rather than down to
#: ``low``; ``xhigh`` rounds up to ``max`` (K3's top tier).
KIMI_K3_EFFORTS: tuple[str, ...] = ("low", "high", "max")
KIMI_K2_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
KIMI_K3_OVERRIDES: dict[str, str] = {"medium": "high", "xhigh": "max"}

#: OpenCode "Ox Alpha" (x-preview-f-free): thinking cannot be disabled and the wire accepts
#: exactly low/high/max (medium/none/xhigh 400); xhigh rounds up.
OX_ALPHA_EFFORTS: tuple[str, ...] = ("low", "high", "max")
OX_ALPHA_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Tencent TokenHub / Nebius Token Factory / Upstage Solar: plain three-level knobs.
TOKENHUB_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
NEBIUS_EFFORTS: tuple[str, ...] = ("low", "medium", "high")
SOLAR_EFFORTS: tuple[str, ...] = ("low", "medium", "high")

#: GLM-5.2 native knob: exactly ``high`` (its minimum thinking level) and ``max``; GLM-5.3
#: widens it to a graded scale (live-verified, monotonic). ``xhigh`` requests the top tier.
GLM52_EFFORTS: tuple[str, ...] = ("high", "max")
GLM52_OVERRIDES: dict[str, str] = {"xhigh": "max"}
# : GLM-5.3 widens the knob to a graded low/medium/high/max scale — verified : live on
# api.z.ai/api/coding/paas/v4 (issue #91789, 2026-08-21): every : level accepted with monotonic
# reasoning-token scaling (low=4, medium=11, : high=98, max=125 on the probe prompt).
GLM53_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "max")
GLM53_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: DeepSeek V4 OpenAI-compat endpoint; ``xhigh`` requests the top tier.
DEEPSEEK_V4_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "max")
DEEPSEEK_V4_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Ollama Cloud /v1/chat/completions: rejects ``minimal`` with HTTP 400.
OLLAMA_CLOUD_EFFORTS: tuple[str, ...] = ("none", "low", "medium", "high", "max")
OLLAMA_CLOUD_OVERRIDES: dict[str, str] = {"xhigh": "max"}

#: Meta Model API (Muse): rejects ``none``.
META_AI_EFFORTS: tuple[str, ...] = ("minimal", "low", "medium", "high", "xhigh")

#: Gemini 4 (``gemini-4-argon``) ``thinkingLevel``: thinking cannot be disabled, ``minimal`` and
#: ``thinkingBudget`` 400 (live on Vertex global, 2026-10-13).
GEMINI4_THINKING_LEVELS: tuple[str, ...] = ("low", "medium", "high")
#: Gemini 4+ models that accept the ``xhigh`` level (Argon and Carbon answer 400 to it), on AI Studio and Vertex.
GEMINI4_XHIGH_MODELS: tuple[str, ...] = ("gemini-4-hydrogen", "gemini-4-neon", "gemini-helium", "gemini-4-helium")


def gemini_top_thinking_level(model: Optional[str], reasoning_config: object, thinking_config: dict) -> dict:
    """``thinking_config`` with ``xhigh`` for the efforts above ``high`` on the models that take it (the shared
    Gemini 4+ mapping stops at ``high``). The gemini and vertex profiles both apply it before shaping the wire."""
    name = bare_gemini_model_id(model).lower()
    effort = str(reasoning_config.get("effort") or "").strip().lower() if isinstance(reasoning_config, dict) else ""
    above_high = effort in EFFORT_LADDER and EFFORT_LADDER.index(effort) >= EFFORT_LADDER.index("xhigh")
    if name.startswith(GEMINI4_XHIGH_MODELS) and above_high and thinking_config.get("thinkingLevel") == "high":
        return {**thinking_config, "thinkingLevel": "xhigh"}
    return thinking_config


def bare_gemini_model_id(model: Optional[str]) -> str:
    """Strip Gemini's own provider prefix from an aggregator-style model id. The native Gemini client puts
    this id in the request URL, so thinking rules keyed on the model must see the same one. Import-light
    (no HTTP stack), for provider plugins that load before the app's HTTP client."""
    name = (model or "").strip()
    for prefix in ("google/", "gemini/"):
        if name.lower().startswith(prefix):
            return name[len(prefix):].strip() or name
    return name


def gemini_thinking_config(model: Optional[str], reasoning_config: object) -> Optional[dict]:
    """Native Gemini ``thinkingConfig`` (camelCase) for a Hermes reasoning config, or ``None`` when the model
    takes no such field or no reasoning config is set. Published for provider plugins on the native Gemini
    wire: the shared effort mapping plus the ``xhigh`` lift, keyed on :func:`bare_gemini_model_id` (the id
    the native client sends); the caller picks the request format."""
    from agent.gemini_model_family import build_gemini_thinking_config

    bare = bare_gemini_model_id(model)
    raw = build_gemini_thinking_config(bare, reasoning_config if isinstance(reasoning_config, dict) else None)
    return gemini_top_thinking_level(bare, reasoning_config, raw) if raw else None


def is_gpt6_family(model: Optional[str]) -> bool:
    """Any GPT-6.x name, deployment names such as ``gpt-6_prod`` included, with or without ``vendor/``. A name
    running straight on (``gpt-6o``, ``gpt-6clone``, ``gpt-60``) is another model."""
    return re.match(r"gpt-6(?![a-z0-9])", (model or "").strip().lower().rsplit("/", 1)[-1]) is not None


def is_astra_model(model: Optional[str]) -> bool:
    """``gpt-6-astra`` or its Hermes-side ``-900k`` picker alias, with or without a ``vendor/`` prefix.
    The single home for the slug set: picker gating, effort vocabulary and the request sanitizer all
    key off it, so a new Astra alias is one edit."""
    return (model or "").strip().lower().rsplit("/", 1)[-1] in ASTRA_MODEL_IDS


def is_gpt62_model(model: Optional[str]) -> bool:
    """A GPT-6.2 wire slug or its Hermes-side ``-900k`` picker alias, with or without ``vendor/``.
    Request-contract checks key off this; pricing keys off the wire slugs in ``GPT62_MODEL_IDS``."""
    return (model or "").strip().lower().rsplit("/", 1)[-1].removesuffix("-900k") in GPT62_MODEL_IDS


def is_gpt63_astra_model(model: Optional[str]) -> bool:
    """``gpt-6.3-astra`` or its Hermes-side ``-900k`` picker alias, with or without ``vendor/``."""
    return (model or "").strip().lower().rsplit("/", 1)[-1].removesuffix("-900k") in GPT63_ASTRA_MODEL_IDS


def model_supports_persistent_reasoning(model: Optional[str]) -> bool:
    """Whether ``model`` supports OpenAI/Codex Persistent reasoning mode."""
    return is_gpt63_astra_model(model)


_PUBLIC_OPENAI_RESPONSES_HOSTS: frozenset[str] = frozenset({
    "api.openai.com", "us.api.openai.com", "eu.api.openai.com",
})


def route_supports_persistent_reasoning(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> bool:
    """Whether ``(provider, model, api_mode, base_url)`` accepts Persistent reasoning mode
    (GPT-6.3 Astra on official OpenAI Responses API or Codex OAuth / app-server routes)."""
    if not model_supports_persistent_reasoning(model):
        return False
    mode = (api_mode or "").strip().lower()
    if mode and mode not in {"codex_responses", "codex_app_server", "auto", "hermes", "default"}:
        return False
    from agent.codex_headers import is_official_codex_base_url
    from utils import base_url_hostname

    prov = (provider or "").strip().lower()
    url = str(base_url or "").strip()
    host = base_url_hostname(url).lower() if url else ""
    if prov == "openai-codex":
        return not url or is_official_codex_base_url(url)
    if prov in {"openai", "openai-api"}:
        return not url or host in _PUBLIC_OPENAI_RESPONSES_HOSTS
    if not prov or prov == "custom":
        return bool(url) and (is_official_codex_base_url(url) or host in _PUBLIC_OPENAI_RESPONSES_HOSTS)
    return False


#: Older OpenAI reasoning models whose ladder is narrower than ``CODEX_LEGACY_EFFORTS`` (api.openai.com
#: "Supported values are: …", live 2026-11-04; cline/cline#15489). Bare ids and dated snapshots only:
#: ``-codex`` variants keep the legacy ladder (xhigh launched on gpt-5.1-codex-max).
_DATED = r"(?:-\d{4}-\d{2}-\d{2})?$"
OPENAI_NARROW_LADDERS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"^gpt-5(?:-mini|-nano)?" + _DATED), ("minimal", "low", "medium", "high")),
    (re.compile(r"^gpt-5-pro" + _DATED), ("high",)),
    (re.compile(r"^gpt-5\.1" + _DATED), ("none", "low", "medium", "high")),
    (re.compile(r"^gpt-5\.[2-5]-pro" + _DATED), ("medium", "high", "xhigh")),
    (re.compile(r"^o3(?:-pro)?" + _DATED), ("low", "medium", "high")),
)


def codex_supported_efforts(model: Optional[str]) -> tuple[str, ...]:
    """Supported effort set for an OpenAI/Codex Responses model."""
    bare = (model or "").strip().lower().rsplit("/", 1)[-1]
    if (
        is_astra_model(model)
        or is_gpt62_model(model)
        or is_gpt63_astra_model(model)
        or bare.startswith(NO_DISABLE_TIER_PREFIXES)
    ):
        return CODEX_ASTRA_EFFORTS
    if "gpt-5.6" in bare or bare.startswith(GPT6_TIER_PREFIXES) or bare in DAYBREAK_MODEL_IDS:
        return CODEX_GPT56_EFFORTS
    return openai_narrow_ladder(bare) or CODEX_LEGACY_EFFORTS


def openai_narrow_ladder(model: Optional[str]) -> Optional[tuple[str, ...]]:
    """The live-verified ladder of an older OpenAI model narrower than the legacy set, else None."""
    bare = (model or "").strip().lower().rsplit("/", 1)[-1]
    return next((ladder for pattern, ladder in OPENAI_NARROW_LADDERS if pattern.match(bare)), None)


def grok_chosen_efforts(model: Optional[str]) -> tuple[str, ...]:
    """Levels a Grok 4.7+ or 5+ id (``vendor/`` stripped) takes for a chosen effort; empty for any other model.
    Kept apart from ``is_grok_46_family``, which also gates Priority Processing."""
    name = (model or "").strip().lower().replace("_", "-").rsplit("/", 1)[-1]
    if not _GROK_CHOSEN_EFFORT_RE.match(name):
        return ()
    return XAI_GROK46_EFFORTS if name.startswith("grok-4.7") else XAI_GROK5_EFFORTS


def kimi_supported_efforts(model: Optional[str]) -> tuple[str, ...]:
    """Supported effort set for a Moonshot/Kimi slug (bare ``k3``, ``k3-256k``, ``kimi-k3*`` → K3).

    K3 is served as the bare slug ``k3``, plan variants like ``k3-256k``, and the ``kimi-k3*`` aliases; its
    documented set is low/high/max. Everything earlier speaks low/medium/high. Boundary-matched so K2-era
    names (``kimi-k2.6``) never match (detection regex from #76427 by @ruizanthony).
    """
    m = (model or "").strip().lower().split("/")[-1]
    return KIMI_K3_EFFORTS if _KIMI_K3_SLUG_RE.search(m) else KIMI_K2_EFFORTS


def clamp_effort(
    effort: Optional[str], supported: Optional[Sequence[str]], overrides: Optional[dict[str, str]] = None,
) -> Optional[str]:
    """Clamp a requested reasoning effort onto a wire's supported levels.

    ``overrides`` (a declared vendor mapping, e.g. Kimi K3 ``medium → high``) is consulted
    first. Otherwise the request passes through unchanged when it is supported, when the
    supported set is unknown/empty, or when it isn't a recognized ladder level (custom
    providers may use bespoke names). Else the **nearest weaker** supported level is returned
    so a clamp never escalates cost; when nothing weaker exists, the weakest supported level
    (the provider's floor is the closest honest match). Monotonic: a stronger request never
    resolves weaker than a weaker request would.
    """
    requested = str(effort or "").strip().lower()
    if not requested or not supported:
        return effort
    supported_norm = [lvl for lvl in (str(s).strip().lower() for s in supported) if lvl in EFFORT_LADDER]
    if not supported_norm or requested in supported_norm:
        return effort
    if overrides and overrides.get(requested) in supported_norm:
        return overrides[requested]
    if requested not in EFFORT_LADDER:
        return effort
    # "none" disables reasoning — never a degradation target for an enabled ask
    # (clamping "minimal" to "none" would silently switch thinking off).
    candidates = [level for level in supported_norm if level != "none"]
    if not candidates:
        return effort
    requested_idx = EFFORT_LADDER.index(requested)
    below = [level for level in candidates if EFFORT_LADDER.index(level) < requested_idx]
    return max(below, key=EFFORT_LADDER.index) if below else min(candidates, key=EFFORT_LADDER.index)


def _normalize_declared_efforts(raw: Any) -> tuple[str, ...]:
    """Declared levels normalized onto the canonical ladder: lowercase, deduped, order kept.

    Entries outside the wire vocabulary (:data:`OPENAI_COMPAT_WIRE_EFFORTS`) are ignored: a typo, or
    Hermes-internal ``ultra``, must never become a wire level.
    """
    if not isinstance(raw, (list, tuple)):
        return ()
    seen: set[str] = set()
    levels: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        level = item.strip().lower()
        if level in OPENAI_COMPAT_WIRE_EFFORTS and level not in seen:
            seen.add(level)
            levels.append(level)
    return tuple(levels)


def _declared_model_efforts(entry: dict[str, Any], model: str) -> tuple[str, ...]:
    """``models.<model>.reasoning_efforts`` of one normalized provider entry, or ``()``."""
    models = entry.get("models")
    if not isinstance(models, dict):
        return ()
    model_cfg = models.get(model)
    if not isinstance(model_cfg, dict):
        target = model.strip().lower()
        model_cfg = next(
            (cfg for key, cfg in models.items()
             if str(key).strip().lower() == target and isinstance(cfg, dict)),
            None,
        )
    if not isinstance(model_cfg, dict):
        return ()
    return _normalize_declared_efforts(model_cfg.get("reasoning_efforts"))


def effort_declaring_entries(
    provider: Optional[str], base_url: Optional[str], config: Optional[dict[str, Any]] = None,
    compatible: Optional[list[dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """The route's provider entries that declare ``reasoning_efforts`` for any model.

    The part of :func:`declared_reasoning_efforts` that does not depend on the model, for a caller
    that asks about many models of one route. *compatible*: ``get_compatible_custom_providers`` of
    the same config, when the caller also asks about many routes.
    """
    from hermes_cli.config import get_compatible_custom_providers, load_config_readonly

    cfg = config if config is not None else load_config_readonly()
    entries = compatible if compatible is not None else get_compatible_custom_providers(cfg)
    if base_url:
        from hermes_cli.config_providers import _entries_for_route

        entries = list(_entries_for_route(base_url, entries, cfg))
    elif provider and provider.strip().lower() != "custom":
        from hermes_cli.providers import custom_provider_aliases

        wanted = custom_provider_aliases(provider, "")
        entries = [
            e for e in entries
            if custom_provider_aliases(str(e.get("name") or ""), str(e.get("provider_key") or "")) & wanted
        ]
    return [
        e for e in entries
        if isinstance(e, dict) and isinstance(models := e.get("models"), dict)
        and any(isinstance(m, dict) and m.get("reasoning_efforts") for m in models.values())
    ]


def declared_reasoning_efforts(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None,
    entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """User-declared per-model effort vocabulary from config.yaml, or ``()`` when unset.

    Mirrors ``agent.image_routing._supports_vision_override``: the live route (``base_url``)
    wins, else the named route (``provider``), then ``providers.<name>.models.<model>`` and the
    legacy ``custom_providers[].models.<model>`` are one normalized list. An explicit
    ``reasoning_efforts: [...]`` is the only source here; absent/unreadable config stays ``()``
    so every caller keeps its current behavior. ``config`` is a caller's already-loaded snapshot
    (the picker payload reads config once for every model), ``entries`` its
    :func:`effort_declaring_entries` of this route.
    """
    model = str(model or "").strip()
    if not model:
        return ()
    try:
        for entry in entries if entries is not None else effort_declaring_entries(provider, base_url, config):
            levels = _declared_model_efforts(entry, model)
            if levels:
                return levels
    except Exception:  # an unreadable config must never break a request or a menu
        logging.getLogger(__name__).debug("reasoning_efforts lookup failed for %s", model, exc_info=True)
        return ()
    return ()


def declared_route_efforts(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None, entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """The user's per-model ``reasoning_efforts`` as a wire set, or ``()`` when undeclared.

    ``none`` is the Thinking-off switch, not a template level: the server handles it before the
    template sees an effort, so a declaration that omits it still lets the user turn thinking off.
    """
    declared = declared_reasoning_efforts(provider, model, base_url, config, entries)
    return declared if not declared or "none" in declared else ("none", *declared)


def explicit_route_efforts(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    config: Optional[dict[str, Any]] = None, entries: Optional[list[dict[str, Any]]] = None,
) -> tuple[str, ...]:
    """The levels a route's model EXPLICITLY declares: the user's per-model ``reasoning_efforts``,
    else the managed local catalog's chat-template list; ``()`` when neither names any (the route
    then takes the generic vocabulary). The entry clamp and the Desktop/``/reasoning`` level menus
    read this one answer, so a menu never offers a level the wire would remap."""
    declared = declared_route_efforts(provider, model, base_url, config, entries)
    if declared:
        return declared
    from hermes_cli.local_runtime.capabilities import managed_reasoning_efforts
    local = managed_reasoning_efforts(provider or "", base_url or "", model or "")
    # llama-server turns thinking off for ``none`` itself, so a chat template never sees that level.
    return ("none", *local) if local else ()


def offered_effort_levels(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
    api_mode: Optional[str] = None,
) -> tuple[str, ...]:
    """Levels ``/reasoning`` offers for the route: ``none`` plus the model's explicitly declared
    levels (:func:`explicit_route_efforts`), else ``none`` plus the full ladder."""
    from hermes_constants import VALID_REASONING_EFFORTS
    try:
        explicit = explicit_route_efforts(provider, model, base_url)
    except Exception:  # a menu must never break on a catalog read
        logging.getLogger(__name__).debug("explicit efforts lookup failed for %s", model, exc_info=True)
        explicit = ()
    from hermes_cli.reasoning_persistent import filter_persistent
    levels = (lv for lv in VALID_REASONING_EFFORTS if not explicit or lv in explicit)
    return ("none", *filter_persistent(levels, provider, model, base_url, api_mode))


def route_supported_efforts(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> tuple[str, ...]:
    """Levels the (provider, model) route's ENTRY clamp accepts: a user-declared per-model
    ``reasoning_efforts`` list, else the Codex/OpenAI Responses set per model generation, the
    levels a managed local model's chat template accepts, else the widest OpenAI-compatible
    vocabulary (narrower providers clamp again downstream, never upward). On the Codex app-server
    runtime ``ultra`` is codex's own harness mode, accepted wherever the model's ladder reaches
    ``max`` (codex runs it at ``max``; a model without ``max`` rejects it), so it is sent verbatim
    there."""
    if (provider or "").strip().lower() == "openai-codex":
        from agent.codex_service_tiers import with_catalog_efforts
        supported = with_catalog_efforts(codex_supported_efforts(model), model, base_url)
        extras: tuple[str, ...] = ()
        if api_mode == "codex_app_server" and "max" in supported:
            extras += ("ultra",)
        if route_supports_persistent_reasoning(provider, model, api_mode, base_url):
            extras += ("persistent",)
        return (*supported, *extras) if extras else supported
    explicit = explicit_route_efforts(provider, model, base_url)
    if explicit:
        return explicit
    if route_supports_persistent_reasoning(provider, model, api_mode, base_url):
        return (*codex_supported_efforts(model), "persistent")
    return OPENAI_COMPAT_WIRE_EFFORTS


def chat_endpoint_efforts(model: Optional[str], base_url: Optional[str]) -> tuple[str, ...]:
    """Levels an OpenAI-compatible chat request to ``base_url`` may carry for ``model``. The endpoint
    decides, whatever provider name the route carries: the managed local server answers with the
    levels the model's chat template accepts, every other endpoint with the OpenAI-compatible set."""
    return route_supported_efforts("custom", model, "chat_completions", base_url)


def route_effort_overrides(
    provider: Optional[str], model: Optional[str], base_url: Optional[str] = None,
) -> Optional[dict[str, str]]:
    """The route's own answer for a level it lacks, consulted before the nearest weaker level: a
    managed local model whose catalog entry names one. None for every other route."""
    from hermes_cli.local_runtime.capabilities import managed_reasoning_effort_overrides
    return managed_reasoning_effort_overrides(provider or "", base_url or "", model or "")


def route_effort(
    effort: Optional[str], provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Optional[str]:
    """The level the (provider, model) route is sent for a requested one."""
    return clamp_effort(effort, route_supported_efforts(provider, model, api_mode, base_url),
                        route_effort_overrides(provider, model, base_url))


# The accepted-level list llama-server's chat-template check names ('reasoning_effort "medium" is
# not supported by the chat template, supported levels: low, high, xhigh', #164122): the levels the
# template renders distinctly. Closed-set enum wordings ("must be one of") keep the route default.
_REJECTION_LEVEL_LIST_RE = re.compile(r"\bsupported levels?\s*:\s*([\w ,-]+)")  # never "unsupported levels:"
# vLLM's structured form: the error body carries ``"supported": ["none", "low", ...]`` (#165192). Only a
# quoted key (escaped when the body is nested in a message string): prose such as "values not
# supported: ['max']" names the REFUSED levels.
_REJECTION_SUPPORTED_FIELD_RE = re.compile(r"""\\?['"]supported\\?['"]\s*:\s*\[([^\]]*)\]""")


def rejection_listed_efforts(error_msg: str) -> tuple[str, ...]:
    """Ladder levels a reasoning-level rejection lists as accepted (message order); empty if none."""
    text = (error_msg or "").lower()
    match = _REJECTION_LEVEL_LIST_RE.search(text) or _REJECTION_SUPPORTED_FIELD_RE.search(text)
    words = re.findall(r"[\w-]+", match.group(1)) if match else ()  # whole tokens: no "low" from "low-latency"
    return tuple(dict.fromkeys(w for w in words if w in EFFORT_LADDER))


def clamp_config_to_levels(cfg: Optional[dict], levels: Optional[Sequence[str]]) -> Optional[dict]:
    """``cfg`` with an enabled effort clamped onto the levels a route said it accepts (unchanged when
    no levels are known, the config is a disable, or the effort is already accepted)."""
    effort = requested_effort(cfg)
    if cfg is None or not effort or effort == "none":
        return cfg
    clamped = clamp_effort(effort, levels)
    return cfg if clamped == effort else {**cfg, "effort": clamped}


def effort_display_label(
    effort: Optional[str], provider: Optional[str] = None, model: Optional[str] = None,
    api_mode: Optional[str] = None, base_url: Optional[str] = None,
) -> str:
    """Picker / ``/reasoning`` status label for a ladder level: the level itself when the route sends
    it verbatim, else ``"<level> (sends <clamped> on this route)"`` so a Hermes-internal step such as
    ``ultra`` (#61634) is never presented as a distinct wire level the route does not have."""
    requested = str(effort or "").strip().lower()
    clamped = route_effort(requested, provider, model, api_mode, base_url)
    if requested == "persistent" and clamped != requested:
        return persistent_status_label(_ordinary_effort_sent(provider, model, api_mode, base_url))
    return requested if not requested or clamped == requested else f"{requested} (sends {clamped} on this route)"


def persistent_status_label(wire: Optional[str]) -> str:
    """How a status line names a chat's Persistent selection when *wire* is the level its route is sent."""
    return "persistent" if wire == "persistent" else f"persistent (sends {wire or 'the default effort'} on this route)"


def _ordinary_effort_sent(
    provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None, base_url: Optional[str] = None,
) -> str:
    """What a route that does not offer ``persistent`` is sent for a chat that selected it: the chat's
    ordinary effort (:func:`hermes_cli.reasoning_persistent.ordinary_reasoning_config`) as the route
    takes it, ``none`` with thinking off. When that effort is unset (the profile names none, or names
    ``persistent`` itself): the provider profile's default, else ``medium`` on a Responses route, which
    is what such a request carries for an unset effort; ``""`` only where the route's own default is not
    known here (the Codex app-server runtime, a chat-completions provider). Never the route's strongest
    level."""
    from agent.codex_persistent_turn import ordinary_reasoning
    ordinary = ordinary_reasoning(model)
    if isinstance(ordinary, dict) and ordinary.get("enabled") is False:
        return "none"
    level = requested_effort(ordinary) or _profile_default_effort(provider, model)
    mode = (api_mode or "").strip().lower()
    if not level and (mode == "codex_responses" or (
            mode in {"", "auto", "hermes", "default"} and (provider or "").strip().lower() == "openai-codex")):
        level = "medium"  # ``transports.codex._resolve_reasoning`` for an unset effort
    return str(route_effort(level, provider, model, api_mode, base_url) or "") if level else ""


def session_effort_wire(
    effort: Optional[str], provider: Optional[str], model: Optional[str], api_mode: Optional[str] = None,
    base_url: Optional[str] = None,
) -> str:
    """``session.info.reasoning_effort_wire``: the level the route sends for the session's effort.
    An unset effort is the provider profile's default (``unset_reasoning_default``; custom: medium);
    it reports only a real clamp of that default (a model declaring only low/high sends ``low``), so
    the pill never claims Medium for it. Unset and verbatim stays ``""``, and Thinking off sends none."""
    if effort == "none":
        return ""
    if effort == "persistent" and route_effort(effort, provider, model, api_mode, base_url) != effort:
        return _ordinary_effort_sent(provider, model, api_mode, base_url)
    if effort:
        return str(route_effort(effort, provider, model, api_mode, base_url) or "")
    default = _profile_default_effort(provider, model)
    sent = route_effort(default, provider, model, api_mode, base_url) if default else None
    return sent if sent and sent != default else ""


def _profile_default_effort(provider: Optional[str], model: Optional[str]) -> Optional[str]:
    """The effort the provider profile sends for an unset one, or None when it sends none."""
    try:
        from providers import get_provider_profile
        profile = get_provider_profile(str(provider or ""))
        default = profile.default_reasoning_config(model) if profile is not None else None
    except Exception:  # session info must never break on a profile read
        logging.getLogger(__name__).debug("default effort lookup failed for %s", provider, exc_info=True)
        return None
    return requested_effort(default)


def requested_effort(reasoning_config: Optional[dict]) -> Optional[str]:
    """The user's explicit effort, or None (absent/malformed config, no effort, or reasoning
    disabled) — callers then omit the wire field."""
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    return str(reasoning_config.get("effort") or "").strip().lower() or None


def tokenhub_effort(requested: Optional[str]) -> str:
    """TokenHub's top-level ``reasoning_effort``: ``high`` when no level was chosen, else the
    request clamped to low/medium/high. Shared by the tencent-tokenhub profile and the host-based
    branch base_url-only agents take; callers handle thinking-off themselves."""
    return "high" if requested is None else (clamp_effort(requested, TOKENHUB_EFFORTS) or "high")


def generic_nested_reasoning(reasoning_config: Optional[dict]) -> dict:
    """The OpenAI-compatible ``extra_body`` fallback for a route whose profile declares no
    reasoning shape: ``{}`` with no config, ``{"reasoning": {"enabled": False}}`` when disabled,
    else ``{"reasoning": {"enabled": True, "effort": <effort or medium>}}``. Used by auxiliary
    calls, and by a profile hook that wants that fallback (``handles_reasoning`` skips it for any
    profile overriding ``build_api_kwargs_extras``)."""
    if not reasoning_config or not isinstance(reasoning_config, dict):
        return {}
    if reasoning_config.get("enabled") is False:
        return {"reasoning": {"enabled": False}}
    return {"reasoning": {"enabled": True, "effort": reasoning_config.get("effort") or "medium"}}


def clamp_reasoning_config(
    reasoning_config: Optional[dict], supported: Sequence[str] = OPENAI_COMPAT_WIRE_EFFORTS,
    overrides: Optional[dict[str, str]] = None,
) -> Optional[dict]:
    """Return ``reasoning_config`` with its ``effort`` clamped onto ``supported`` (non-dicts and
    configs without an effort pass through untouched), ``overrides`` first as in ``clamp_effort``.

    The entry clamp for an OpenAI-compatible chat-completions request builder: Hermes-internal
    ``ultra`` never reaches a wire (#89503 main transport, #112010 aux/MoA), while provider
    profiles with narrower vocabularies clamp again downstream. Unset stays unset.
    """
    if not isinstance(reasoning_config, dict):
        return reasoning_config
    effort = str(reasoning_config.get("effort") or "").strip().lower()
    clamped = clamp_effort(effort, supported, overrides) if effort else effort
    return {**reasoning_config, "effort": clamped} if clamped != effort else reasoning_config


def clamp_chat_reasoning(reasoning_config: Optional[dict], model: Optional[str], base_url: Optional[str]) -> Optional[dict]:
    """``reasoning_config`` as an OpenAI-compatible chat request to ``base_url`` may carry it for
    ``model``: the entry clamp of the main transport and of auxiliary calls."""
    return clamp_reasoning_config(reasoning_config, chat_endpoint_efforts(model, base_url),
                                  route_effort_overrides("custom", model, base_url))


def thinking_toggle_extras(
    reasoning_config: Optional[dict],
    efforts: Sequence[str],
    overrides: Optional[dict[str, str]] = None,
    *,
    always_emit_toggle: bool = False,
) -> tuple[dict, dict]:
    """Translate a reasoning config onto the Moonshot/DeepSeek chat_completions wire:
    ``extra_body.thinking`` toggle and top-level ``reasoning_effort``.

    Moonshot 400s when both are sent, so by default the effort (when it lands in
    ``efforts``) replaces the toggle. DeepSeek instead requires the toggle on every
    request (an omitted toggle defaults thinking on and then demands
    ``reasoning_content`` echoes), hence ``always_emit_toggle``. A requested effort of
    ``none`` is not a level on these wires; it falls back to the plain toggle.
    """
    if isinstance(reasoning_config, dict) and reasoning_config.get("enabled") is False:
        return {"thinking": {"type": "disabled"}}, {}
    effort = requested_effort(reasoning_config)
    clamped = clamp_effort(None if effort == "none" else effort, efforts, overrides)
    if clamped in efforts:
        return ({"thinking": {"type": "enabled"}} if always_emit_toggle else {}), {"reasoning_effort": clamped}
    return {"thinking": {"type": "enabled"}}, {}


# DashScope documents ``preserve_thinking`` (Qwen3.6+ and the Kimi K2.6/K2.7 it hosts) and a
# top-level ``clear_thinking`` (its GLM-5.x) as the switches that make the server KEEP replayed
# prior-turn ``reasoning_content``; without them the replay is accepted and dropped.
# https://www.alibabacloud.com/help/en/model-studio/deep-thinking
_DASHSCOPE_PRESERVE_MODELS = ("qwen3.6", "qwen3.7", "qwen3.8", "kimi-k2.6", "kimi-k2.7")


def dashscope_preserve_thinking_extras(model: Optional[str]) -> dict:
    """``extra_body`` keys that keep replayed reasoning on a DashScope-hosted model, else ``{}``."""
    m = (model or "").strip().lower()
    if any(token in m for token in _DASHSCOPE_PRESERVE_MODELS):
        return {"preserve_thinking": True}
    if m.startswith("glm-5"):
        return {"clear_thinking": False}
    return {}


# Thinking controls Alibaba Model Studio documents for its OpenAI-compatible Chat API, by the exact
# (lower-cased) model ids it lists, dated snapshots included: the ``reasoning_effort`` values it accepts (it maps them onto the model's own levels; ``()`` = no
# levels, only the ``enable_thinking`` switch) and whether thinking can be turned off. A model or
# snapshot missing here gets neither field.
# https://help.aliyun.com/en/model-studio/qwen-api-via-openai-chat-completions (enable_thinking, reasoning_effort)
# https://www.alibabacloud.com/help/en/model-studio/deep-thinking (hybrid and thinking-only models)
_QWEN_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
_DASHSCOPE_THINKING: dict[str, tuple[tuple[str, ...], bool]] = {
    **dict.fromkeys(("qwen4-max", "qwen4-35b-a3b", "qwen3.8-max", "qwen3.8-max-0902", "qwen3.8-flash",
                     "qwen3.8-27b", "qwen3.8-omni-flash", "qwen3.6-flash"), (_QWEN_LEVELS, True)),
    "qwen3.8-2.4t-a95b": (_QWEN_LEVELS, False),
    **dict.fromkeys(("qwen3.7-max", "qwen3.7-max-2026-05-20", "qwen3.7-max-2026-06-08", "qwen3.7-plus",
                     "qwen3.7-plus-2026-05-26", "qwen3.7-flash", "qwen3.7-flash-2026-07-15", "qwen3.6-plus",
                     "qwen3.6-plus-2026-04-02", "qwen3.6-flash-2026-04-16", "qwen3.6-35b-a3b", "qwen3.5-plus",
                     "qwen3.5-plus-2026-02-15", "qwen3.5-flash", "qwen3.5-flash-2026-02-23", "qwen-plus",
                     "qwen-plus-latest", "qwen-plus-2025-04-28", "qwen-flash", "qwen-flash-2025-07-28",
                     "deepseek-v3.2", "glm-5.2-fast-preview", "kimi-k2.6", "kimi-k2.5"), ((), True)),
    **dict.fromkeys(("deepseek-v4.1-flash", "deepseek-v4-pro", "deepseek-v4-pro-0813", "deepseek-v4-flash",
                     "deepseek-v4-flash-0731", "glm-5.2", "glm-5.1", "glm-5"),
                    (("low", "medium", "high", "xhigh", "max"), True)),
    **dict.fromkeys(("minimax/minimax-m4", "minimax/minimax-m3.1-flash"),
                    (("low", "medium", "high", "xhigh", "max"), False)),
    "kimi-k3.1-pro": (("low", "medium", "high", "max"), True),
    "kimi-k3": (("low", "high", "max"), True),
    **dict.fromkeys(("glm-5.4", "glm-5.3", "glm-5.3-prime", "zhipu/glm-5.4", "zhipu/glm-5.3",
                     "zhipu/glm-5.3-flash", "zhipu/glm-5.3-flashx"), (("low", "high", "max"), False)),
}


def thinking_turned_off(reasoning_config: Optional[dict]) -> bool:
    """Thinking is off: ``enabled: False``, or an off word in ``effort`` (surfaces show that as Off)."""
    return isinstance(reasoning_config, dict) and (
        reasoning_config.get("enabled") is False
        or requested_effort(reasoning_config) in {"none", "false", "disabled"})


def dashscope_thinking_extras(reasoning_config: Optional[dict], model: Optional[str]) -> tuple[dict, dict]:
    """``(extra_body, top_level)`` for a DashScope-hosted model: the replay switches plus the user's
    thinking setting. An unset setting leaves the server default."""
    extra_body = dashscope_preserve_thinking_extras(model)
    known = _DASHSCOPE_THINKING.get((model or "").strip().lower())
    if known is None or not isinstance(reasoning_config, dict):
        return extra_body, {}
    levels, can_disable = known
    if thinking_turned_off(reasoning_config):
        return ({**extra_body, "enable_thinking": False} if can_disable else extra_body), {}
    if not levels:
        return {**extra_body, "enable_thinking": True}, {}
    level = clamp_effort(requested_effort(reasoning_config), levels)
    return extra_body, {"reasoning_effort": level} if level in levels else {}


def ox_alpha_reasoning_extras(reasoning_config: Optional[dict], model: Optional[str]) -> tuple[dict, dict]:
    """Ox Alpha (``x-preview-f-free``) ``reasoning_effort`` translation for the
    opencode-zen profile (low/high/max only; anything else 400s)."""
    if (model or "").strip().rsplit("/", 1)[-1].lower() != "x-preview-f-free":
        return {}, {}
    effort = requested_effort(reasoning_config)
    clamped = clamp_effort(None if effort == "none" else effort, OX_ALPHA_EFFORTS, OX_ALPHA_OVERRIDES)
    return ({}, {"reasoning_effort": clamped}) if clamped in OX_ALPHA_EFFORTS else ({}, {})
