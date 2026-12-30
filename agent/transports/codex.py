"""OpenAI Responses API (Codex) transport.

Owns format conversion/normalization on top of agent/codex_responses_adapter.py —
NOT client lifecycle, streaming, or the _run_codex_stream() call path.
"""

from copy import deepcopy
import hashlib
import json
import logging
import re
from typing import Any, Callable, Optional

from agent.reasoning_effort import (
    CODEX_ASTRA_EFFORTS, CODEX_LEGACY_EFFORTS,
    XAI_GROK46_EFFORTS, XAI_LEGACY_EFFORTS, clamp_effort, is_astra_model, is_gpt62_model,
    is_gpt63_astra_model, route_supports_persistent_reasoning,
    # Same declared vocabulary + shared clamp as the main Codex transport (agent.reasoning_effort):
    # per-model — "max" availability varies; "minimal"/"ultra" clamp to a listed level.
    codex_supported_efforts,
)
from agent.message_metadata import data_use_requirement
from agent.transports.base import ProviderTransport
from agent.transports.types import NormalizedResponse, ToolCall
from agent.codex_headers import is_official_codex_base_url
from session_rules.checkpoints import is_compaction_item

logger = logging.getLogger(__name__)

# Cron fires use ``cron_<job_id>_<YYYYMMDD_HHMMSS>``; the per-fire timestamp is
# stripped so repeat fires of one job share a cache scope.
# See #51395, #52295.
_CRON_SESSION_ID_RE = re.compile(r"^(cron_.+)_\d{8}_\d{6}$")


def _cache_scope_from_session_id(session_id: Optional[str]) -> str:
    """Normalize a physical session_id into a stable logical cache scope."""
    sid = str(session_id or "")
    match = _CRON_SESSION_ID_RE.match(sid)
    if match:
        return match.group(1)
    # The unified scheduler admits cron fires into a ``local-*`` session. Its
    # physical id is intentionally opaque and changes on every fire, so recover
    # the stable job scope from the bound scheduler admission instead.
    from gateway.session_cron import current_execution

    execution = current_execution()
    if execution is not None and str(execution[1]) == sid:
        job_id = str(execution[2] or "").strip()
        if job_id:
            return f"cron_{job_id}"
    return sid


def _bounded_prompt_cache_key(value: Any) -> Optional[str]:
    """Return a provider-safe (<=64 char) cache key without changing session identity."""
    key = "" if value is None else str(value).strip()
    if not key:
        return None
    return key if len(key) <= 64 else "pck_" + hashlib.sha256(key.encode("utf-8", errors="replace")).hexdigest()[:24]


def _bound_prompt_cache_key_field(container: Any) -> None:
    """Bound (or drop, when empty) an in-place ``prompt_cache_key`` entry."""
    if isinstance(container, dict) and "prompt_cache_key" in container:
        bounded = _bounded_prompt_cache_key(container["prompt_cache_key"])
        if bounded:
            container["prompt_cache_key"] = bounded
        else:
            container.pop("prompt_cache_key", None)


def _merge_extra_headers(kwargs: dict[str, Any], **headers: str) -> None:
    """Merge ``headers`` into a str-coerced copy of ``kwargs['extra_headers']`` (SDK kwarg -> HTTP headers)."""
    existing = kwargs.get("extra_headers")
    merged = {str(k): str(v) for k, v in existing.items() if k and v is not None} if isinstance(existing, dict) else {}
    merged.update(headers)
    kwargs["extra_headers"] = merged


# Client-side ``web_search`` on xAI Responses collides with Grok's native tool
# (incomplete hang / HTTP 400); it goes on the wire under this alias.
_XAI_CLIENT_WEB_SEARCH_ALIAS = "hermes_web_search"

# Responses providers reject client functions whose names collide with native
# tools (HTTP 400 "custom function name 'X' is reserved"). Alias them as
# hermes_<name> and map them back before local dispatch.
# OpenCode's /v1/responses endpoints (Zen and Go, including custom providers pointing at opencode.ai)
# reserve certain function names server-side and reject client tools that use them with HTTP 400 ("custom
# function name 'X' is reserved"). Same treatment as the xAI web_search collision: rename on the wire
# (hermes_<name>), map back in normalize_response so Hermes dispatch is unaffected. See #85589.
_OPENCODE_RESERVED_TOOL_NAMES = ("web_search", "search_files")
_PERPLEXITY_RESERVED_TOOL_NAMES = (
    "web_search",
    "search_files",
    "fetch_url",
    "people_search",
    "finance_search",
)
# xAI and OpenAI Responses (api.openai.com and the ChatGPT Codex backend) reserve ``tool_search``
# for their native Tool Search ("Function 'tool_search.tool_search' not allowed in reserved
# namespace 'tool_search'", #83122 / #95003).
_XAI_RESERVED_TOOL_NAMES = ("tool_search",)
_PERSISTENT_RESERVED_TOOL_NAMES = ("clock",)
_OPENAI_RESPONSES_HOSTS = frozenset({"api.openai.com", "chatgpt.com"})
_PUBLIC_OPENAI_RESPONSES_HOSTS = frozenset({"api.openai.com", "us.api.openai.com", "eu.api.openai.com"})
_PERSISTENT_DEADLINE = "24h"
_RESERVED_TOOL_ALIAS_PREFIX = "hermes_"

# Reverse map used ONLY when normalize_response runs on a transport that never
# built a request; real requests carry request-local ``_last_wire_aliases``.
_LEGACY_ALIAS_FALLBACK = {
    f"{_RESERVED_TOOL_ALIAS_PREFIX}{name}": name
    for name in (
        *_OPENCODE_RESERVED_TOOL_NAMES, *_PERPLEXITY_RESERVED_TOOL_NAMES,
        *_XAI_RESERVED_TOOL_NAMES, *_PERSISTENT_RESERVED_TOOL_NAMES,
    )
}
_LEGACY_ALIAS_FALLBACK[_XAI_CLIENT_WEB_SEARCH_ALIAS] = "web_search"


def _is_opencode_responses_backend(params: dict[str, Any]) -> bool:
    """True for opencode-zen/go providers, ``opencode-*`` families, or opencode.ai hosts."""
    try:
        from hermes_cli.models import opencode_provider_family

        if opencode_provider_family(params.get("provider")) is not None:
            return True
    except Exception:
        pass
    try:
        from utils import base_url_hostname

        return base_url_hostname(str(params.get("base_url") or "")).lower() == "opencode.ai"
    except Exception:
        return False


def _is_perplexity_responses_backend(params: dict[str, Any]) -> bool:
    """True for Perplexity's Responses-compatible Agent API endpoint."""
    try:
        from utils import base_url_hostname

        return base_url_hostname(str(params.get("base_url") or "")).lower() == "api.perplexity.ai"
    except Exception:
        return False


def _alias_reserved_tools(
    response_tools: list[dict[str, Any]], reserved_names: tuple[str, ...],
    name_of: Callable[[dict], Any] = lambda t: t.get("name"),
    rename: Callable[[dict, str], dict] = lambda t, alias: {**t, "name": alias},
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Alias provider-reserved function names on the wire; returns ``(tools, {alias: original_name})``.

    An alias already taken by a real tool gets a ``_2``/``_3`` suffix. ``name_of``/``rename``
    adapt the tool shape (Responses ``{name}`` by default; chat_completions passes ``function.name``).
    """
    rewritten: list[dict[str, Any]] = []
    alias_map: dict[str, str] = {}
    taken = {name_of(tool) for tool in response_tools if isinstance(tool, dict) and name_of(tool)}
    for tool in response_tools:
        name = name_of(tool) if isinstance(tool, dict) else None
        if name not in reserved_names:
            rewritten.append(tool)
            continue
        base = alias = f"{_RESERVED_TOOL_ALIAS_PREFIX}{name}"
        suffix = 2
        while alias in taken:
            alias, suffix = f"{base}_{suffix}", suffix + 1
        taken.add(alias)
        alias_map[alias] = name
        rewritten.append(rename(tool, alias))
    return rewritten, alias_map


def _xai_prefers_native_web_search() -> bool:
    """True when xAI Responses should use Grok's native ``web_search`` built-in.

    Web-search registry first, then the legacy ``_get_search_backend`` probe; fails closed to native (True).

    Delegates to the web-search registry's provider resolution (which reads ``web.search_backend`` /
    ``web.backend`` from config) and checks whether the resolved provider is xAI. On any resolution failure,
    returns True (fail-closed to native — preserves the #48108 incomplete-hang fix rather than risk
    reintroducing it).
    """
    try:
        from agent.web_search_registry import get_active_search_provider

        provider = get_active_search_provider()
        if provider is not None:
            return getattr(provider, "name", None) == "xai"

        from tools.web_tools import _get_search_backend

        return (_get_search_backend() or "").strip().lower() == "xai"
    except Exception:
        return True


def _reserves_tool_search(params: dict[str, Any], is_xai_responses: bool) -> bool:
    """True when the Responses endpoint owns the ``tool_search`` namespace (xAI, OpenAI, ChatGPT Codex)."""
    if is_xai_responses or params.get("is_codex_backend") is True:
        return True
    try:
        from utils import base_url_hostname

        return base_url_hostname(str(params.get("base_url") or "")).lower() in _OPENAI_RESPONSES_HOSTS
    except Exception:
        return False


def _openai_prefers_native_web_search() -> bool:
    """True when the active web-search backend selects OpenAI's server-side ``web_search``.

    Same contract as :func:`_xai_prefers_native_web_search` with one deliberate
    difference: it fails CLOSED (False). A resolution failure must leave the client-side
    Hermes tool in place rather than swap in a built-in the endpoint might reject.

    Only consulted for the Codex backend (``chatgpt.com/backend-api/codex``); a custom
    OpenAI-compatible endpoint does not implement the server-side tool.
    """
    try:
        from agent.web_search_registry import get_active_search_provider

        provider = get_active_search_provider()
        if provider is not None:
            return getattr(provider, "name", None) == "openai-native"

        from tools.web_tools import _get_search_backend

        return (_get_search_backend() or "").strip().lower() == "openai-native"
    except Exception:
        return False


def _alias_wire_tools(
    response_tools: Any, params: dict[str, Any], is_xai_responses: bool, is_codex_backend: bool = False,
) -> tuple[Any, dict[str, str]]:
    """Apply provider-reserved tool-name aliasing; returns ``(tools, {alias: original})`` for THIS request.

    xAI: a client ``web_search`` collides with Grok's native search — native mode
    swaps it 1:1 for the built-in, client mode keeps Hermes dispatch under an alias.

    OpenAI Codex: the Responses endpoint carries the same collision, so the backend
    selection drives the same 1:1 swap (``web.search_backend: openai-native``).
    """
    wire_aliases: dict[str, str] = {}

    def is_client_web_search(t: Any) -> bool:
        return isinstance(t, dict) and t.get("name") == "web_search"

    if is_xai_responses and response_tools and any(is_client_web_search(t) for t in response_tools):
        if _xai_prefers_native_web_search():
            response_tools = [t for t in response_tools if not is_client_web_search(t)] + [{"type": "web_search"}]
        else:
            response_tools = [
                {**t, "name": _XAI_CLIENT_WEB_SEARCH_ALIAS} if is_client_web_search(t) else t for t in response_tools
            ]
            wire_aliases[_XAI_CLIENT_WEB_SEARCH_ALIAS] = "web_search"
    # OpenAI Codex: the Responses endpoint exposes the same server-executed ``web_search``,
    # and a client-side function of that name collides with it the same way. Unlike xAI there
    # is no alias fallback: when the user has not selected ``openai-native`` we leave the
    # client tool untouched, so an endpoint that cannot host the built-in never breaks.
    if is_codex_backend and response_tools and any(is_client_web_search(t) for t in response_tools):
        if _openai_prefers_native_web_search():
            response_tools = [t for t in response_tools if not is_client_web_search(t)] + [{"type": "web_search"}]
    # OpenCode Responses backends reserve web_search / search_files as function names (HTTP 400 "custom
    # function name 'X' is reserved", #85589). Alias them on the wire; normalize_response maps them back.
    if response_tools and _is_opencode_responses_backend(params):
        response_tools, _oc_aliases = _alias_reserved_tools(response_tools, _OPENCODE_RESERVED_TOOL_NAMES)
        wire_aliases.update(_oc_aliases)
    # Perplexity's Agent API reserves the same names as server-side tools.
    # Keep Hermes's client-side functions available under wire aliases.
    if response_tools and _is_perplexity_responses_backend(params):
        response_tools, _pplx_aliases = _alias_reserved_tools(response_tools, _PERPLEXITY_RESERVED_TOOL_NAMES)
        wire_aliases.update(_pplx_aliases)
    # xAI server-side web search vs Hermes web providers. grok models on xAI's /v1/responses surface have a
    # *native*, server-executed web search. A client-side function literally named ``web_search`` collides
    # with that engine: declared as a plain ``function`` rather than ``{"type": "web_search"}``, the search
    # dispatches but never reconciles → incomplete turn + 3 retries. Verified live against
    # grok-composer-2.5-fast (2026-06); see #48108. Two modes, chosen by the user's web-search backend
    # config: 1. **Native** (active/configured backend is ``xai``, or resolution fails): drop the client
    # ``web_search`` function and declare xAI's built-in instead. 1:1 swap only when client ``web_search``
    # was already present — never an additive grant. 2. **Client** (Firecrawl / Tavily / Exa / … configured
    # or resolved): keep Hermes dispatch so ``web.backend`` / ``web.search_backend`` is honored, but rename
    # the wire tool to ``hermes_web_search`` so Grok cannot hijack the name. The alias is mapped back to
    # ``web_search`` in ``normalize_response``. Request-local alias provenance: every wire alias THIS
    # request emits is recorded here and stashed on the transport, so the reverse rewrite in
    # ``normalize_response`` applies only to aliases that were actually sent (never to a real tool that
    # merely shares an alias-shaped name).
    if response_tools and _reserves_tool_search(params, is_xai_responses):
        response_tools, _xai_aliases = _alias_reserved_tools(response_tools, _XAI_RESERVED_TOOL_NAMES)
        wire_aliases.update(_xai_aliases)
    return response_tools, wire_aliases


# Models already warned that an explicit disable has no wire form on their route (one warning per process).
_UNPROJECTABLE_DISABLE_WARNED: set[str] = set()
# request_overrides is static config: warn about a dropped prompt_cache_options once, not every turn.
_PROMPT_CACHE_OPTIONS_DROP_WARNED = False


def _ensure_clock_tool(response_tools: Any) -> list[dict[str, Any]]:
    """Return a copy of ``response_tools`` guaranteed to include the hosted ``clock`` tool once."""
    tools = list(response_tools) if isinstance(response_tools, list) else []
    if not any(isinstance(t, dict) and t.get("type") == "clock" for t in tools):
        tools.append({"type": "clock"})
    return tools


def _attach_persistent_clock_tool(
    response_tools: Any, wire_aliases: dict[str, str], persistent_mode: Optional[str],
) -> Any:
    """Attach the hosted ``clock`` tool (aliasing any client ``clock`` function) for Responses API Persistent mode."""
    if persistent_mode != "responses_api":
        return response_tools
    if response_tools:
        response_tools, clock_aliases = _alias_reserved_tools(response_tools, _PERSISTENT_RESERVED_TOOL_NAMES)
        wire_aliases.update(clock_aliases)
    return _ensure_clock_tool(response_tools)


def _is_persistent_reasoning_payload(reasoning: Any) -> bool:
    """True when ``reasoning`` carries the Responses API ``experimental.persistent`` object."""
    if not isinstance(reasoning, dict):
        return False
    experimental = reasoning.get("experimental")
    return isinstance(experimental, dict) and isinstance(experimental.get("persistent"), dict)


def _persistent_wire_mode(model: str, params: dict[str, Any]) -> Optional[str]:
    """Protocol for an explicit ``reasoning_config.effort == 'persistent'`` on GPT-6.3 Astra:

    - ``"codex_oauth"`` on the ChatGPT Codex backend (Codex CLI ``rust-v0.177.3`` maps
      local ``persistent`` to wire ``reasoning.effort = "disabled"``).
    - ``"responses_api"`` on the public OpenAI Responses API (omits ``reasoning.effort``,
      sets ``reasoning.experimental.persistent.deadline = "24h"``, and attaches ``{"type": "clock"}``).
    - ``None`` on every other model or route (falls through to normal effort clamping).
    """
    if params.get("is_xai_responses") is True or not is_gpt63_astra_model(model):
        return None
    reasoning_config = params.get("reasoning_config")
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    if str(reasoning_config.get("effort") or "").strip().lower() != "persistent":
        return None
    base_url = str(params.get("base_url") or "").strip()
    provider = str(params.get("provider") or "").strip().lower()
    # A provider label alone is not evidence that a custom relay implements this mode.
    if not route_supports_persistent_reasoning(provider, model, "codex_responses", base_url):
        return None
    if is_official_codex_base_url(base_url) or (provider == "openai-codex" and not base_url):
        return "codex_oauth"
    if _is_public_openai_responses_origin(base_url) or (provider in {"openai", "openai-api"} and not base_url):
        return "responses_api"
    return None


def _resolve_reasoning(model: str, params: dict[str, Any]) -> tuple[Any, bool]:
    """``(effort, enabled)`` for the request, effort clamped (never escalated) to the endpoint's vocabulary.

    A profile-declared ``()`` (or a model that takes no ``reasoning`` field on its route) means "no
    reasoning parameters accepted" (400 on any reasoning field) and disables reasoning outright:
    ``(None, False)``. An explicit ``reasoning_effort: none`` on a route whose vocabulary has ``none``
    resolves to ``("none", False)`` so the disable goes on the wire instead of being omitted — omitting
    it re-enables the model's default effort (gpt-5.6 defaults to ``medium``, #75227).
    """
    persistent_mode = _persistent_wire_mode(model, params)
    if persistent_mode == "codex_oauth":
        return "disabled", True
    if persistent_mode == "responses_api":
        return "persistent", True

    reasoning_effort, reasoning_enabled = "medium", True
    reasoning_config = params.get("reasoning_config")
    if reasoning_config and isinstance(reasoning_config, dict):
        if reasoning_config.get("enabled") is False:
            reasoning_enabled = False
        elif reasoning_config.get("effort"):
            reasoning_effort = reasoning_config["effort"]

    # Wire vocabularies are declared in agent.reasoning_effort; the shared clamp policy (nearest weaker
    # supported level, never escalate, never invert the ladder) replaces the per-backend hand maps that
    # repeatedly leaked internal levels like "ultra" to the wire (#89503 class) or clamped one rung below a
    # model's real ceiling (#87279).
    if params.get("is_xai_responses", False):
        from agent.model_metadata import is_grok_46_family

        # Grok 4.6 accepts xhigh; older Grok tops out at high.
        supported = XAI_GROK46_EFFORTS if is_grok_46_family(model) else XAI_LEGACY_EFFORTS
    else:
        base_url = params.get("base_url")
        is_codex_backend = params.get("is_codex_backend") is True
        # OpenAI's own origins have a known per-model ladder; a profile declaration speaks for
        # endpoints the transport cannot know (a custom relay, a catalog-driven router), never
        # for a ``custom:`` entry that merely points at api.openai.com or its residency hosts.
        declared = None
        if not (is_codex_backend or _is_public_openai_responses_origin(base_url)):
            declared = _profile_declared_efforts(params.get("provider"), model, base_url)
        supported = declared if declared is not None else _codex_efforts_for_route(
            model, base_url, is_codex_backend=is_codex_backend)
        if not supported:
            return None, False
    if not reasoning_enabled:
        has_none = any(str(level).strip().lower() == "none" for level in supported)
        if not has_none and model not in _UNPROJECTABLE_DISABLE_WARNED:
            # #75227: report the unsupported configuration instead of silently falling back.
            _UNPROJECTABLE_DISABLE_WARNED.add(model)
            logger.warning(
                "reasoning_effort: none cannot be sent for %s — its route accepts only %s, so the model's "
                "default effort stays on (an omitted reasoning field does not disable it).",
                model, ", ".join(str(level) for level in supported),
            )
        return ("none" if has_none else None), False
    return clamp_effort(reasoning_effort, supported), reasoning_enabled


_EXTENDED_PROMPT_CACHE_MODELS = (
    "gpt-5.5-pro", "gpt-5.5", "gpt-5.4", "gpt-5.2",
    "gpt-5.1-codex-max", "gpt-5.1-codex-mini", "gpt-5.1-chat-latest", "gpt-5.1-codex", "gpt-5.1",
    "gpt-5-codex", "gpt-5", "gpt-4.1",
)
_EXTENDED_PROMPT_CACHE_MODEL_RE = re.compile(
    rf"(?:^|[./:])(?:{'|'.join(re.escape(name) for name in _EXTENDED_PROMPT_CACHE_MODELS)})"
    r"(?:-\d{4}-\d{2}-\d{2})?$"
)


def _default_prompt_cache_retention_for_request(model: str, base_url: Any) -> Optional[str]:
    """Return ``24h`` for supported hosts/models (Bedrock Mantle, Meta)."""
    from utils import base_url_hostname

    hostname = base_url_hostname(str(base_url or "")).lower()
    # Meta Model API: caching is opt-in via prompt_cache_retention (0% hits without).
    # Meta Model API (api.meta.ai) only achieves prompt-cache hits on the Responses API with
    # prompt_cache_retention; chat/completions stays cache-cold (0% vs 93-99% measured). Exact-hostname
    # match per #32243.
    # Meta Model API: prompt caching only on Responses API (0% on chat/completions vs 93-99% on /responses
    # with retention). See #32243.
    if hostname == "api.meta.ai":
        return "24h"
    parts = hostname.split(".")
    is_bedrock_mantle = len(parts) == 4 and parts[0] == "bedrock-mantle" and bool(parts[1]) and parts[2:] == ["api", "aws"]
    if not is_bedrock_mantle:
        return None
    normalized = str(model or "").strip().lower().replace("_", "-")
    return "24h" if _EXTENDED_PROMPT_CACHE_MODEL_RE.search(normalized) else None


def _is_openai_api_origin(base_url: Any) -> bool:
    """Exact host, so a Responses-compatible proxy or a lookalike subdomain keeps the generic contract."""
    from utils import base_url_hostname

    return base_url_hostname(str(base_url or "")).lower() == "api.openai.com"


def _is_public_openai_responses_origin(base_url: Any) -> bool:
    """Official public OpenAI Responses hosts (direct + US/EU residency), excluding ChatGPT Codex."""
    from utils import base_url_hostname

    return base_url_hostname(str(base_url or "")).lower() in _PUBLIC_OPENAI_RESPONSES_HOSTS


def _is_official_openai_responses_route(model: Any, base_url: Any) -> bool:
    """Strict Astra/GPT-6.2/GPT-6.3 API contract, plus GPT-6.2/6.3 on official Codex and residency hosts."""
    if is_gpt62_model(str(model or "")) or is_gpt63_astra_model(str(model or "")):
        return _is_public_openai_responses_origin(base_url) or is_official_codex_base_url(str(base_url or ""))
    return is_astra_model(model) and _is_openai_api_origin(base_url)


def _codex_efforts_for_route(model: Any, base_url: Any, *, is_codex_backend: bool = False) -> tuple[str, ...]:
    """Effort vocabulary for a Responses route; ``()`` when the model takes no ``reasoning`` field at all.

    Keeps Astra's new vocabulary off unrelated Responses-compatible endpoints, and sends nothing for the
    chat-era OpenAI families (gpt-4o, gpt-4.1, ...) on api.openai.com, which 400 on any ``reasoning``
    key (#76255). Only the exact OpenAI origin is judged: a relay serving those ids may translate.
    """
    if not is_codex_backend and _is_openai_api_origin(base_url):
        from agent.model_metadata import openai_model_rejects_reasoning

        if openai_model_rejects_reasoning(str(model or "")):
            return ()
    if is_astra_model(model) and not (
        is_codex_backend or _is_official_openai_responses_route(model, base_url)
    ):
        return CODEX_LEGACY_EFFORTS
    efforts = codex_supported_efforts(str(model or ""))
    if is_codex_backend:
        from agent.codex_service_tiers import with_catalog_efforts
        return with_catalog_efforts(efforts, model, base_url, fetch=True)
    return efforts


def _data_use_provider_policy(params: dict[str, Any], model: str, data_use: frozenset[str]) -> dict[str, Any]:
    if not data_use:
        return {}
    from providers import get_provider_profile  # provider plugins import this transport while loading

    profile = get_provider_profile(str(params.get("provider") or ""))
    body = profile.build_extra_body(
        session_id=params.get("session_id"), model=model, base_url=params.get("base_url"), data_use=data_use,
    ) if profile is not None else {}
    policy = (body or {}).get("provider")
    return dict(policy) if isinstance(policy, dict) else {}


def _strip_experimental_persistent(reasoning: dict[str, Any]) -> None:
    """Remove ``experimental.persistent`` (and an empty ``experimental`` dict) from ``reasoning``."""
    experimental = reasoning.get("experimental")
    if isinstance(experimental, dict):
        experimental.pop("persistent", None)
        if not experimental:
            reasoning.pop("experimental", None)


def _activate_public_persistent_kwargs(
    kwargs: dict[str, Any], reasoning: dict[str, Any], wire_aliases: Optional[dict[str, str]],
) -> None:
    """Ensure public Responses API persistent shape: no fixed effort/context, deadline 24h, aliased + hosted clock."""
    reasoning.pop("effort", None)
    reasoning.pop("context", None)
    experimental = dict(reasoning["experimental"]) if isinstance(reasoning.get("experimental"), dict) else {}
    persistent = dict(experimental["persistent"]) if isinstance(experimental.get("persistent"), dict) else {}
    if not str(persistent.get("deadline") or "").strip():
        persistent["deadline"] = _PERSISTENT_DEADLINE
    experimental["persistent"] = persistent
    reasoning["experimental"] = experimental
    aliases = wire_aliases if wire_aliases is not None else {}
    kwargs["tools"] = _attach_persistent_clock_tool(kwargs.get("tools"), aliases, "responses_api")
    kwargs.setdefault("tool_choice", "auto")
    kwargs.setdefault("parallel_tool_calls", True)


def _sanitize_astra_reasoning(
    kwargs: dict[str, Any], reasoning: dict[str, Any], model: Any, base_url: Any,
    wire_aliases: Optional[dict[str, str]] = None,
) -> None:
    """Enforce Astra/GPT-6.2/GPT-6.3 reasoning wire shape after overrides."""
    requested = str(reasoning.get("effort") or "").strip().lower()
    is_gpt63 = is_gpt63_astra_model(model)
    is_codex = is_official_codex_base_url(str(base_url or ""))
    is_public_openai = _is_public_openai_responses_origin(base_url)
    has_persistent = _is_persistent_reasoning_payload(reasoning)
    if has_persistent and is_gpt63 and is_public_openai:
        _activate_public_persistent_kwargs(kwargs, reasoning, wire_aliases)
        return
    if has_persistent:
        _strip_experimental_persistent(reasoning)
        if is_gpt63 and is_codex:
            reasoning.pop("context", None)
            reasoning["effort"] = "disabled"
            return
    if requested in {"disabled", "persistent"} and is_gpt63 and is_codex:
        reasoning.pop("context", None)
        reasoning["effort"] = "disabled"
    elif requested == "persistent" and is_gpt63 and is_public_openai:
        _activate_public_persistent_kwargs(kwargs, reasoning, wire_aliases)
    else:
        reasoning["effort"] = clamp_effort(requested, CODEX_ASTRA_EFFORTS) if requested else "low"


def _sanitize_astra_request_kwargs(
    kwargs: dict[str, Any], model: Any, base_url: Any,
    wire_aliases: Optional[dict[str, str]] = None,
) -> None:
    """Astra/GPT-6.2/GPT-6.3 official-API contract, applied AFTER overrides so they can't put a
    rejected field back on the wire: fixed ``reasoning.effort`` is ``low..max`` only
    (``none``/``minimal`` 400), Persistent mode preserves its per-protocol wire shape
    (``experimental.persistent`` without ``effort``/``context`` plus hosted ``clock`` on public
    Responses API; ``effort: "disabled"`` on Codex OAuth for GPT-6.3 Astra), sampling and logprob
    knobs are rejected, and the legacy cache-retention knob is dropped here; the SDK-unsupported
    top-level ``prompt_cache_options`` is already stripped on every route by ``build_kwargs``)."""
    if not _is_official_openai_responses_route(model, base_url):
        return
    reasoning = kwargs.get("reasoning")
    if isinstance(reasoning, dict):
        # Never mutate the saved override when projecting one destination.
        kwargs["reasoning"] = deepcopy(reasoning)
        _sanitize_astra_reasoning(kwargs, kwargs["reasoning"], model, base_url, wire_aliases)
    for key in ("temperature", "top_p", "top_logprobs", "logprobs", "prompt_cache_retention"):
        kwargs.pop(key, None)
    include = kwargs.get("include")
    if isinstance(include, list):
        kwargs["include"] = [item for item in include if "logprob" not in str(item).lower()]


def _content_cache_key(instructions: str, tools: Optional[list[dict[str, Any]]], scope_id: str = "") -> Optional[str]:
    """``pck_<sha256[:24]>`` of (scope_id, instructions, name-sorted tools), or None if nothing static.

    Routing hint only; ``scope_id`` keeps unrelated sessions off one bucket.

    ``scope_id`` (pass ``_cache_scope_from_session_id(session_id)``) keeps unrelated sessions — independent
    conversations, main vs. child/subagent, sibling children — from concentrating onto the same bucket
    merely because their static prefix matches (see #78941), while still letting recurring cron fires of one
    job share a stable key across their timestamped session_ids (the original #51395/#52295 fix this built
    on). Sorting tools by name keeps the hash insertion-order independent.
    """
    if not instructions and not tools:
        return None
    tools_part = ""
    if tools:
        sorted_tools = sorted(
            (t for t in tools if isinstance(t, dict)), key=lambda t: str(t.get("name") or t.get("type") or ""),
        )
        tools_part = json.dumps(sorted_tools, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    # \x00 separators so a boundary can't be forged by content containing the same bytes.
    content = f"{scope_id}\x00{instructions or ''}\x00{tools_part}"
    return "pck_" + hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:24]


def _profile_declared_efforts(provider: Any, model: Optional[str], base_url: Any = None) -> Optional[tuple]:
    """Provider-profile-declared reasoning-effort vocabulary, or None (fail-open).

    Resolves by endpoint host first, then by provider name: a ``custom:<name>`` entry pointed
    at a host with a registered profile must follow that host's vocabulary, not the generic
    custom declaration. Lazy import: provider plugins import this transport during registry
    discovery.
    """
    try:
        from agent.reasoning_effort import declared_route_efforts
        from providers import get_provider_profile

        # The user's per-model ``reasoning_efforts`` for THIS route (base_url, else provider name)
        # outranks any profile's generic vocabulary (#164122).
        if user_declared := declared_route_efforts(str(provider or ""), model, str(base_url or "") or None):
            return user_declared
        name = str(provider or "").strip().lower()
        declared = None
        if base_url:
            from agent.model_metadata import _infer_provider_from_url

            inferred = _infer_provider_from_url(str(base_url))
            if inferred and inferred != name:
                inferred_profile = get_provider_profile(inferred)
                if inferred_profile is not None:
                    declared = inferred_profile.supported_reasoning_efforts(model)
        if declared is None:
            profile = get_provider_profile(name) if name else None
            declared = profile.supported_reasoning_efforts(model) if profile is not None else None
    except Exception as exc:
        logger.debug("profile-declared efforts lookup failed: %s", exc)
        return None
    return None if declared is None else tuple(declared)


def _is_azure_foundry_responses(params: dict[str, Any]) -> bool:
    """True for Microsoft Foundry's Responses API (provider id, else host match — not substring)."""
    from utils import base_url_host_matches

    if str(params.get("provider") or "").strip().lower() == "azure-foundry":
        return True
    return base_url_host_matches(str(params.get("base_url") or ""), "services.ai.azure.com")


def _is_post_tool_replay(messages: Optional[list[dict[str, Any]]]) -> bool:
    """True when ``messages`` end on a tool-result run issued by the preceding assistant turn.

    Azure Foundry rejects only this post-tool shape when encrypted reasoning is
    replayed, so only the *trailing* messages are checked (a whole-history scan
    would make suppression sticky). Call ids resolve like ``_chat_messages_to_responses_input``.
    """
    from agent.codex_responses_adapter import _canonical_call_id_from_fc, _split_responses_tool_id

    def _pair_ids(raw: Any, explicit: Any = None) -> set:
        embedded_call_id, item_id = _split_responses_tool_id(raw)
        ids = {embedded_call_id} if embedded_call_id else set()
        if isinstance(explicit, str) and explicit.strip():
            ids.add(explicit.strip())
        if not ids and isinstance(raw, str) and raw.strip():
            ids.add(raw.strip())
        canonical = _canonical_call_id_from_fc(item_id)
        if canonical:
            ids.add(canonical)
        return ids

    trailing = set()
    for msg in reversed(messages or ()):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "system":
            continue
        if role == "tool":
            ids = _pair_ids(msg.get("tool_call_id"))
            if not ids:
                return False
            trailing |= ids
            continue
        # First non-tool message must be the assistant turn that issued the run.
        if role != "assistant":
            return False
        return any(
            trailing & _pair_ids(call.get("id"), call.get("call_id"))
            for call in msg.get("tool_calls") or []
            if isinstance(call, dict)
        )
    return False


def _is_azure_responses(params: dict[str, Any]) -> bool:
    """True for any Azure-hosted Responses endpoint: the ``azure-foundry`` provider, a resource-level
    ``*.openai.azure.com`` host, or the project-scoped ``*.services.ai.azure.com`` gateway."""
    from utils import base_url_host_matches

    if str(params.get("provider") or "").strip().lower() == "azure-foundry":
        return True
    base_url = str(params.get("base_url") or "")
    return base_url_host_matches(base_url, "openai.azure.com") or base_url_host_matches(base_url, "services.ai.azure.com")


def _newest_reasoning_only(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy of ``messages`` keeping ``codex_reasoning_items`` only on the newest assistant row that has any.
    Foundry rejects a request that replays encrypted reasoning from more than one prior response (HTTP 400
    "Conflicting authenticated continuation identities", #105369). ``compaction`` checkpoints stay everywhere.
    A trimmed row is marked ``codex_reasoning_trimmed`` so the converter still drops its ``msg_*`` id (#97427)."""
    out: list[dict[str, Any]] = []
    newest_kept = False
    for msg in reversed(messages):
        items = msg.get("codex_reasoning_items") if isinstance(msg, dict) and msg.get("role") == "assistant" else None
        if isinstance(items, list) and any(isinstance(i, dict) and not is_compaction_item(i) for i in items):
            if newest_kept:
                checkpoints = [i for i in items if is_compaction_item(i)]
                msg = dict(msg, codex_reasoning_trimmed=True)
                if checkpoints:
                    msg["codex_reasoning_items"] = checkpoints
                else:
                    msg.pop("codex_reasoning_items")
            newest_kept = True
        out.append(msg)
    out.reverse()
    return out


def _native_compaction_active(context_management: Any) -> bool:
    """True only when the caller's eligibility gate produced a non-empty payload.

    Every native-compaction wire effect hangs off this predicate, so a persisted
    checkpoint cannot keep reshaping requests after the gate closes.
    """
    return isinstance(context_management, list) and bool(context_management)


def _carries_video_items(items: Any) -> bool:
    """True when converted input holds a video reference or a replayed video call (the tool must be declared)."""
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "").startswith("video_"):
            return True
        content = item.get("content")
        if isinstance(content, list) and any(
            isinstance(p, dict) and p.get("type") == "input_video_reference" for p in content
        ):
            return True
    return False


def _coerce_timeout(timeout: Any) -> Optional[float]:
    """Finite positive number -> float; anything else (None, bool, str, inf) -> None."""
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and 0 < float(timeout) < float("inf"):
        return float(timeout)
    return None


def _sends_all_turns(model: Any, params: dict[str, Any]) -> bool:
    """``reasoning.context: "all_turns"`` goes only to api.openai.com models in the live-verified family
    table (gpt-5.4/5.5 default to ``current_turn`` and discard replayed earlier-turn blobs without it;
    o-series and gpt-5.1-5.3 400 on it). Never the ChatGPT Codex backend: acceptance there is unverified."""
    from agent.codex_responses_adapter import openai_reasoning_family

    return (
        params.get("is_codex_backend") is not True and _is_openai_api_origin(params.get("base_url"))
        and openai_reasoning_family(model) is not None
    )


def _reasoning_fields(
    model: str, params: dict[str, Any], *, effort: Any, enabled: bool, replay_encrypted_reasoning: bool,
    is_xai_responses: bool, profile_reasoning: bool, all_turns: bool = False,
    persistent_mode: Optional[str] = None,
) -> dict[str, Any]:
    """``reasoning`` / ``include`` request fields for the endpoint family.

    xAI 400s on ``reasoning.effort`` outside its allowlist; a ``profile_reasoning`` endpoint
    (``ProviderProfile.responses_profile_reasoning``) takes the verbatim ``profile_reasoning``
    payload plus ``summary: "auto"`` and never ``include``. A disabled ask resolved to
    ``effort="none"`` is sent as ``{"effort": "none"}`` — the wire has no other way to switch
    a reasoning model's default effort off (#75227). ``all_turns`` adds ``context: "all_turns"``
    so the model renders replayed reasoning from earlier user turns (``_sends_all_turns``).
    When ``persistent_mode == "responses_api"`` (public OpenAI Responses API), ``reasoning.effort``
    is omitted and ``reasoning.experimental.persistent.deadline`` is set to ``"24h"`` instead.
    """
    include = ["reasoning.encrypted_content"] if replay_encrypted_reasoning else []
    fields: dict[str, Any] = {}
    if enabled and is_xai_responses:
        from agent.model_metadata import grok_supports_reasoning_effort

        fields["include"] = include
        if grok_supports_reasoning_effort(model):
            fields["reasoning"] = {"effort": effort}
    elif enabled:
        if profile_reasoning:
            if params.get("profile_reasoning") is not None:
                # Request a reasoning summary so the Responses API actually returns reasoning text:
                # without ``summary: "auto"`` such endpoints return reasoning items with no summary and
                # Hermes persists empty reasoning/thinking content — the same loss the generic branch
                # below avoids (#46527).
                fields["reasoning"] = {**params["profile_reasoning"], "summary": "auto"}
        elif persistent_mode == "responses_api":
            fields["reasoning"] = {
                "experimental": {"persistent": {"deadline": _PERSISTENT_DEADLINE}},
                "summary": "auto",
            }
            fields["include"] = include
        else:
            fields["reasoning"] = {"effort": effort, "summary": "auto", **({"context": "all_turns"} if all_turns else {})}
            fields["include"] = include
    elif not profile_reasoning and not is_xai_responses:
        fields["include"] = []
        if effort == "none":
            fields["reasoning"] = {"effort": "none"}
    return fields


class ResponsesApiTransport(ProviderTransport):
    """Transport for api_mode='codex_responses'."""

    # Codex response.status -> OpenAI finish_reason (caller checks incomplete_details).
    _STOP_REASON_MAP = {"completed": "stop", "incomplete": "length", "failed": "stop", "cancelled": "stop"}

    # Issuer kind of the most recent build_kwargs/convert_messages call (normalize_response fallback).
    _last_issuer_kind: Optional[str] = None
    _last_issuer_model: Optional[str] = None
    # ``{wire_alias: original}`` of the most recent build_kwargs. None = no request built (legacy map).
    _last_wire_aliases: Optional[dict[str, str]] = None
    # Wire models that 400'd on ``reasoning.context`` this session (the transport is cached per agent).
    _all_turns_rejected: frozenset = frozenset()
    _last_sent_all_turns: bool = False
    # ``(turn_id, thread_scope, token)`` of the sticky Codex routing token received on the
    # first response of the current turn. Sticky for the whole turn; a new turn never sees it.
    _codex_turn_state: Optional[tuple[str, str, str]] = None

    def record_codex_turn_state(self, *, turn_id: Optional[str], scope: Optional[str], token: Optional[str]) -> bool:
        """Record ``x-codex-turn-state`` for ``(turn_id, thread_scope)`` (first value wins).

        The Codex backend returns this sticky-routing token on the first response of a turn
        and expects every later request of the SAME turn to replay it unchanged (retries,
        tool-call continuations). A different turn or logical thread scope must not inherit it.
        """
        turn = str(turn_id or "")
        thread_scope = str(scope or "")
        value = str(token or "")
        if not turn or not thread_scope or not value:
            return False
        current = getattr(self, "_codex_turn_state", None)
        if isinstance(current, tuple) and len(current) == 3 and current[:2] == (turn, thread_scope):
            return False
        self._codex_turn_state = (turn, thread_scope, value)
        return True

    def _codex_turn_state_for(self, *, turn_id: Optional[str], scope: Optional[str]) -> Optional[str]:
        turn = str(turn_id or "")
        thread_scope = str(scope or "")
        current = getattr(self, "_codex_turn_state", None)
        if turn and isinstance(current, tuple) and len(current) == 3 and current[:2] == (turn, thread_scope):
            return current[2]
        return None

    def _codex_affinity_headers(self, kwargs: dict, params: dict, cache_scope: str) -> dict[str, Any]:
        """Codex cache-affinity headers: hyphenated ``session-id`` / ``thread-id`` carrying the
        rotation-stable logical scope, ``x-client-request-id`` following the thread id, the client
        identity unless a caller already set ``originator``, and this turn's routing token if captured.
        """
        thread_id = _bounded_prompt_cache_key(cache_scope)
        headers: dict[str, Any] = {
            "session-id": thread_id,
            "thread-id": thread_id,
            "x-client-request-id": thread_id,
        }
        existing = kwargs.get("extra_headers")
        present = {str(name).lower() for name in existing} if isinstance(existing, dict) else set()
        if "originator" not in present:
            official = is_official_codex_base_url(str(params.get("base_url") or ""))
            headers["originator"] = "hermes-agent" if official else "codex_cli_rs"
        turn_state = self._codex_turn_state_for(turn_id=params.get("turn_id"), scope=thread_id)
        if turn_state:
            headers["x-codex-turn-state"] = turn_state
        return {k: v for k, v in headers.items() if v}

    def reject_all_turns(self, error: Any) -> bool:
        """400 naming ``reasoning.context``/``all_turns`` on a request that carried the opt-in: omit it for that
        model for the rest of the session. False otherwise, so it buys at most one retry per model."""
        text = str(error).lower()
        if not self._last_sent_all_turns or getattr(error, "status_code", None) not in (400, None) or not (
            "reasoning.context" in text or "all_turns" in text
        ):
            return False
        self._all_turns_rejected = self._all_turns_rejected | {self._last_issuer_model}
        self._last_sent_all_turns = False
        logger.warning("reasoning.context rejected by %s; omitting it for this session", self._last_issuer_model)
        return True

    def drop_unverified_replay(self, *message_lists: Any) -> int:
        """First ``invalid_encrypted_content`` rung: drop the replayed blobs the failing request could not vouch
        for (not stamped by exactly its endpoint + model), keeping the session's own continuity. Returns the
        count removed from the first list; 0 means only the route's own blobs were sent."""
        from agent.codex_responses_adapter import strip_unverified_reasoning_items

        if self._last_issuer_kind is None or self._last_issuer_model is None:
            return 0
        removed = [
            strip_unverified_reasoning_items(msgs, issuer_kind=self._last_issuer_kind, issuer_model=self._last_issuer_model)
            for msgs in message_lists
        ]
        return removed[0] if removed else 0

    @property
    def api_mode(self) -> str:
        return "codex_responses"

    def _resolve_issuer_kind(self, params: dict[str, Any], endpoint: Any = None) -> str:
        """Classify the current Responses endpoint from transport params (stashed for normalize_response)."""
        from agent.codex_responses_adapter import _classify_responses_issuer, responses_endpoint_quirks

        base_url = params.get("base_url")
        self._last_issuer_kind = _classify_responses_issuer(
            is_xai_responses=params.get("is_xai_responses") is True,
            is_codex_backend=params.get("is_codex_backend") is True,
            base_url=base_url,
            endpoint=endpoint if endpoint is not None else responses_endpoint_quirks(base_url),
        )
        return self._last_issuer_kind

    def convert_messages(self, messages: list[dict[str, Any]], **kwargs) -> Any:
        """Convert OpenAI chat messages to Responses API input items."""
        from agent.codex_responses_adapter import (
            _chat_messages_to_responses_input, _wire_model_identity, responses_endpoint_quirks,
        )

        self._last_issuer_model = _wire_model_identity(kwargs.get("model"))
        endpoint = kwargs.get("endpoint") or responses_endpoint_quirks(kwargs.get("base_url"))
        return _chat_messages_to_responses_input(
            messages, is_xai_responses=kwargs.get("is_xai_responses") is True,
            drop_replay_item_ids=not endpoint.replay_item_ids,
            replay_encrypted_reasoning=bool(kwargs.get("replay_encrypted_reasoning", True)),
            current_issuer_kind=self._resolve_issuer_kind(kwargs, endpoint),
            current_issuer_model=self._last_issuer_model,
            native_compaction_eligible=_native_compaction_active(kwargs.get("context_management")),
            client_video_read=kwargs.get("client_video_read") is True,
        )

    def convert_tools(self, tools: Optional[list[dict[str, Any]]]) -> Any:
        """Convert OpenAI tool schemas to Responses API function definitions."""
        from agent.codex_responses_adapter import _responses_tools

        return _responses_tools(tools)

    def build_kwargs(
        self, model: str, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None, **params,
    ) -> dict[str, Any]:
        """Build Responses API kwargs (calls convert_messages/convert_tools internally).

        params: instructions, reasoning_config ({effort, enabled}), session_id (transcript id),
        cache_scope_id (rotation-stable logical scope for the cache key / Codex affinity headers /
        xAI conv header), turn_id (current turn, keys the Codex sticky-routing token replay),
        max_tokens, timeout, request_overrides, provider, base_url,
        is_codex_backend, is_xai_responses, profile_reasoning, context_management,
        replay_encrypted_reasoning. Endpoint quirks (item-id replay, cache key, issuer stamp, reasoning
        shape) are resolved from ``base_url`` via ``responses_endpoint_quirks``.

        params: instructions: str — system prompt (extracted from messages[0] if not given)
        reasoning_config: dict | None — {effort, enabled} session_id: str | None — transcript/session id;
        used for the cache-scope fallback when no ``cache_scope_id`` is given — the Codex
        ``session-id`` / ``thread-id`` affinity headers never carry it
        cache_scope_id: str | None — rotation-stable logical scope id (compression-lineage root;
        see agent/prompt_cache_scope.py). Preferred over session_id when deriving the prompt_cache_key
        content hash, the Codex ``session-id`` / ``thread-id`` / ``x-client-request-id`` headers and the
        xAI x-grok-conv-id header. Keeps the cache warm across context-compression session rotation (#79017)
        turn_id: str | None — the current turn's id; the Codex ``x-codex-turn-state`` token captured for
        this turn is replayed only for the same turn and thread scope
        max_tokens: int | None — max_output_tokens timeout: float | None — per-request timeout forwarded to
        the SDK request_overrides: dict | None — extra kwargs merged in provider: str | None — provider name
        for backend-specific logic base_url: str | None — endpoint URL base_url_hostname: str | None —
        hostname for backend detection is_codex_backend: bool — chatgpt.com/backend-api/codex
        is_xai_responses: bool — xAI/Grok backend profile_reasoning: dict | None — the claiming profile's
        ``reasoning_payload`` (sent verbatim on ``responses_profile_reasoning`` endpoints)
        """
        from agent.prompt_builder import DEFAULT_AGENT_IDENTITY

        instructions = params.get("instructions", "")
        payload_messages = messages
        if not instructions and messages and messages[0].get("role") == "system":
            instructions = str(messages[0].get("content") or "").strip()
            payload_messages = messages[1:]
        instructions = instructions or DEFAULT_AGENT_IDENTITY

        from agent.codex_responses_adapter import apply_developer_instructions_if_needed, responses_endpoint_quirks

        endpoint = responses_endpoint_quirks(params.get("base_url"))
        is_codex_backend = params.get("is_codex_backend") is True
        is_xai_responses = params.get("is_xai_responses") is True
        # Foundry 400s on encrypted-reasoning replay only in the post-tool follow-up turn.
        replay_encrypted_reasoning = bool(params.get("replay_encrypted_reasoning", True)) and not (
            _is_azure_foundry_responses(params) and _is_post_tool_replay(payload_messages)
        )
        # Own predicate: #101243 may narrow _is_azure_foundry_responses to the project gateway, and the
        # multi-item rejection happens on resource-level hosts too.
        if replay_encrypted_reasoning and _is_azure_responses(params):
            payload_messages = _newest_reasoning_only(payload_messages)
        # One predicate decides whether context_management goes out AND whether the converter may replay a checkpoint.
        context_management = params.get("context_management")
        native_compaction_active = _native_compaction_active(context_management)

        # Lazy: provider plugins import this transport during model_metadata init.
        from agent.model_metadata import strip_codex_context_variant_suffix as _strip_ctx_variant
        request_overrides = params.get("request_overrides") or {}
        # An override may rewrite the wire model; provenance must be stamped with what actually goes out.
        wire_model = _strip_ctx_variant(request_overrides.get("model", model))

        persistent_mode = _persistent_wire_mode(wire_model, params)
        reasoning_effort, reasoning_enabled = _resolve_reasoning(wire_model, params)
        response_tools, self._last_wire_aliases = _alias_wire_tools(
            self.convert_tools(tools), params, is_xai_responses, is_codex_backend,
        )
        response_tools = _attach_persistent_clock_tool(response_tools, self._last_wire_aliases, persistent_mode)

        # GPT-6.3 Astra's client video_read tool exists only on the OpenAI API (the Codex backend 400s it).
        from agent.transports.video_read import WIRE_TOOL, model_reads_video
        client_video_read = (
            not is_codex_backend and _is_openai_api_origin(params.get("base_url")) and model_reads_video(wire_model)
        )
        kwargs: dict[str, Any] = {
            # ``-900k`` picker variants are Hermes-side aliases; the backend knows only the base slug.
            "model": wire_model,
            "instructions": instructions,
            "input": self.convert_messages(
                payload_messages, is_xai_responses=is_xai_responses, endpoint=endpoint,
                replay_encrypted_reasoning=replay_encrypted_reasoning, base_url=params.get("base_url"),
                is_codex_backend=is_codex_backend, context_management=context_management, model=wire_model,
                client_video_read=client_video_read,
            ),
            "store": False,
        }
        if client_video_read and _carries_video_items(kwargs["input"]):
            response_tools = [*(response_tools or []), dict(WIRE_TOOL)]
        # ``tools`` MUST be omitted when empty: the openai SDK iterates it without a None guard.
        if response_tools:
            kwargs["tools"] = response_tools
            kwargs["tool_choice"] = "auto"
            kwargs["parallel_tool_calls"] = True
        if native_compaction_active:
            kwargs["context_management"] = context_management

        session_id = params.get("session_id")
        # Content-addressed (instructions + tools) within a logical scope that survives
        # compression rotation; session_id itself stays untouched for transcript isolation.
        _cache_scope = _cache_scope_from_session_id(params.get("cache_scope_id") or session_id)
        cache_key = _content_cache_key(instructions, response_tools, _cache_scope) or _cache_scope
        # xAI takes prompt_cache_key in extra_body (below); endpoints declaring
        # ``responses_prompt_cache_key=False`` opt out entirely.
        if endpoint.prompt_cache_key and not is_xai_responses and cache_key:
            kwargs["prompt_cache_key"] = cache_key

        cache_retention = _default_prompt_cache_retention_for_request(model, params.get("base_url"))
        if cache_retention:
            kwargs.setdefault("prompt_cache_retention", cache_retention)

        self._last_sent_all_turns = (
            reasoning_enabled and persistent_mode is None
            and _sends_all_turns(wire_model, params) and wire_model not in self._all_turns_rejected
        )
        kwargs.update(_reasoning_fields(
            wire_model, params, effort=reasoning_effort, enabled=reasoning_enabled,
            replay_encrypted_reasoning=replay_encrypted_reasoning,
            is_xai_responses=is_xai_responses, profile_reasoning=endpoint.profile_reasoning,
            all_turns=self._last_sent_all_turns, persistent_mode=persistent_mode,
        ))
        # agent.text_verbosity -> top-level ``text.verbosity`` (#20203). Unset sends nothing;
        # xAI's /responses rejects unknown top-level fields, same as service_tier below.
        text_verbosity = params.get("text_verbosity")
        if text_verbosity and not is_xai_responses:
            kwargs["text"] = {"verbosity": text_verbosity}
        if request_overrides:
            kwargs.update(request_overrides)
            kwargs["model"] = wire_model

        apply_developer_instructions_if_needed(
            kwargs, wire_model, is_xai_responses=is_xai_responses,
            system_prompt=instructions, keep_instructions="instructions" in request_overrides,
        )

        # ``prompt_cache_options`` is not a Responses.create() kwarg in the OpenAI SDK, so a
        # top-level copy (e.g. from request_overrides) fails the call with TypeError before any
        # request is sent, on every route. Endpoints that manage cache lifetime own it
        # server-side; a proxy that accepts the field gets it via request_overrides
        # ``extra_body``, which the SDK merges into the body post-transform.
        if kwargs.pop("prompt_cache_options", None) is not None:
            global _PROMPT_CACHE_OPTIONS_DROP_WARNED
            if not _PROMPT_CACHE_OPTIONS_DROP_WARNED:
                _PROMPT_CACHE_OPTIONS_DROP_WARNED = True
                logger.warning(
                    "Dropped prompt_cache_options: not a Responses.create() kwarg "
                    "(use request_overrides={'extra_body': ...} for wire-only fields)."
                )

        _sanitize_astra_request_kwargs(
            kwargs, wire_model, params.get("base_url"), wire_aliases=self._last_wire_aliases,
        )

        _bound_prompt_cache_key_field(kwargs)

        # Older xAI models reject ``service_tier`` (HTTP 400); only Grok 4.6 accepts Priority Processing.
        # Grok 4.6 accepts Priority Processing, but continue stripping stale or unsupported tier values on
        # every other xAI path. See #28490 and #84799.
        if is_xai_responses:
            from agent.model_metadata import is_grok_46_family

            if not (is_grok_46_family(model) and kwargs.get("service_tier") == "priority"):
                kwargs.pop("service_tier", None)

        # Forward per-request timeout to the SDK (providers.<id>.request_timeout_seconds).
        timeout = _coerce_timeout(kwargs.get("timeout", params.get("timeout")))
        if timeout is not None:
            kwargs["timeout"] = timeout
        else:
            kwargs.pop("timeout", None)

        if is_codex_backend:
            # SDK kwarg -> HTTP headers. The ChatGPT Codex subscription backend derives prompt-cache
            # affinity from the hyphenated ``session-id`` / ``thread-id`` headers (official Codex CLI
            # shape); an underscore ``session_id`` is dropped by edge proxies and misses the cache.
            headers = self._codex_affinity_headers(kwargs, params, _cache_scope)
            if headers:
                _merge_extra_headers(kwargs, **headers)
        elif params.get("max_tokens") is not None:
            kwargs["max_output_tokens"] = params["max_tokens"]

        if is_xai_responses and session_id:
            # Scoped like the body key so cron fires don't each pin a different xAI backend server.
            _merge_extra_headers(kwargs, **{"x-grok-conv-id": _cache_scope})
            # xAI reads prompt_cache_key from the body; extra_body survives SDK builds whose
            # Responses.stream() dropped the typed kwarg. An explicit request_overrides value wins.
            # Scoped like the body cache key below — otherwise cron's per-fire timestamp in session_id
            # (cron_<id>_<ts>) pins every fire of the same job to a different xAI backend server (#78941).
            # xAI Responses cache-routing — body-level field per
            # https://docs.x.ai/developers/advanced-api-usage/prompt-caching/maximizing-cache-hits. A
            # caller's request_overrides={"prompt_cache_key": ...} lands on the top-level kwarg set above —
            # read it back here so an explicit override actually governs the field xAI reads, instead of
            # being silently outrun by the auto-derived cache_key (#78941).
            existing_extra_body = kwargs.get("extra_body")
            kwargs["extra_body"] = dict(existing_extra_body) if isinstance(existing_extra_body, dict) else {}
            kwargs["extra_body"].setdefault("prompt_cache_key", kwargs.get("prompt_cache_key", cache_key))

        # After request_overrides: a configured ``provider`` block cannot loosen the data_use routing.
        data_use_policy = _data_use_provider_policy(params, model, data_use_requirement(messages))
        if data_use_policy:
            extra_body = dict(kwargs.get("extra_body") or {})
            extra_body["provider"] = {**(extra_body.get("provider") or {}), **data_use_policy}
            kwargs["extra_body"] = extra_body

        _bound_prompt_cache_key_field(kwargs.get("extra_body"))
        return kwargs

    def normalize_response(self, response: Any, **kwargs) -> NormalizedResponse:
        """Normalize Codex Responses API response to NormalizedResponse."""
        from agent.codex_responses_adapter import _normalize_codex_response

        msg, finish_reason = _normalize_codex_response(
            response, issuer_kind=kwargs.get("issuer_kind") or self._last_issuer_kind,
            issuer_model=kwargs.get("issuer_model") or self._last_issuer_model,
        )

        tool_calls = None
        if msg and msg.tool_calls:
            tool_calls = []
            alias_map = self._last_wire_aliases
            for tc in msg.tool_calls:
                provider_data = {
                    key: value for key in ("call_id", "response_item_id", "_codex_output_index")
                    if (value := getattr(tc, key, None)) is not None
                }
                has_fn = hasattr(tc, "function")
                name = tc.function.name if has_fn else getattr(tc, "name", "")
                # Undo only aliases THIS request emitted; the legacy map is for normalize-only call sites.
                if alias_map is None:
                    name = _LEGACY_ALIAS_FALLBACK.get(name, name)
                elif name in alias_map:
                    name = alias_map[name]
                tool_calls.append(ToolCall(
                    id=tc.id if hasattr(tc, "id") else (name or None), name=name,
                    arguments=tc.function.arguments if has_fn else getattr(tc, "arguments", "{}"),
                    provider_data=provider_data or None,
                ))

        provider_data = {
            key: getattr(msg, key, None)
            for key in ("codex_reasoning_items", "codex_message_items", "reasoning_details")
            if msg and getattr(msg, key, None)
        }
        return NormalizedResponse(
            content=msg.content if msg else None, tool_calls=tool_calls, finish_reason=finish_reason or "stop",
            reasoning=getattr(msg, "reasoning", None) if msg else None,
            usage=None,  # Codex usage is extracted separately in normalize_usage()
            provider_data=provider_data or None,
        )

    def validate_response(self, response: Any) -> bool:
        """True if response.output is a non-empty list, or a terminal content_filter refusal.

        An incomplete/content_filter response with no output must reach normalization,
        not a retry. Does NOT check output_text fallback — the caller handles that.
        """
        if response is None:
            return False
        output = getattr(response, "output", None)
        if isinstance(output, list) and output:
            return True
        status = str(getattr(response, "status", "") or "").strip().lower()
        details = getattr(response, "incomplete_details", None)
        raw_reason = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", "")
        return status == "incomplete" and str(raw_reason or "").strip().lower() in {
            "content_filter", "reasoning_deadline_exceeded",
        }

    def preflight_kwargs(
        self, api_kwargs: Any, *, allow_stream: bool = False, drop_replay_item_ids: bool = False,
        sanitize_harmony_tokens: bool = False,
    ) -> dict:
        """Validate and sanitize Codex API kwargs before the call.

        ``drop_replay_item_ids`` mirrors the endpoint quirk (``not responses_endpoint_quirks(url).replay_item_ids``).
        ``sanitize_harmony_tokens`` is for the ChatGPT Codex backend only (rejects literal Harmony tokens).
        """
        from agent.codex_responses_adapter import _preflight_codex_api_kwargs

        normalized = _preflight_codex_api_kwargs(
            api_kwargs, allow_stream=allow_stream, drop_replay_item_ids=drop_replay_item_ids,
            sanitize_harmony_tokens=sanitize_harmony_tokens,
        )
        _bound_prompt_cache_key_field(normalized)
        _bound_prompt_cache_key_field(normalized.get("extra_body"))
        return normalized


# Auto-register on import
from agent.transports import register_transport

register_transport("codex_responses", ResponsesApiTransport)
