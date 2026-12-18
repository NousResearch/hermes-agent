"""Anthropic prompt caching strategy and session TTL resolution.

Default layout: 4 cache_control breakpoints — the static system prefix, the end of the
system prompt, and the last 2 non-system messages (without a static prefix: one system
breakpoint plus the last 3 messages). All markers share one TTL (5m or 1h).
"""

import copy
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List

from agent.prompt_cache_boundary import find_stable_prefix


@dataclass(frozen=True)
class PromptCachePlan:
    """Request-local message and tool sections with their cache markers."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]


def envelope_tool_part_cache_markers_supported(provider: str | None, base_url: str | None) -> bool:
    """Whether the envelope-layout route honors part-level markers on role:tool.

    OpenRouter/Nous Portal relocate a part-level ``cache_control`` onto the ``tool_result``
    block; LiteLLM-style proxies copy parts verbatim, so it lands at ``tool_result.content[0]``
    (non-retryable 400). There, role:tool carries no part markers and the budget reallocates.
    """
    from agent.agent_runtime_helpers import _is_litellm_route

    return not _is_litellm_route((provider or "").strip().lower(), base_url or "")


def is_one_shot_request(messages: list[dict[str, Any]] | None, tools: list[dict[str, Any]] | None) -> bool:
    """True for a request no later call can read back from cache: no tools, no assistant/tool
    turns, at most one user turn (compression summaries, titles, MoA synthesis). A marker there
    only buys a cache write (1.25x input at 5m, 2x at 1h) that nothing ever reads. A caller that
    already decorated the request (a MoA advisor's first iteration, whose prefix later
    iterations replay) decided it will reuse it, so that decision wins over the shape."""
    if tools:
        return False
    msgs = [m for m in messages or [] if isinstance(m, dict)]
    if any("cache_control" in m or _has_part_marker(m.get("content")) for m in msgs):
        return False
    roles = [m.get("role") for m in msgs]
    return roles.count("user") <= 1 and not any(r in ("assistant", "tool") for r in roles)


def _text_part(text: str, cache_marker: dict | None = None) -> dict:
    part: dict = {"type": "text", "text": text}
    if cache_marker is not None:
        part["cache_control"] = cache_marker
    return part


def _apply_cache_marker(msg: dict, cache_marker: dict, native_anthropic: bool = False,
                        tool_part_markers: bool = True) -> None:
    """Add cache_control to a single message, handling all format variations."""
    role = msg.get("role", "")
    content = msg.get("content")

    if role == "tool" and not native_anthropic and not tool_part_markers:
        # LiteLLM-style envelope: a part marker → tool_result.content[0] → non-retryable 400.
        return
    if (role == "tool" and native_anthropic) or content is None or content == "":
        # Native role:tool: top-level marker, the adapter moves it inside tool_result. Empty
        # content: no part can carry it, and OpenRouter rejects a top-level marker on role:tool
        # (silent hang) and ignores it on empty assistant turns — skip those on the envelope.
        if not (role in ("tool", "assistant") and not native_anthropic):
            msg["cache_control"] = cache_marker
    elif isinstance(content, str):
        # Builder-declared boundary: the scaffold carries the breakpoint and the volatile tail
        # rides unmarked. Request-local only — the stored message stays a string.
        msg["content"] = _scaffold_parts(msg, cache_marker) or [_text_part(content, cache_marker)]
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        content[-1]["cache_control"] = cache_marker


def _scaffold_parts(msg: dict, cache_marker: dict | None = None) -> list | None:
    """``[scaffold, tail]`` parts of a string user message with a registered scaffold, the
    marker (if any) on the scaffold; ``find_stable_prefix`` keeps the tail non-blank."""
    content = msg.get("content")
    if msg.get("role") != "user" or not isinstance(content, str):
        return None
    prefix = find_stable_prefix(content)
    return None if prefix is None else [_text_part(prefix, cache_marker), _text_part(content[len(prefix):])]


def _split_unmarked_scaffolds(messages: list[dict[str, Any]]) -> None:
    """Send every registered scaffold message as [scaffold, tail] parts, marked or not (in place).

    Provider caches key on content, and two text parts are different content from one string:
    a skill message split while it held a breakpoint must keep the same parts after the rolling
    marker window moves past it, or the next request re-writes the whole scaffold (#81867).
    Each hit refreshes the scaffold's registry LRU slot, so a scaffold still in history stays
    registered and the failover stripper can still recognise its split.
    """
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and (parts := _scaffold_parts(msg)):
            messages[i] = {**msg, "content": parts}


def _can_carry_marker(msg: dict, native_anthropic: bool, tool_part_markers: bool = True) -> bool:
    """True if a marker on this message is actually honored by the provider.

    Native Anthropic honors every message; the envelope layout only honors markers inside
    content parts (empty content wastes a breakpoint) and ``tool_part_markers=False`` excludes
    role:tool too (400). Must agree with :func:`_apply_cache_marker` (marks the LAST part).
    """
    if native_anthropic:
        return True
    if msg.get("role") == "tool" and not tool_part_markers:
        return False
    content = msg.get("content")
    return isinstance(content[-1], dict) if isinstance(content, list) and content else isinstance(content, str) and content != ""


def _build_marker(ttl: str) -> dict[str, str]:
    """Build a cache_control marker dict for the given TTL ('5m' or '1h')."""
    return {"type": "ephemeral", "ttl": "1h"} if ttl == "1h" else {"type": "ephemeral"}


# Alibaba-family providers (Qwen routes): five-minute context cache, 1h tier rejected. Shared
# with agent_runtime_helpers.anthropic_prompt_cache_policy so the opt-in and the TTL clamp
# never desync. Do NOT narrow this set to extend a TTL — narrowing DISABLES caching.
ALIBABA_FAMILY_PROVIDERS = frozenset({"opencode", "opencode-go", "opencode-zen", "alibaba"})

# 1h-tier ALLOW-list: only routes wire-measured to retain a 1h marker. Other opencode routes
# are UNMEASURED, not known-bad (opencode-go's `ephemeral_5m_input_tokens` label is not
# evidence of the retention window).
MEASURED_1H_PROVIDERS = frozenset({"opencode-go"})

# Models measured to ignore the 1h tier on a MEASURED_1H_PROVIDERS route; consulted only
# there (the same model on its own endpoint is a separate route).
NO_1H_TIER_MODELS = frozenset({"minimax-m2.5"})


def _flat_model(model: str) -> str:
    """Bare model id, tolerating aggregator prefixes (``vendor/model``)."""
    return (model or "").strip().rsplit("/", 1)[-1].lower()


def is_qwen_model(model: str) -> bool:
    """True when ``model`` names a Qwen-family model (shared with anthropic_prompt_cache_policy)."""
    return "qwen" in (model or "").lower()


# ``prompt_caching.cache_ttl: auto`` picks the tier by who paces the session. The 1h tier
# writes at 2x base vs 1.25x for 5m and only pays off when turns are more than five minutes
# apart — a person stepping away and coming back. Machine-paced sessions call every few
# seconds until they finish and never collect the retention, so they stay on 5m.
# Measured on one install (2 days of per-call logs): 63% of interactive cache-write tokens
# were cold re-writes after a 5–60 min idle gap (1h saves ~42% of write cost there), while
# 1h on subagents/cron would have cost ~49% more. ``auto`` is the shipped default
# (hermes_cli/config_defaults.py). ``api_server`` is the API server's platform label and
# ``curator`` the background skill curator (tens of back-to-back calls); both are machine-paced.
AUTO_CACHE_TTL = "auto"
MACHINE_PACED_SOURCES = frozenset({
    "subagent", "cron", "oneshot", "webhook", "kanban", "api", "api_server", "tool", "batch", "curator",
    "a2a", "msgraph_webhook", "gateway_hygiene"})


def auto_cache_ttl_for_source(source: str | None) -> str:
    """The tier ``auto`` resolves to for a session source: ``5m`` for machine-paced sources,
    ``1h`` for everything a human types into (cli, tui, desktop, messaging platforms)."""
    return "5m" if (source or "").strip().lower() in MACHINE_PACED_SOURCES else "1h"


def auto_cache_ttl_for_agent(agent: Any) -> str:
    """Resolve auto, including finite gateway admissions whose launch env was scrubbed."""
    from agent.session_source import session_source_for
    from gateway.session_finite import finite_turn_required
    from gateway.session_policy import active_policy

    agent._cache_ttl_auto = True
    finite = finite_turn_required()
    policy = active_policy()
    if finite is None and policy is not None:
        # Read the frozen admission when turn context is not yet bound at construction.
        finite = json.loads(policy.request_json).get("turn_v1", {}).get("finite", policy.source == "oneshot")
    ttl = "5m" if finite is True else auto_cache_ttl_for_source(
        session_source_for(getattr(agent, "platform", None)))
    # The source's choice, not the route's: the route clamp runs per send (effective_cache_ttl with
    # auto=True), so a chat that starts on a 5m route still gets 1h after switching to a 1h route.
    return ttl


def auto_start_cache_ttl(agent: Any) -> str:
    """The tier an ``auto`` session starts on: the source's choice, a 1h choice starting on 5m until
    the chat's 5m entry first expires (``prompt_cache_lifecycle.tier``)."""
    from agent.prompt_cache_lifecycle.tier import adaptive_start_tier

    return adaptive_start_tier(agent, auto_cache_ttl_for_agent(agent))


def refresh_auto_cache_ttl(agent: Any) -> None:
    """Re-resolve an auto tier after a platform stamp, preserving side agents and explicit pins."""
    if getattr(agent, "_cache_ttl_auto", False) and not getattr(agent, "side_agent", False):
        upgraded = getattr(agent, "_cache_ttl_adaptive", False) and agent._cache_ttl == "1h"
        agent._cache_ttl = auto_start_cache_ttl(agent)
        if upgraded and agent._cache_ttl_adaptive:  # an upgraded session keeps 1h: its prefix carries 1h markers
            agent._cache_ttl = "1h"


def effective_cache_ttl(ttl: str | None, *, model: str = "", provider: str = "", base_url: str = "",
                        auto: bool = False) -> str:
    """Clamp a requested cache TTL to what the destination route supports (``None`` → ``5m``).

    Qwen/Alibaba routes drop ``1h`` (→ ``5m``) except on ``MEASURED_1H_PROVIDERS`` minus
    ``NO_1H_TIER_MODELS``; that check runs BEFORE the generic Qwen clamp, which would swallow it.
    Bedrock keeps auto on 5m for legacy models; an explicit 1h pin is preserved.
    Then the route's declared ceiling (:func:`route_ttl_ceiling`) applies to that result on every
    path: the prompt-cache clock reads the same helper, so what Hermes asks for and what it
    believes never disagree.
    """
    if ttl != "1h":
        return ttl or "5m"
    provider_lower = (provider or "").lower()
    if auto and provider_lower == "bedrock":
        return "5m"
    if provider_lower in MEASURED_1H_PROVIDERS:
        clamped = "5m" if _flat_model(model) in NO_1H_TIER_MODELS else "1h"
    elif _catalog_route(provider, base_url):
        clamped = "1h"  # the catalog route's own ceiling decides, not the model family
    else:
        clamped = "5m" if is_qwen_model(model) or provider_lower in ALIBABA_FAMILY_PROVIDERS else "1h"
    return "5m" if clamped == "5m" or route_ttl_ceiling(provider, base_url) == "5m" else "1h"


# Known wire/protocol tier names (Anthropic markers 5m/1h, OpenAI prompt_cache_options 30m/12h,
# Responses 12h proof, and the DeepSeek default 72h). Configured ``implicit_ttl`` values are not
# restricted to this table: :func:`ttl_seconds` accepts any ``<number><s|m|h|d|w>`` duration.
TTL_SECONDS = {"5m": 300, "30m": 1800, "1h": 3600, "12h": 43200, "72h": 259200}
_CEILING_TIERS = ("5m", "1h")
#: The prompt-cache clock's specs a provider profile may declare (``prompt_cache_spec``).
_CACHE_SPECS = ("anthropic_spec", "openai_spec")
_TTL_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smhdw])\s*$", re.IGNORECASE)
_TTL_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def _parse_ttl_name(value: Any) -> tuple[int, str] | None:
    if not isinstance(value, str):
        return None
    match = _TTL_PATTERN.match(value)
    if match is None:
        return None
    seconds = float(match.group(1)) * _TTL_UNIT_SECONDS[match.group(2).lower()]
    if not math.isfinite(seconds) or seconds < 1:
        return None
    return round(seconds), f"{match.group(1)}{match.group(2).lower()}"


def ttl_seconds(value: Any) -> int | None:
    """Parse a cache-lifetime duration (``24h``, ``72h``, ``90m``, ``2d``, ``1w``) into seconds.

    Configured ``prompt_caching.implicit_ttl`` values are durations, not only the built-in names in
    :data:`TTL_SECONDS`; ``None`` when the value is not a positive duration.
    """
    parsed = _parse_ttl_name(value)
    return parsed[0] if parsed is not None else None


def normalize_ttl_name(value: Any) -> str | None:
    """Canonical tier label for a valid duration (``"24 H"`` -> ``"24h"``), or ``None``."""
    parsed = _parse_ttl_name(value)
    return parsed[1] if parsed is not None else None


def _route_names(provider: str, base_url: str) -> list[str]:
    """Canonical provider names a route answers to: the configured name, then the provider whose
    host serves ``base_url`` (a ``custom`` endpoint at the Nous Portal is the Nous route)."""
    from agent.model_metadata import _infer_provider_from_url
    from providers import get_provider_profile

    names: list[str] = []
    for name in ((provider or "").strip().lower(), _infer_provider_from_url(base_url) if base_url else None):
        profile = get_provider_profile(name) if name else None
        for candidate in (name, getattr(profile, "name", None)):
            if candidate and candidate not in names:
                names.append(candidate)
    return names


def _catalog_route(provider: str, base_url: str) -> bool:
    from providers import get_provider_profile

    return any(getattr(get_provider_profile(n), "prompt_cache_markers_from_catalog", False)
               for n in _route_names(provider, base_url))


def catalog_cache_markers(provider: str, base_url: str = "", model: str = "", api_key: str = "") -> bool | None:
    """Whether the route's ``/models`` catalog prices ``model`` with a cache-write rate (explicit
    ``cache_control`` caching), on a provider that declares ``prompt_cache_markers_from_catalog``.
    None when the route declares nothing, or its catalog (or the model's row) is unavailable."""
    from agent.model_metadata import fetch_endpoint_model_metadata
    from providers import get_provider_profile

    profile = next((p for p in map(get_provider_profile, _route_names(provider, base_url))
                    if getattr(p, "prompt_cache_markers_from_catalog", False)), None)
    if profile is None or not model:
        return None
    row = fetch_endpoint_model_metadata(base_url or profile.base_url, api_key=api_key or "").get(model)
    if not isinstance(row, dict) or not isinstance(row.get("pricing"), dict):
        return None
    try:
        rate = float(row["pricing"].get("cache_write") or 0)
    except (TypeError, ValueError):
        return False
    return math.isfinite(rate) and rate > 0  # the catalog lists free / automatic caching as "0.0000000000"


def learned_or_catalog_markers(provider: str, base_url: str = "", model: str = "", api_key: str = "") -> bool | None:
    """Whether a Chat Completions request to ``model`` should carry markers: what Hermes learned from
    this route's own usage (``prompt_cache_routes.marker_preference``) first, then its catalog."""
    from agent.prompt_cache_routes import marker_preference

    learned = marker_preference(provider, base_url, model)
    return learned if learned is not None else catalog_cache_markers(provider, base_url, model, api_key)


def route_ttl_ceiling(provider: str, base_url: str = "") -> str | None:
    """Longest cache tier the route keeps, or None when it keeps whatever is asked for.

    Data, not code: config ``prompt_caching.route_ttl_ceilings: {<provider>: 5m|1h}`` wins, else the
    provider profile's ``prompt_cache_max_ttl``. A route that silently keeps less than it is asked
    for gets a ``5m`` ceiling so it is never asked for (or billed) the dearer tier; a gateway that
    keeps 1h declares ``1h`` so the prompt-cache clock trusts the tier it sends.
    """
    from hermes_cli.config import load_config_readonly
    from providers import get_provider_profile

    names = _route_names(provider, base_url)
    section = load_config_readonly().get("prompt_caching")
    # Runs on every send: a malformed (non-mapping) section or override table counts as absent.
    overrides = section.get("route_ttl_ceilings") if isinstance(section, dict) else None
    for name in names:
        if isinstance(overrides, dict) and name in overrides:
            value = overrides[name]
            return value if value in _CEILING_TIERS else None
    for name in names:
        ceiling = getattr(get_provider_profile(name), "prompt_cache_max_ttl", None)
        if ceiling in _CEILING_TIERS:
            return ceiling
    return None


def declared_cache_spec(provider: str, base_url: str = "") -> str | None:
    """The prompt-cache spec the route's provider profile declares (``prompt_cache_spec``), or None.

    A runtime that places its own cache markers (Claude Code behind an external-process provider)
    sends Hermes' payload without any, so the payload cannot tell the clock which spec governs it.
    Read per call: a plugin that must also load on older cores assigns the field after construction.
    """
    from providers import get_provider_profile

    for name in _route_names(provider, base_url):
        spec = getattr(get_provider_profile(name), "prompt_cache_spec", None)
        if spec in _CACHE_SPECS:
            return spec
    return None


def _implicit_ttl_entry(entry: Any, model: str) -> str | None:
    """Resolve one ``implicit_ttl`` provider entry: a duration string for the whole provider, or a
    model -> duration mapping (with optional ``"*"`` fallback) for per-model lifetimes."""
    if isinstance(entry, dict):
        if model:
            wanted = model.strip()
            for key in (wanted, wanted.lower()):
                if key in entry:
                    label = normalize_ttl_name(entry[key])
                    if label is not None:
                        return label
            lowered = {str(k).strip().lower(): v for k, v in entry.items() if isinstance(k, str)}
            if wanted.lower() in lowered:
                label = normalize_ttl_name(lowered[wanted.lower()])
                if label is not None:
                    return label
        return normalize_ttl_name(entry.get("*"))
    return normalize_ttl_name(entry)


def route_implicit_ttl(provider: str, base_url: str = "", model: str = "") -> str | None:
    """How long an automatic (marker-less) prefix cache on this route/model keeps entries, when the
    route declares it beyond the OpenAI-spec 30-minute floor.

    Data, not code: config ``prompt_caching.implicit_ttl`` accepts a provider-wide duration
    ``{<provider>: <duration>}`` (e.g. ``{deepseek: 24h}``) or a per-model mapping
    ``{<provider>: {<model>: <duration>, "*": <duration>}}`` (e.g.
    ``{openrouter: {"anthropic/claude-sonnet-4.6": 1h, "deepseek/deepseek-chat": 24h}}``). The lookup
    uses the session's provider/base-url aliases and its model; durations are parsed by
    :func:`ttl_seconds`. Returns the normalized duration label, or ``None`` when unconfigured/invalid
    (the clock keeps its 30-minute assumption).
    """
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("prompt_caching")
    # Runs on every send: a malformed (non-mapping) section or override table counts as absent.
    overrides = section.get("implicit_ttl") if isinstance(section, dict) else None
    if not isinstance(overrides, dict):
        return None
    normalized = {str(k).strip().lower(): v for k, v in overrides.items() if isinstance(k, str)}
    for name in _route_names(provider, base_url):
        label = _implicit_ttl_entry(normalized.get(name.strip().lower()), model)
        if label is not None:
            return label
    return None


def _apply_system_cache_markers(
    message: dict, cache_marker: dict, static_system_prefix: str | None, *,
    native_anthropic: bool, mark_suffix: bool = True, fallback_to_whole: bool = True,
    session_system_prompt: str | None = None, mark_session_end: bool = True,
) -> int:
    """Mark the static system prefix (and optionally the full prompt); returns markers applied.

    The stored system prompt stays one string, split only in the request. ``mark_suffix=False``
    is the tool-cache-plan layout (suffix budget spent on the tools array); ``fallback_to_whole=
    False`` marks nothing when the split is impossible. When the prompt IS the prefix the whole
    message is one block — never an empty text block (400).

    ``session_system_prompt`` is the prompt built once per session, before the API-time
    ephemeral addition (a subagent's per-task text, a personality). When the content carries
    such a tail the request sends three parts. The end of the whole prompt is always marked, as
    without a tail, so a request whose history changed still reads the tail. The end of the
    session prompt takes a marker too when ``mark_session_end`` (the caller has a breakpoint to
    spare), so sessions that differ only in the tail still read the skills index.
    """
    content = message.get("content")
    if isinstance(static_system_prefix, str) and static_system_prefix and isinstance(content, str) and content.startswith(static_system_prefix):
        suffix = content[len(static_system_prefix):]
        if (mark_suffix and isinstance(session_system_prompt, str) and content.startswith(session_system_prompt)
                and session_system_prompt[len(static_system_prefix):].strip() and content[len(session_system_prompt):].strip()):
            message["content"] = [
                _text_part(static_system_prefix, cache_marker),
                _text_part(session_system_prompt[len(static_system_prefix):], cache_marker if mark_session_end else None),
                _text_part(content[len(session_system_prompt):], cache_marker)]
            return 3 if mark_session_end else 2
        if suffix.strip():
            message["content"] = [_text_part(static_system_prefix, cache_marker),
                                  _text_part(suffix, cache_marker if mark_suffix else None)]
            return 2 if mark_suffix else 1
    elif not fallback_to_whole:
        return 0
    _apply_cache_marker(message, cache_marker, native_anthropic=native_anthropic)
    return 1


def _has_part_marker(content: Any) -> bool:
    return isinstance(content, list) and any(isinstance(part, dict) and "cache_control" in part for part in content)


def strip_anthropic_cache_control(api_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove ``cache_control`` markers and undo decoration-produced list shapes (in place).

    Used before re-decorating after a mid-turn failover. Flattening to a string is restricted
    to the exact shapes :func:`apply_anthropic_cache_control` produces from string content
    (single text part, two- or three-part system split, two-part skill split) so the ``""``-join is
    byte-exact. Marker removal is copy-on-write on part dicts: parts can alias caller-held
    lists and stripping must never rewrite the stored transcript.
    """
    for msg in api_messages:
        if not isinstance(msg, dict):
            continue
        msg.pop("cache_control", None)
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        role = msg.get("role")
        user_pair = role == "user" and len(content) == 2 and all(isinstance(p, dict) for p in content)
        # The skill split is the only decoration marking the FIRST part of a user message, so the
        # marked shape identifies it even after the prefix registry evicted the entry.
        first_part_marked = user_pair and "cache_control" in content[0] and "cache_control" not in content[1]
        first_system_marked = role == "system" and bool(content) and isinstance(content[0], dict) and "cache_control" in content[0]
        if _has_part_marker(content):
            content = msg["content"] = [
                {k: v for k, v in part.items() if k != "cache_control"}
                if isinstance(part, dict) and "cache_control" in part else part for part in content
            ]
        plain_text_parts = content and all(
            isinstance(part, dict) and part.get("type", "text") == "text"
            and isinstance(part.get("text"), str) and set(part.keys()) <= {"type", "text"} for part in content
        )
        if not plain_text_parts:
            continue
        joined = "".join(part["text"] for part in content)
        # An UNMARKED split (outside the marker window) only the registry tells from a genuine
        # two-part user message.
        skill_split = first_part_marked or (user_pair and find_stable_prefix(joined) == content[0]["text"])
        # Two plain system parts are joined as on main. Three are joined only when they are the
        # planner's own split (static / session rest / ephemeral tail), which always marks part 0:
        # a context engine's own three-part system message keeps its boundaries.
        planner_system_split = role == "system" and (len(content) == 2 or (len(content) == 3 and first_system_marked))
        if len(content) == 1 or planner_system_split or skill_split:
            msg["content"] = joined
    return api_messages


def _strip_prior_decoration(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-canonicalise planner output before re-planning (in place on the list, copy-on-write per message).

    Every list-content message is stripped, not just marked ones: an UNMARKED skill split (outside
    the previous request's marker window) left as two parts would get the new breakpoint on its
    volatile tail instead of the scaffold. A shallow copy suffices because the strip is
    copy-on-write on content parts.
    """
    for i, msg in enumerate(messages):
        if isinstance(msg, dict) and ("cache_control" in msg or isinstance(msg.get("content"), list)):
            messages[i] = strip_anthropic_cache_control([dict(msg)])[0]
    return messages


def strip_anthropic_tool_cache_control(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Return copied tools without request-local Anthropic cache markers."""
    cleaned = copy.deepcopy(tools or [])
    for tool in cleaned:
        if isinstance(tool, dict):
            tool.pop("cache_control", None)
    return cleaned


def _count_cache_markers(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
    """Count the wire-visible cache markers in a request-local plan."""
    parts = [p for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list) for p in m["content"]]
    return sum(1 for item in [*messages, *parts, *tools] if isinstance(item, dict) and "cache_control" in item)


def _completed_transaction_endpoint_indexes(messages: list[dict[str, Any]], *, native_anthropic: bool) -> list[int]:
    """Select legal ends of completed tool runs and ordinary turns."""

    def _tool_run_end(start: int) -> int:
        end = start
        while end < len(messages) and isinstance(messages[end], dict) and messages[end].get("role") == "tool":
            end += 1
        return end

    endpoints: list[int] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") == "system":
            index += 1
            continue
        role = message.get("role")

        if role == "assistant" and message.get("tool_calls"):
            result_end = _tool_run_end(index + 1)
            if result_end > index + 1 and _can_carry_marker(messages[result_end - 1], native_anthropic):
                endpoints.append(result_end - 1)
            index = result_end
            continue

        if role == "tool":
            index = _tool_run_end(index)
            continue

        open_turn = (role == "user" and index + 1 < len(messages)) or (
            role == "assistant" and message.get("content") in (None, ""))
        if not open_turn and _can_carry_marker(message, native_anthropic):
            endpoints.append(index)
        index += 1
    return endpoints


def build_prompt_cache_plan(
    api_messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, *,
    cache_ttl: str = "5m", native_anthropic: bool = False, static_system_prefix: str | None = None,
    direct_native_tool_cache: bool = False, tool_part_markers: bool = True,
    session_system_prompt: str | None = None,
) -> PromptCachePlan:
    """Build copy-on-write cache sections for one resolved request destination
    (``tool_part_markers=False`` keeps markers off role:tool parts on LiteLLM-style routes)."""
    planned_tools = strip_anthropic_tool_cache_control(tools)
    if not direct_native_tool_cache or not planned_tools:
        # apply_anthropic_cache_control re-canonicalises prior decoration itself.
        planned_messages = apply_anthropic_cache_control(
            list(api_messages or []), cache_ttl=cache_ttl, native_anthropic=native_anthropic,
            static_system_prefix=static_system_prefix, tool_part_markers=tool_part_markers,
            session_system_prompt=session_system_prompt)
        return PromptCachePlan(messages=planned_messages, tools=planned_tools)

    messages = _strip_prior_decoration(list(api_messages or []))
    marker = _build_marker(cache_ttl)
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        # Tool-cache layout: only the static prefix carries a system-side marker; the
        # volatile suffix's budget is spent on the tools array.
        messages[0] = copy.deepcopy(messages[0])
        _apply_system_cache_markers(messages[0], marker, static_system_prefix,
                                    native_anthropic=True, mark_suffix=False, fallback_to_whole=False)
    planned_tools[-1]["cache_control"] = dict(marker)
    for endpoint in _completed_transaction_endpoint_indexes(messages, native_anthropic=True)[-2:]:
        messages[endpoint] = copy.deepcopy(messages[endpoint])
        _apply_cache_marker(messages[endpoint], marker, native_anthropic=True)
    _split_unmarked_scaffolds(messages)

    return PromptCachePlan(messages=messages, tools=planned_tools)


def apply_anthropic_cache_control(
    api_messages: list[dict[str, Any]], cache_ttl: str = "5m", native_anthropic: bool = False,
    static_system_prefix: str | None = None, tool_part_markers: bool = True,
    session_system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Apply Anthropic cache-control markers to API messages.

    With a matching ``static_system_prefix`` the prefix and full system prompt each get a
    marker and the remaining two go to the latest cacheable non-system messages; otherwise
    the legacy system-and-3 layout applies. Idempotent: prior decoration is stripped from a
    per-message copy first, so a second call (or messages a prior call already planned) can never
    accumulate past 4 markers (#90971). Returns a shallow list copy with deep copies of modified
    messages.
    """
    if not api_messages:
        return api_messages

    messages = _strip_prior_decoration(list(api_messages))
    marker = _build_marker(cache_ttl)

    non_sys = [i for i, m in enumerate(messages) if m.get("role") != "system"
               and _can_carry_marker(m, native_anthropic=native_anthropic, tool_part_markers=tool_part_markers)]
    breakpoints_used = 0
    if messages[0].get("role") == "system":
        messages[0] = copy.deepcopy(messages[0])
        # The session-prompt boundary takes the breakpoint a first call has spare (it has a single
        # message to mark): that write is what lets a session with a different tail read the index.
        breakpoints_used = _apply_system_cache_markers(
            messages[0], marker, static_system_prefix, native_anthropic=native_anthropic,
            session_system_prompt=session_system_prompt, mark_session_end=len(non_sys) < 2)
    for idx in non_sys[-(4 - breakpoints_used):]:
        messages[idx] = copy.deepcopy(messages[idx])
        _apply_cache_marker(messages[idx], marker, native_anthropic=native_anthropic, tool_part_markers=tool_part_markers)
    _split_unmarked_scaffolds(messages)

    return messages
