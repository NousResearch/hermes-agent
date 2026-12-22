"""Account-scoped speed and Daybreak metadata from the existing authenticated Codex catalogue.

Unknown discovery preserves the requested tier. Only an explicit advertised tier
list permits a downgrade; response echoes never drive selection or retries.
Daybreak is the opposite: it is requested only when the catalog explicitly lists it.
"""
from __future__ import annotations

import logging
import time
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)
# Token fingerprints include the origin; token refresh/account changes cannot reuse
# an old entitlement. No raw credentials or identities are retained in this cache.


class _CatalogRecord(NamedTuple):
    """One credential's parsed Codex catalog, published by ONE assignment so a reader never pairs a
    fresh timestamp with stale or missing fields. Index order (0 tiers, 1 fetched-at, 2 programs)
    is kept for callers that index the record positionally."""

    tiers: dict[str, frozenset[str]]  # speed tiers per model
    fetched_at: float
    programs: dict[str, frozenset[str]]  # ``available_access_programs.cyber`` per model
    reasoning_levels: dict[str, frozenset[str]]  # advertised ``supported_reasoning_levels`` per model
    # ``model_messages.persistent_instructions`` (``None`` = missing, use bundled text; ``""`` =
    # disabled) and validated ``persistent_turn_budget`` per model (Codex rust-v0.177.3 reads both).
    persistent_messages: dict[str, tuple[str | None, dict[str, Any] | None]]


_catalogs: dict[str, _CatalogRecord] = {}
_TTL = 3600
_MAX_CATALOGS = 128
DAYBREAK_PROGRAM = "daybreak_blue"


def _advertised_tiers(entry: dict[str, Any]) -> frozenset[str] | None:
    tiers = entry.get("service_tiers")
    if isinstance(tiers, list):
        if any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in tiers):
            return None
        if tiers:
            return frozenset(item["id"] for item in tiers)
    speeds = entry.get("additional_speed_tiers")
    if isinstance(speeds, list) and all(isinstance(item, str) for item in speeds):
        return frozenset({"fast": "priority"}.get(item, item) for item in speeds)
    return frozenset() if tiers == [] else None


def _advertised_cyber_programs(entry: dict[str, Any]) -> frozenset[str] | None:
    programs = entry.get("available_access_programs")
    cyber = programs.get("cyber") if isinstance(programs, dict) else None
    if isinstance(cyber, list) and all(isinstance(item, str) for item in cyber):
        return frozenset(cyber)
    return None


def _advertised_reasoning_levels(entry: dict[str, Any]) -> frozenset[str] | None:
    """``supported_reasoning_levels`` effort slugs advertised by the Codex catalog, or None if absent/malformed."""
    levels = entry.get("supported_reasoning_levels")
    if not isinstance(levels, list):
        return None
    parsed: set[str] = set()
    for item in levels:
        if isinstance(item, dict) and isinstance(item.get("effort"), str) and item["effort"].strip():
            parsed.add(item["effort"].strip().lower())
        elif isinstance(item, str) and item.strip():
            parsed.add(item.strip().lower())
        else:
            return None
    return frozenset(parsed)


def _persistent_turn_budget(value: Any) -> dict[str, Any] | None:
    """``PersistentTurnBudget`` (instructions, deadline_template, budget_seconds, optional
    refresh_interval_seconds), or None when absent/malformed (a malformed budget sets no deadline)."""
    if not isinstance(value, dict):
        return None
    instructions, template, seconds = value.get("instructions"), value.get("deadline_template"), value.get("budget_seconds")
    if not isinstance(instructions, str) or not isinstance(template, str):
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds < 0:
        return None
    refresh = value.get("refresh_interval_seconds")
    if isinstance(refresh, bool) or not isinstance(refresh, int) or refresh <= 0:
        refresh = None  # missing, null or zero keeps the deadline fixed
    return {"instructions": instructions, "deadline_template": template,
            "budget_seconds": seconds, "refresh_interval_seconds": refresh}


def _advertised_persistent_messages(entry: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    messages = entry.get("model_messages")
    if not isinstance(messages, dict):
        return None, None
    instructions = messages.get("persistent_instructions")
    return (instructions if isinstance(instructions, str) else None,
            _persistent_turn_budget(messages.get("persistent_turn_budget")))


def remember_catalog(cache_key: str, entries: list[Any]) -> None:
    """Retain speed, access-program, and reasoning-level metadata, even when a model omits its context window."""
    models, programs, reasoning, persistent = {}, {}, {}, {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("slug"), str):
            continue
        slug = entry["slug"].strip()
        tiers = _advertised_tiers(entry)
        if tiers is not None:
            models[slug] = tiers
        cyber = _advertised_cyber_programs(entry)
        if cyber is not None:
            programs[slug] = cyber
        levels = _advertised_reasoning_levels(entry)
        if levels is not None:
            reasoning[slug] = levels
        persistent[slug] = _advertised_persistent_messages(entry)
    if cache_key not in _catalogs and len(_catalogs) >= _MAX_CATALOGS:
        oldest = min(_catalogs, key=lambda key: _catalogs[key].fetched_at)
        del _catalogs[oldest]
    _catalogs[cache_key] = _CatalogRecord(models, time.time(), programs, reasoning, persistent)


def _fresh_catalog(access_token: str, base_url: str) -> _CatalogRecord | None:
    """This credential's catalog record once it is fresh, else None."""
    from agent import model_metadata as metadata
    key = metadata._codex_oauth_token_fingerprint(access_token, base_url)
    cached = _catalogs.get(key)
    if cached is None or time.time() - cached.fetched_at >= _TTL:
        # Uses the established route/auth guards, headers, positive and negative
        # TTLs. A failed refresh must never consume expired entitlement metadata.
        metadata._fetch_codex_oauth_context_lengths_with_source(access_token, base_url)
        cached = _catalogs.get(key)
    if cached is None or time.time() - cached.fetched_at >= _TTL:
        return None
    return cached


def _tiers_for_model(access_token: str, base_url: str, model: str) -> frozenset[str] | None:
    from agent.codex_context_variants import strip_codex_context_variant_suffix
    cached = _fresh_catalog(access_token, base_url)
    return None if cached is None else cached.tiers.get(strip_codex_context_variant_suffix(model))


def _cyber_programs_for_model(access_token: str, base_url: str, model: str) -> frozenset[str] | None:
    from agent.codex_context_variants import strip_codex_context_variant_suffix
    cached = _fresh_catalog(access_token, base_url)
    return None if cached is None else cached.programs.get(strip_codex_context_variant_suffix(model))


def _reasoning_levels_for_model(access_token: str, base_url: str, model: str) -> frozenset[str] | None:
    from agent.codex_context_variants import strip_codex_context_variant_suffix
    cached = _fresh_catalog(access_token, base_url)
    return None if cached is None else cached.reasoning_levels.get(strip_codex_context_variant_suffix(model))


def persistent_messages_for_model(
    access_token: str, base_url: str, model: str,
) -> tuple[str | None, dict[str, Any] | None] | None:
    """``(persistent_instructions, persistent_turn_budget)`` from this credential's fresh Codex catalog,
    or None when the catalog is unread/stale or does not list the model."""
    from agent.codex_context_variants import _bare_codex_slug, strip_codex_context_variant_suffix
    cached = _fresh_catalog(access_token, base_url)
    if cached is None:
        return None
    slug = strip_codex_context_variant_suffix(_bare_codex_slug(str(model or "")))
    return cached.persistent_messages.get(slug)


def _account_catalog_token(access_token: Any) -> str | None:
    """The ChatGPT OAuth JWT that reads this account's Codex catalog, or None."""
    from hermes_cli.auth_constants import AuthError, _decode_jwt_claims
    # Only a ChatGPT OAuth JWT reads this catalog; a caller's pre-init key (an OpenAI API key on a
    # profile that also has one) is not this account's credential, so use the stored Codex login.
    token = access_token if isinstance(access_token, str) and _decode_jwt_claims(access_token) else None
    if not token:
        try:
            from hermes_cli.auth_codex import resolve_codex_runtime_credentials
            token = resolve_codex_runtime_credentials(read_only=True).get("api_key")
        except AuthError:  # no Codex login on this profile: unknown, never a refusal
            return None
    return token if isinstance(token, str) and token else None


def codex_account_offers_tier(
    model: Any, tier: str, *, base_url: Any = None, access_token: Any = None,
) -> bool | None:
    """Whether the signed-in ChatGPT account's Codex catalog lists ``tier`` for ``model``.

    ``None`` when unknown (no usable token, catalog unreachable, model absent) so callers never refuse
    on a failed lookup. ``access_token`` defaults to the profile's stored Codex OAuth token."""
    from agent.codex_headers import CODEX_AUX_BASE_URL, is_official_codex_base_url
    base = str(base_url or "").strip() or CODEX_AUX_BASE_URL
    if not is_official_codex_base_url(base):
        return None
    token = _account_catalog_token(access_token)
    if token is None:
        return None
    from agent.codex_context_variants import _bare_codex_slug
    supported = _tiers_for_model(token, base, _bare_codex_slug(str(model or "")))
    return None if supported is None else tier in supported


def codex_account_offers_persistent(
    model: Any, *, base_url: Any = None, access_token: Any = None,
) -> bool | None:
    """Whether the signed-in ChatGPT account's Codex catalog lists ``persistent`` in
    ``supported_reasoning_levels`` for ``model`` (``None`` when unknown/unreadable)."""
    from agent.codex_headers import CODEX_AUX_BASE_URL, is_official_codex_base_url
    base = str(base_url or "").strip() or CODEX_AUX_BASE_URL
    if not is_official_codex_base_url(base):
        return None
    token = _account_catalog_token(access_token)
    if token is None:
        return None
    from agent.codex_context_variants import _bare_codex_slug
    levels = _reasoning_levels_for_model(token, base, _bare_codex_slug(str(model or "")))
    return None if levels is None else "persistent" in levels


def with_catalog_efforts(
    efforts: tuple[str, ...], model: Any, base_url: Any = None, *, fetch: bool = False,
) -> tuple[str, ...]:
    """``efforts`` (the built-in ladder) plus the wire levels the signed-in account's Codex catalog lists
    for ``model``, so a model newer than the table keeps its real ceiling. Additive only: the catalog omits
    levels the backend accepts (``none``), so absence proves nothing. Levels describe the model, not an
    expiring entitlement, so a record of any age answers. Only a request passes ``fetch``; labels never
    wait on the network."""
    from agent import model_metadata as metadata
    from agent.codex_headers import CODEX_AUX_BASE_URL, is_official_codex_base_url
    from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS
    base = str(base_url or "").strip() or CODEX_AUX_BASE_URL
    if "max" in efforts or not is_official_codex_base_url(base):
        return efforts
    try:
        token = _account_catalog_token(None)
        if token is None:
            return efforts
        record = _catalogs.get(metadata._codex_oauth_token_fingerprint(token, base))
        if record is None and fetch:
            record = _fresh_catalog(token, base)
    except Exception:  # a catalog read must never break a request or a label
        logger.debug("Codex catalog effort lookup failed for %s", model, exc_info=True)
        return efforts
    slug = metadata.strip_codex_context_variant_suffix(metadata._bare_codex_slug(str(model or "")))
    listed = (record.reasoning_levels.get(slug) if record else None) or ()
    return tuple(level for level in OPENAI_COMPAT_WIRE_EFFORTS if level in efforts or level in listed)


def prime_catalog_efforts(provider: Any, model: Any, base_url: Any = None) -> None:
    """Read the catalog before a ``/reasoning`` menu, so its labels are right ahead of the first message."""
    if str(provider or "").strip().lower() == "openai-codex":
        from agent.reasoning_effort import codex_supported_efforts
        with_catalog_efforts(codex_supported_efforts(model), model, base_url, fetch=True)


_PERSISTENT_ROUTE_PROVIDERS = frozenset({"", "custom", "openai", "openai-api", "openai-codex"})


def _named_route(provider: str, base_url: Any) -> tuple[str, Any, str | None] | None:
    """``(runtime provider, base_url, api_mode)`` a named ``providers:`` / ``custom_providers:`` entry
    (bare name or ``custom:<name>``) runs as: the ``custom`` runtime at the entry's endpoint and its
    declared or URL-detected transport. None when no entry matches. Reads no credential."""
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider

    entry = _get_named_custom_provider(provider, resolve_credentials=False)
    if not entry:
        return None
    url = str(entry.get("base_url") or base_url or "").strip()
    mode = entry.get("api_mode") or (rp._detect_api_mode_for_url(url) if url else None) or "chat_completions"
    return "custom", url, mode


def persistent_offered(
    model: Any, *, provider: Any = None, base_url: Any = None, access_token: Any = None,
) -> bool:
    """Whether Persistent reasoning mode is offered for ``model`` on this route (and, on the
    ChatGPT/Codex subscription, not explicitly excluded by this account's Codex catalog). A named
    connection is judged as the runtime it resolves to, so a named official OpenAI Responses route
    offers it while a chat-completions or relay entry never does."""
    from urllib.parse import urlparse

    from agent.reasoning_effort import is_gpt63_astra_model, route_supports_persistent_reasoning
    from hermes_cli.models import normalize_provider

    if not is_gpt63_astra_model(str(model or "")):
        return False  # no named-provider config lookup for unrelated catalog rows
    normalized_provider = normalize_provider(provider) if provider else None
    api_mode = None
    if (normalized_provider or "") not in _PERSISTENT_ROUTE_PROVIDERS:
        try:
            named = _named_route(str(provider), base_url)
        except Exception:  # an unreadable config never offers it on an unknown route
            logger.debug("named route lookup failed for %s", provider, exc_info=True)
            named = None
        if named is None:
            return False
        normalized_provider, base_url, api_mode = named
    if not route_supports_persistent_reasoning(normalized_provider, str(model or ""), api_mode, base_url):
        return False
    on_codex_sub = normalized_provider == "openai-codex" or (
        (urlparse(str(base_url or "")).hostname or "").lower() == "chatgpt.com"
    )
    return not on_codex_sub or codex_account_offers_persistent(
        model, base_url=base_url, access_token=access_token,
    ) is not False


def daybreak_offered(model: Any, *, provider: Any = None, base_url: Any = None, access_token: Any = None) -> bool:
    """Whether the Daybreak switch is offered for ``model``: the ChatGPT/Codex subscription route, and
    this account's own Codex catalog lists ``daybreak_blue`` for the model. Unknown is False, so the
    switch stays hidden rather than offering something the account may not have."""
    from agent.codex_headers import CODEX_AUX_BASE_URL, is_official_codex_base_url
    from hermes_cli.models import normalize_provider
    if not provider or normalize_provider(provider) != "openai-codex":
        return False
    base = str(base_url or "").strip() or CODEX_AUX_BASE_URL
    if not is_official_codex_base_url(base):
        return False
    token = _account_catalog_token(access_token)
    if token is None:
        return False
    from agent.codex_context_variants import _bare_codex_slug
    programs = _cyber_programs_for_model(token, base, _bare_codex_slug(str(model or "")))
    return bool(programs) and DAYBREAK_PROGRAM in programs


def apply_daybreak(agent: Any, overrides: dict[str, Any]) -> None:
    """Add ``access_programs.cyber: daybreak_blue`` when the user turned Daybreak on and this request's
    credential and model are listed for it. Checked per request, so a model switch, credential rotation
    or expired catalog never carries the program to a model or account without it."""
    from agent.codex_headers import is_official_codex_base_url
    base_url = str(getattr(agent, "base_url", "") or "")
    if (getattr(agent, "daybreak", False) is not True
            or getattr(agent, "api_mode", None) != "codex_responses"
            or getattr(agent, "provider", None) != "openai-codex"
            or not is_official_codex_base_url(base_url)):
        return
    token = getattr(agent, "api_key", None)
    if not isinstance(token, str) or not token:
        return
    programs = _cyber_programs_for_model(token, base_url, overrides.get("model", getattr(agent, "model", "")))
    if not programs or DAYBREAK_PROGRAM not in programs:
        return
    extra_body = dict(overrides.get("extra_body") or {})
    extra_body["access_programs"] = {**dict(extra_body.get("access_programs") or {}), "cyber": DAYBREAK_PROGRAM}
    overrides["extra_body"] = extra_body


def extended_context_window(model: Any, *, provider: Any = None, base_url: Any = None, access_token: Any = None) -> int | None:
    """The budget a ``-900k`` pick resolves to on this account (the picker's toggle label), or None when this
    account's catalog gives it no larger window than the base, the route is not the subscription, or it is unread."""
    from agent.codex_context_variants import CODEX_CONTEXT_VARIANT_SUFFIX, strip_codex_context_variant_suffix
    from agent.codex_headers import CODEX_AUX_BASE_URL, is_official_codex_base_url
    from agent import model_metadata as metadata
    from hermes_cli.models import normalize_provider
    base = str(base_url or "").strip() or CODEX_AUX_BASE_URL
    if not provider or normalize_provider(provider) != "openai-codex" or not is_official_codex_base_url(base):
        return None
    if not str(model or "").lower().endswith(CODEX_CONTEXT_VARIANT_SUFFIX):
        return None
    token = _account_catalog_token(access_token)
    if token is None:
        return None
    # This account's own catalog entry only: a window above the base's is what the opt-in really buys here.
    ctx, source = metadata._resolve_codex_oauth_context_length_with_source(str(model), token, base)
    base_ctx, _ = metadata._resolve_codex_oauth_context_length_with_source(strip_codex_context_variant_suffix(str(model)), token, base)
    return ctx if source in {"live", "memory"} and ctx and base_ctx and ctx > base_ctx else None


def ultrafast_offered(model: Any, *, provider: Any = None, base_url: Any = None, access_token: Any = None) -> bool:
    """Whether ``/fast ultrafast`` (and the Ultrafast picker row) is offered on this route: the route
    gate plus, on the ChatGPT/Codex subscription, the account's own Codex catalog. That backend accepts
    ``service_tier: "ultrafast"`` from a plan without the entitlement and silently serves the default
    tier, so the catalog the official client reads is the authority. An unreadable catalog never
    blocks (request-time negotiation still clamps per credential)."""
    from urllib.parse import urlparse

    from hermes_cli.models import normalize_provider, resolve_fast_mode_overrides
    if resolve_fast_mode_overrides(model, provider=provider, base_url=base_url, tier="ultrafast") is None:
        return False
    on_codex_sub = (provider and normalize_provider(provider) == "openai-codex") or (
        (urlparse(str(base_url or "")).hostname or "").lower() == "chatgpt.com")
    return not on_codex_sub or codex_account_offers_tier(
        model, "ultrafast", base_url=base_url, access_token=access_token) is not False


def ultrafast_offered_for(cli: Any, model: Any) -> bool:
    """:func:`ultrafast_offered` on a CLI shell's resolved route (attributes absent before setup)."""
    return ultrafast_offered(model, provider=getattr(cli, "provider", None), base_url=getattr(cli, "base_url", None),
                             access_token=getattr(cli, "api_key", None))


def negotiate_request_tier(agent: Any, overrides: dict[str, Any]) -> None:
    """Resolve the current credential on each build without mutating user preference."""
    from agent.codex_headers import is_official_codex_base_url
    requested = overrides.get("service_tier")
    base_url = str(getattr(agent, "base_url", "") or "")
    if (requested not in {"ultrafast", "priority"}
            or getattr(agent, "api_mode", None) != "codex_responses"
            or getattr(agent, "provider", None) != "openai-codex"
            or not is_official_codex_base_url(base_url)):
        return
    token = getattr(agent, "api_key", None)
    if not isinstance(token, str) or not token:
        return
    model = overrides.get("model", getattr(agent, "model", ""))
    supported = _tiers_for_model(token, base_url, model)
    if supported is None:
        return
    candidates = ("ultrafast", "priority") if requested == "ultrafast" else ("priority",)
    effective = next((tier for tier in candidates if tier in supported), "default")
    if effective == "default":
        overrides.pop("service_tier", None)  # Codex represents Standard by omission.
    else:
        overrides["service_tier"] = effective
    if effective != requested:
        logger.debug("Codex service tier %s -> %s: not advertised for selected credential", requested, effective)
