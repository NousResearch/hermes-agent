"""Helpers for reading the effective fallback provider chain from config."""

from __future__ import annotations

import hashlib
import logging
from typing import Any

import hermes_time

logger = logging.getLogger(__name__)

# Fingerprints (sha256 of the dropped-entry descriptions) of configs already warned
# about. ``get_fallback_chain`` runs on per-turn hot paths (gateway, TUI, cron, aux client),
# so warning per call would spam once per turn; warn once per distinct set of rejections,
# and again when that set changes.
_WARNED_DROPPED_FINGERPRINTS: set[str] = set()


def _normalized_base_url(value: Any) -> str:
    return value.strip().rstrip("/") if isinstance(value, str) else ""


def _normalize_provider_id(value: str) -> str:
    """Collapse provider aliases to the canonical id (lazy to avoid import cycles).

    ``opencode-zen`` is the legacy pre-rename id of ``opencode``; ``zen`` is a
    short alias. Without normalization, two fallback entries naming the same
    backend under different ids are kept as separate slots, shifting the chain
    and letting an alias slip past the same-backend skip (#85235).
    """
    try:
        from hermes_cli.providers import normalize_provider
    except Exception:  # pragma: no cover - import resilience
        # Silent degradation: alias collapse is disabled and we fall back to a
        # bare lowercase. Log so a future import cycle/refactor can't regress
        # the dedup invisibly.
        logger.warning(
            "fallback provider alias collapse degraded to lowercase: "
            "could not import hermes_cli.providers.normalize_provider",
            exc_info=True,
        )
        return value.lower()
    return normalize_provider(value)


def resolve_entry_api_key(entry: dict[str, Any] | None) -> str | None:
    """API key for one fallback entry: inline ``api_key``, else ``key_env``.

    Mirrors the custom-provider convention (``api_key_env`` accepted as alias); None when neither
    yields a value so ``resolve_runtime_provider`` falls through to standard credential resolution.
    ``key_env`` goes through ``agent.secret_scope.get_secret``, not raw ``os.getenv``: in a
    multiplexed gateway a bare env read ignores the active profile's scope and can return another
    profile's credential.
    """
    if not isinstance(entry, dict):
        return None
    if inline := str(entry.get("api_key") or "").strip():
        return inline
    if key_env := str(entry.get("key_env") or entry.get("api_key_env") or "").strip():
        from agent.secret_scope import get_secret
        return (get_secret(key_env) or "").strip() or None
    return None


def fallback_entry_runtime_kwargs(entry: dict[str, Any]) -> dict[str, Any]:
    """``resolve_runtime_provider`` kwargs for one fallback entry: its provider pin, model, ``base_url``
    and :func:`resolve_entry_api_key`. The one shape every resolution-time walker (CLI, gateway, TUI,
    cron) and ``hermes fallback check`` resolve an entry with, so a readiness verdict is the switch's."""
    kwargs: dict[str, Any] = {
        "requested": str(entry.get("provider") or "").strip(), "target_model": str(entry.get("model") or "").strip()}
    if entry.get("base_url"):
        kwargs["explicit_base_url"] = entry["base_url"]
    if entry_key := resolve_entry_api_key(entry):
        kwargs["explicit_api_key"] = entry_key
    return kwargs


def effective_runtime_provider(
    entry: dict[str, Any] | None, runtime: dict[str, Any] | None
) -> str:
    """Provider identity to persist/display for a resolved fallback entry.

    ``resolve_runtime_provider`` returns the bare billing class ``"custom"``
    for every named ``providers:`` / ``custom_providers:`` entry; the entry's
    configured id only survives in ``requested_provider``. Fallback resolvers
    that persist ``runtime["provider"]`` as the agent identity therefore label
    sessions/billing rows ``custom`` instead of the configured provider name —
    while the manual ``/model`` switch path correctly persists the named id
    (#98739). Same class as the delegation fix in ``agent/subagents/spawn.py``.

    Returns the entry's requested identity when the resolved provider is the
    bare ``custom`` class; a genuinely ad-hoc endpoint (requested provider IS
    ``custom``) keeps the bare class unchanged.
    """
    runtime = runtime or {}
    resolved = str(runtime.get("provider") or "").strip()
    if resolved.lower() != "custom":
        return resolved
    requested = str(
        runtime.get("requested_provider")
        or (entry or {}).get("provider")
        or ""
    ).strip()
    if requested and requested.lower() != "custom":
        return requested
    return resolved


def pre_agent_fallback_notice(
    primary_provider: Any, primary_model: Any, fallback_provider: Any, fallback_model: Any
) -> str:
    """User-visible one-shot line for a provider switch made during credential resolution, before
    any AIAgent exists (#74349). Shared by the messaging gateway, the TUI/Desktop gateway and cron
    so the three pre-agent fallback paths cannot drift in wording."""
    primary_desc = "/".join(str(p).strip() for p in (primary_provider, primary_model) if p) or "primary"
    fallback_desc = "/".join(str(p).strip() for p in (fallback_provider, fallback_model) if p) or "fallback"
    return f"⚠️ Provider fallback: {primary_desc} unavailable; using {fallback_desc} for this response."



def _is_blank(entry: Any) -> bool:
    return entry is None or entry == {} or (isinstance(entry, str) and not entry.strip())


def _is_heuristic_entry(entry: dict[str, Any]) -> bool:
    """Return True when *entry* is a declarative (unmaterialized) heuristic fallback rule."""
    if entry.get("_is_heuristic") or entry.get("criteria_matched"):
        return False
    model = str(entry.get("model") or "").strip()
    return (
        bool(entry.get("criteria") or entry.get("heuristic") or entry.get("providers"))
        or model.startswith(("auto:", "heuristic:", "criteria:"))
    )


def _fallback_candidates(key: str, raw: Any) -> list[tuple[str, Any]]:
    """Declared entries before normalization, each with its config location (``key[i]``): a lone
    dict is one entry, a list is many, and any other scalar is one (unusable) declared entry.
    ``None``, ``{}`` and a blank string declare nothing, matching how ``hermes config`` reads an
    unconfigured fallback."""
    if not isinstance(raw, list):
        return [] if _is_blank(raw) else [(key, raw)]
    return [(f"{key}[{index}]", entry) for index, entry in enumerate(raw) if not _is_blank(entry)]


def _dropped_description(where: str, entry: Any) -> str | None:
    """Why the entry at ``where`` is dropped, or ``None`` when it is usable. Names the location,
    the rejected field and the reason, never the entry's values: a dropped entry can still carry
    an inline credential in any shape (an unquoted numeric ``api_key`` included)."""
    if not isinstance(entry, dict):
        kind = "a string" if isinstance(entry, str) else f"a {type(entry).__name__}"
        return f"{where}: {kind}, not a {{provider, model}} mapping"
    if _is_heuristic_entry(entry):
        return None
    missing = []
    if not str(entry.get("provider") or entry.get("model_provider") or "").strip():
        missing.append("provider")
    if not str(entry.get("model") or "").strip():
        missing.append("model")
    if not missing:
        return None
    return f"{where}: missing {' and '.join(repr(key) for key in missing)}"


def describe_dropped_fallback_entries(config: dict[str, Any] | None) -> list[str]:
    """Declared fallback entries (both config keys) that normalization drops, each named by
    location and reason (no entry values). Empty when nothing is declared or everything declared
    is usable. Used by the CLI to distinguish 'nothing declared' from 'declared but 0 usable'."""
    config = config or {}
    return [
        description
        for key in ("fallback_providers", "fallback_model")
        for where, entry in _fallback_candidates(key, config.get(key))
        if (description := _dropped_description(where, entry)) is not None
    ]


def _warn_dropped_once(dropped: list[str]) -> None:
    """Warn about dropped entries once per profile home per distinct set of rejections (see
    ``_WARNED_DROPPED_FINGERPRINTS``): one process serving several profiles warns each of them.
    The descriptions carry no entry values, so neither the log nor the set holds a credential."""
    from hermes_constants import hermes_home_key

    fingerprint = hashlib.sha256("\n".join([hermes_home_key(), *dropped]).encode()).hexdigest()
    if fingerprint in _WARNED_DROPPED_FINGERPRINTS:
        return
    _WARNED_DROPPED_FINGERPRINTS.add(fingerprint)
    noun = "entry" if len(dropped) == 1 else "entries"
    logger.warning(
        "Ignoring %d unusable fallback %s declared in config: %s. Each entry must be a "
        "mapping with non-empty 'provider' and 'model' keys; a string entry must be a "
        "{provider, model} mapping.",
        len(dropped), noun, "; ".join(dropped),
    )


def is_fallback_heuristics_enabled(
    config: dict[str, Any] | None = None,
    entry: dict[str, Any] | None = None,
) -> bool:
    """Check whether dynamic fallback heuristics are enabled.

    By default, fallback heuristics are OFF (False) and must be explicitly switched on.
    Users can enable heuristics via:
    - Entry level: ``entry["heuristic_enabled"]`` or ``entry["enable_heuristic"]``
    - Top level config: ``fallback_heuristics: true`` (or ``fallback_heuristics_enabled: true``)
    - Agent section: ``agent.fallback_heuristics: true``
    - Fallback section: ``fallback.heuristics: true``
    """
    if entry and isinstance(entry, dict):
        if entry.get("heuristic_enabled") is True or entry.get("enable_heuristic") is True:
            return True
        if entry.get("heuristic_enabled") is False or entry.get("enable_heuristic") is False:
            return False

    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly() or {}
        except (OSError, ValueError, TypeError, KeyError):
            config = {}

    if not isinstance(config, dict):
        return False

    for container, keys in (
        (config, ("fallback_heuristics", "fallback_heuristics_enabled")),
        (config.get("agent"), ("fallback_heuristics", "fallback_heuristics_enabled")),
        (config.get("fallback"), ("heuristics", "heuristics_enabled")),
    ):
        if isinstance(container, dict):
            for key in keys:
                if key in container:
                    return bool(container[key])
    return False


def _primary_route_from_config(config: dict[str, Any] | None) -> tuple[str, str]:
    """Extract normalized ``(provider, model)`` for the active primary route from *config*."""
    if not isinstance(config, dict):
        return "", ""
    model_cfg = config.get("model")
    if not isinstance(model_cfg, dict):
        return "", ""
    prov = _normalize_provider_id(str(model_cfg.get("provider") or "").strip())
    model = str(model_cfg.get("default") or model_cfg.get("model") or "").strip()
    return prov, model


def _expand_heuristic_entry(
    entry: dict[str, Any],
    provider: str,
    model: str,
    config: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Expand one declarative heuristic entry when enabled, or degrade safely when disabled."""
    if not is_fallback_heuristics_enabled(config, entry):
        logger.debug(
            "Fallback heuristic on provider %s skipped because fallback heuristics are disabled by default. "
            "Enable via 'fallback_heuristics: true' in config.yaml or 'hermes fallback heuristics on'.",
            provider,
        )
        if model and not model.startswith(("auto:", "heuristic:", "criteria:")):
            normalized = {**entry, "provider": provider, "model": model}
            normalized.pop("criteria", None)
            normalized.pop("heuristic", None)
            base_url = _normalized_base_url(entry.get("base_url"))
            if base_url:
                normalized["base_url"] = base_url
            return [normalized]
        return []

    resolve_input = dict(entry)
    primary_provider, primary_model = _primary_route_from_config(config)
    if primary_provider and not resolve_input.get("current_provider"):
        crit_raw = resolve_input.get("criteria")
        if not (isinstance(crit_raw, dict) and crit_raw.get("current_provider")):
            resolve_input["current_provider"] = primary_provider
    if primary_provider and primary_model and "_exclude_routes" not in resolve_input:
        resolve_input["_exclude_routes"] = [(primary_provider, primary_model.lower())]

    try:
        from hermes_cli.fallback_heuristics import resolve_fallback_entry

        resolved_entries = resolve_fallback_entry(resolve_input, config=config)
    except Exception as exc:
        logger.warning(
            "Failed to resolve fallback criteria for provider %s: %s",
            provider,
            exc,
            exc_info=True,
        )
        return []

    out: list[dict[str, Any]] = []
    for res in resolved_entries:
        res_provider = str(res.get("provider") or "").strip()
        res_model = str(res.get("model") or "").strip()
        if not res_provider or not res_model:
            continue
        normalized = {**res, "provider": res_provider, "model": res_model}
        base_url = _normalized_base_url(res.get("base_url"))
        if base_url:
            normalized["base_url"] = base_url
        out.append(normalized)
    return out


def _iter_fallback_entries(
    raw: Any,
    config: dict[str, Any] | None = None,
    *,
    key: str = "fallback_providers",
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    dropped: list[str] = []
    for where, entry in _fallback_candidates(key, raw):
        if (description := _dropped_description(where, entry)) is not None:
            dropped.append(description)
            continue
        provider = str(entry.get("provider") or entry.get("model_provider") or "").strip()
        model = str(entry.get("model") or "").strip()
        has_criteria = _is_heuristic_entry(entry)
        if not provider and has_criteria:
            try:
                from hermes_cli.fallback_heuristics import parse_fallback_criteria

                provider = parse_fallback_criteria(entry).provider or "nous"
            except (ValueError, TypeError, KeyError):
                provider = "nous"
            entry = {**entry, "provider": provider}
        if not provider:
            continue
        if has_criteria:
            entries.extend(_expand_heuristic_entry(entry, provider, model, config))
            continue
        if not model:
            continue
        normalized = {**entry, "provider": provider, "model": model}
        base_url = _normalized_base_url(entry.get("base_url"))
        if base_url:
            normalized["base_url"] = base_url
        entries.append(normalized)

    if dropped:
        _warn_dropped_once(dropped)

    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for e in entries:
        ident = _entry_identity(e)
        if ident not in seen:
            seen.add(ident)
            deduped.append(e)
    return deduped


def get_stored_fallback_rules(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return the raw, declarative fallback rules stored in config.

    Preserves inactive heuristic rules, does not query catalogs or materialize candidates,
    iterates over both ``fallback_providers`` and ``fallback_model``, dedupes by identity, skips
    blank/unusable entries (reported separately by :func:`describe_dropped_fallback_entries`), and
    marks legacy items with ``_from_fallback_model = True``. Always returns fresh dict copies.
    """
    if not isinstance(config, dict):
        return []
    import copy

    rules: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for key, is_legacy in (("fallback_providers", False), ("fallback_model", True)):
        for where, entry in _fallback_candidates(key, config.get(key)):
            if _dropped_description(where, entry) is not None:
                continue
            ident = _entry_identity(entry)
            if ident in seen:
                continue
            seen.add(ident)
            e_copy = copy.deepcopy(entry)
            if is_legacy:
                e_copy["_from_fallback_model"] = True
            rules.append(e_copy)
    return rules


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    heur_tag = ""
    if not entry.get("model") and (
        entry.get("heuristic") or entry.get("criteria") or entry.get("providers")
    ):
        heur_tag = (
            f"__rule__:{entry.get('providers') or ''}|"
            f"{entry.get('heuristic') or entry.get('criteria') or ''}"
        ).strip().lower()
    return (
        _normalize_provider_id(
            str(entry.get("provider") or entry.get("model_provider") or "").strip()
        ),
        str(entry.get("model") or "").strip().lower() or heur_tag,
        _normalized_base_url(entry.get("base_url")).lower(),
    )


def get_fallback_chain(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return the effective fallback chain merged across old and new config keys.

    ``fallback_providers`` remains the primary source of truth and keeps its order. Legacy
    ``fallback_model`` entries are appended afterwards unless they target the same
    provider/model/base_url route as an earlier entry. The returned list always contains fresh dict
    copies.
    """
    config = config or {}
    chain: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for key in ("fallback_providers", "fallback_model"):
        for entry in _iter_fallback_entries(config.get(key), config=config, key=key):
            identity = _entry_identity(entry)
            if identity not in seen:
                seen.add(identity)
                chain.append(entry)
    return chain


def apply_fallback_chain_to_agent(agent: Any, chain: list | None) -> None:
    """Keep a cached agent's fallback chain aligned with current config.

    Skips the rewrite while a cooldown holds the agent on an activated fallback provider
    (``restore_primary_runtime`` owns that lifecycle); otherwise replaces the chain so
    mid-uptime ``fallback_providers`` edits apply without a restart.

    When primary is active (or cooldown expired), replace the chain so mid-uptime ``fallback_providers``
    edits take effect without requiring a gateway restart (#60955).

    Lives here, not on ``GatewayRunner``: the classic CLI calls it on every turn, and importing
    ``gateway.run`` for it cost the first Enter of every chat ~100 ms.
    """
    if agent is None:
        return
    new_chain = list(chain or [])
    rate_limited_until = getattr(agent, "_rate_limited_until", 0) or 0
    if getattr(agent, "_fallback_activated", False) and rate_limited_until > hermes_time.deadline_clock():
        return
    old_chain = list(getattr(agent, "_fallback_chain", []) or [])
    agent._fallback_chain = new_chain
    agent._fallback_model = new_chain[0] if new_chain else None
    if not getattr(agent, "_fallback_activated", False):
        agent._fallback_index = 0
    # A config edit means the user changed something — drop the session-scoped unavailability
    # memo so re-configured entries (e.g. credentials added mid-uptime) get retried. Only on real
    # content change, so the per-message no-op refresh keeps the memo's rate-limiting benefit.
    # See #60955.
    if new_chain != old_chain:
        unavailable = getattr(agent, "_unavailable_fallback_keys", None)
        if unavailable:
            unavailable.clear()


def scoped_fallback_chain(
    inherited: list[dict[str, Any]] | None,
    declared: Any,
    *,
    pinned: bool,
    owner: str,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Fallback chain for a route owner that can pin its own primary (delegated child, cron job).

    A pinned owner (explicit provider, endpoint or model) never borrows the *inherited* chain: the
    operator chose that route, and a chain entry is a different provider and usually a different
    model. Predictability beats liveness for an explicit pin. An unpinned owner inherits the chain
    when *declared* is absent/None. An explicit ``[]`` disables fallback either way; any other
    *declared* value is the owner's own chain, normalized by :func:`get_fallback_chain` (malformed
    entries are dropped; nothing usable left falls back to the pinned/inherited default).
    """
    default = None if pinned else (inherited or None)
    if declared is None:
        return default
    if declared == []:
        return None
    if config is None:
        try:
            from hermes_cli.config import load_config_readonly

            config = load_config_readonly() or {}
        except Exception as exc:
            logger.debug("Failed to load config for scoped_fallback_chain: %s", exc, exc_info=True)
            config = {}
    synth_cfg = {**config, "fallback_providers": declared}
    normalized = get_fallback_chain(synth_cfg)
    if not normalized:
        logger.warning("%s fallback_providers has no usable routes; using the %s default",
                       owner, "pinned" if pinned else "inherited")
    return normalized or default
