"""Helpers for reading the effective fallback provider chain from config."""

from __future__ import annotations

import hashlib
import logging
from itertools import product, zip_longest
from typing import Any, Callable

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
    missing = [
        key for key in ("provider", "model") if not str(entry.get(key) or "").strip()
    ]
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


def _iter_fallback_entries(key: str, raw: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    dropped: list[str] = []
    for where, entry in _fallback_candidates(key, raw):
        if (description := _dropped_description(where, entry)) is not None:
            dropped.append(description)
            continue
        provider = str(entry.get("provider") or "").strip()
        model = str(entry.get("model") or "").strip()
        normalized = {**entry, "provider": provider, "model": model}
        base_url = _normalized_base_url(entry.get("base_url"))
        if base_url:
            normalized["base_url"] = base_url
        entries.append(normalized)
    if dropped:
        _warn_dropped_once(dropped)
    return entries


def _entry_identity(entry: dict[str, Any]) -> tuple[str, str, str]:
    return (
        _normalize_provider_id(str(entry.get("provider") or "").strip()),
        str(entry.get("model") or "").strip().lower(),
        _normalized_base_url(entry.get("base_url")).lower(),
    )


def get_fallback_chain(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return the effective fallback chain merged across old and new config keys.

    ``fallback_providers`` remains the primary source of truth and keeps its order. Legacy
    ``fallback_model`` entries are appended afterwards unless they target the same
    provider/model/base_url route as an earlier entry; a repeat of a route is kept only when it and
    every earlier one name different accounts. The returned list always contains fresh dict copies.
    """
    config = config or {}
    chain: list[dict[str, Any]] = []
    seen: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for key in ("fallback_providers", "fallback_model"):
        for entry in _iter_fallback_entries(key, config.get(key)):
            same_route = seen.setdefault(_entry_identity(entry), [])
            if all(_different_accounts(entry, earlier) for earlier in same_route):
                same_route.append(entry)
                chain.append(entry)
    return chain


def _different_accounts(entry: dict[str, Any], earlier: dict[str, Any]) -> bool:
    from agent.backend_identity import different_accounts, entry_credential
    return different_accounts(entry_credential(entry), entry_credential(earlier))


# What ties a saved fallback entry to the row it came from, strongest first: the whole row, its route
# (provider, model, URL), then what one edit leaves alone. A shared key ranks above a partly matching
# route, because the wrong guess there would write the key itself into config.yaml.
_SOURCE_MATCHES = (
    ("row",), ("provider", "model", "url", "key"), ("provider", "model", "url"), ("provider", "model", "key"),
    ("provider", "url", "key"), ("model", "url", "secret"), ("provider", "secret"),
    ("model", "secret"), ("url", "secret"), ("secret",), ("provider", "model"), ("provider", "url"), ("place",))


def _source_facts(row: Any, place: int) -> dict[str, Any]:
    from hermes_cli.config_env_refs import _expand_env_vars

    row = _expand_env_vars(row)
    if not isinstance(row, dict):
        return {"row": row, "place": place}
    provider, model, url = _entry_identity(row)
    key = row.get("api_key")
    return {"row": {**row, "provider": provider, "model": model, "base_url": url}, "place": place,
            "provider": provider, "model": model, "url": url, "key": key, **({"secret": key} if key else {})}


def restore_fallback_env_refs(
    current: dict[str, Any], raw: dict[str, Any], loaded: Any, restore: Callable[[Any, Any, Any], Any],
) -> dict[str, Any]:
    """*current* (a config about to be saved) with its ``${VAR}`` references put back by *restore*; a fallback
    entry's come, field by field, from the one *raw* row that describes the same fallback, wherever it moved.
    ``hermes fallback`` folds the legacy ``fallback_model`` into ``fallback_providers``; a row from there only
    serves an entry of its own provider."""
    def rows(config: Any, key: str) -> list[Any]:
        value = config.get(key) if isinstance(config, dict) else None
        return value if isinstance(value, list) else [value] if value else []

    restored: dict[str, Any] = {}
    for key in ("fallback_providers", "fallback_model"):
        entries = current.get(key)
        if not isinstance(entries, list):
            continue
        folded = key == "fallback_providers" and not current.get("fallback_model")
        old = [(row, was) for name in ((key, "fallback_model") if folded else (key,))
               for row, was in zip_longest(rows(raw, name), rows(loaded, name)[:len(rows(raw, name))])]
        own = len(rows(raw, key))
        now = [_source_facts(entry, i) for i, entry in enumerate(entries)]
        before = [_source_facts(row, j) for j, (row, _was) in enumerate(old)]
        source: dict[int, int] = {}
        for fields, in_place in product(_SOURCE_MATCHES, (True, False)):
            for i, j in product(range(len(now)), range(len(old))):
                if (i not in source and j not in source.values() and (i == j or not in_place)
                        and (j < own or fields == ("row",) or "provider" in fields)
                        and all(f in now[i] and f in before[j] and now[i][f] == before[j][f] for f in fields)):
                    source[i] = j
        restored[key] = [restore(entry, *old[source[i]]) if i in source else entry for i, entry in enumerate(entries)]
    return {**restore(current, raw, loaded), **restored}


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
    if getattr(agent, "_fallback_activated", False):
        # Lazy: the CLI imports this module at startup, and the owner pulls in the error classifier.
        from agent.fallback_cooldown import is_rate_limit_cooldown_active
        if is_rate_limit_cooldown_active(agent):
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
    inherited: list[dict[str, Any]] | None, declared: Any, *, pinned: bool, owner: str,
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
    normalized = get_fallback_chain({"fallback_providers": declared})
    if not normalized:
        logger.warning("%s fallback_providers has no usable routes; using the %s default",
                       owner, "pinned" if pinned else "inherited")
    return normalized or default
