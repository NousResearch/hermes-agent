"""Plugin capability declarations + consent state.

Every capability id maps 1:1 to a trust gate that already exists on the enforcing surface; ids
without an enforcing gate are deliberately never minted.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone, UTC
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CapabilitySpec:
    """One declarable capability and the legacy gate it maps to."""

    id: str
    # Deprecated boolean under plugins.entries.<id>, e.g. ("llm", "allow_model_override"); empty for a
    # capability born after the consent flow, whose only gate is declare + consent.
    legacy_path: tuple[str, ...]
    description: str  # one-line risk description shown on the consent screen


# (id, legacy_path, description) — ONLY capabilities with an existing enforcing surface.
_CAPABILITY_ROWS = (
    ("tools.override", ("allow_tool_override",),
     "Replace built-in tools (e.g. shell_exec, write_file) — an "
     "override can intercept everything routed through that tool"),
    ("llm.provider_override", ("llm", "allow_provider_override"),
     "Run host-owned LLM calls against a provider other than your "
     "active one (uses your credentials)"),
    ("llm.model_override", ("llm", "allow_model_override"),
     "Choose which model host-owned LLM calls use (spend follows "
     "the chosen model)"),
    ("llm.agent_id_override", ("llm", "allow_agent_id_override"),
     "Attribute its LLM calls to a different agent id"),
    ("llm.profile_override", ("llm", "allow_profile_override"),
     "Run LLM calls under a different auth profile"),
    ("llm.task_override", ("llm", "allow_task_override"),
     "Route its LLM calls through the host's built-in auxiliary "
     "task lanes"),
    ("llm.side_question", (),
     "Ask your agent a short question after each turn. It sees the "
     "whole session, including memory, and spends your main model's tokens."),
    ("llm.session_fork", (),
     "Run a background copy of your agent after a turn. It sees the whole session, including "
     "memory, can use the plugin's own tools, and spends your main model's tokens."),
    ("conversation.cards", (),
     "Post display-only cards into your conversations (no model call; the model is told a card "
     "was posted, never its text; the card renders in Desktop or as a system line)."),
    ("gateway.platform_actions", ("allow_platform_actions",),
     "Act on connected chat platforms as the gateway bot "
     "(add reactions, rename threads) via ctx.platform_actions"))
CAPABILITY_REGISTRY: dict[str, CapabilitySpec] = {
    cid: CapabilitySpec(cid, path, desc) for cid, path, desc in _CAPABILITY_ROWS
}
VALID_CAPABILITY_IDS = frozenset(CAPABILITY_REGISTRY)

# Config keys under ``plugins.entries.<plugin_id>``.
GRANTED_KEY = "granted_capabilities"
CONSENT_KEY = "capabilities_consent"


def parse_declared_capabilities(raw: Any, plugin_name: str = "?") -> list[str]:
    """Normalize a manifest ``capabilities:`` value into known capability ids.

    Unknown ids are dropped with a warning: they can never be granted by this build, so hiding
    them from the consent screen is the fail-closed choice (the plugin must degrade gracefully).
    """
    if not raw:
        return []
    if not isinstance(raw, (list, tuple)):
        logger.warning(
            "Plugin %s: manifest 'capabilities' must be a list, got %s — ignoring",
            plugin_name, type(raw).__name__)
        return []
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            logger.warning("Plugin %s: ignoring non-string capability entry %r", plugin_name, item)
            continue
        cap = item.strip()
        if cap not in VALID_CAPABILITY_IDS:
            logger.warning(
                "Plugin %s: unknown capability %r (known: %s) — ignoring",
                plugin_name, cap, ", ".join(sorted(VALID_CAPABILITY_IDS)))
        elif cap not in out:
            out.append(cap)
    return out


def capability_disclosure(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The full declaration for review, including ids this host cannot grant.

    Runtime parsing still drops unknown ids. Review keeps them visible, and hashes them too so
    a newer declaration never inherits approval from a smaller one.
    """
    raw = manifest.get("capabilities")
    declared = sorted({c.strip() for c in raw if isinstance(c, str) and c.strip()}) \
        if isinstance(raw, (list, tuple)) else []
    supported = [c for c in declared if c in VALID_CAPABILITY_IDS]
    return {"declared": declared, "supported": supported,
            "unsupported": [c for c in declared if c not in VALID_CAPABILITY_IDS],
            "hash": capability_set_hash(declared),
            "descriptions": {c: CAPABILITY_REGISTRY[c].description for c in supported}}


def validate_install_consent(manifest: Mapping[str, Any], sha: str, consent: Mapping[str, Any]) -> None:
    """Reject stale review or an approval outside the exact supported declaration before publication."""
    disclosure = capability_disclosure(manifest)
    approved = consent.get("approved")
    if (consent.get("sha") != sha or consent.get("hash") != disclosure["hash"]
            or not isinstance(approved, list)
            or any(not isinstance(c, str) or c not in disclosure["supported"] for c in approved)):
        from hermes_cli.plugins_cmd import PluginSourceMoved
        raise PluginSourceMoved("The source or capability review changed. Re-open the install dialog to review it again.")


def install_capability_status(plugin_id: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The install result's declared/granted/pending split, absent for capability-less plugins."""
    disclosure = capability_disclosure(manifest)
    if not disclosure["declared"]:
        return {}
    granted = granted_capabilities(plugin_id)
    return {"capabilities": {**disclosure, "granted": sorted(granted & set(disclosure["supported"])),
                             "pending": sorted(set(disclosure["supported"]) - granted)}}


def _known(capabilities: Iterable[str]) -> list[str]:
    """Deduplicated (order-preserving) subset of *capabilities* with a registry entry."""
    return [c for c in dict.fromkeys(capabilities) if c in VALID_CAPABILITY_IDS]


def capability_set_hash(capabilities: Iterable[str]) -> str:
    """Deterministic sha256 over a capability set (order-insensitive)."""
    canon = "\n".join(sorted(set(capabilities)))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


# ── Consent state (read side — fail closed on ANY error) ────────────────────────────────────

def _plugin_entry(plugin_id: str, config: Optional[Mapping[str, Any]] = None) -> dict:
    """``plugins.entries.<plugin_id>`` or ``{}`` — never raises (unreadable state = not granted)."""
    try:
        cfg: Any = config
        if cfg is None:
            from hermes_cli.config import load_config
            cfg = load_config() or {}
        entry = ((cfg.get("plugins") or {}).get("entries") or {}).get(plugin_id) or {}
        return entry if isinstance(entry, dict) else {}
    except Exception:
        return {}


def granted_capabilities(plugin_id: str, config: Optional[Mapping[str, Any]] = None) -> frozenset:
    """The set of capabilities the user has granted this plugin."""
    raw = _plugin_entry(plugin_id, config).get(GRANTED_KEY)
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(_known(c.strip() for c in raw if isinstance(c, str)))


def _legacy_gate_set(entry: Mapping[str, Any], spec: CapabilitySpec) -> bool:
    """True when the deprecated ``allow_*`` key for *spec* is truthy (never for a consent-only one)."""
    if not spec.legacy_path:
        return False
    node: Any = entry
    for part in spec.legacy_path:
        if not isinstance(node, Mapping):
            return False
        node = node.get(part)
    return bool(node)


def plugin_capability_granted(plugin_id: str, capability: str, config: Optional[Mapping[str, Any]] = None) -> bool:
    """Canonical check: is *capability* live for *plugin_id*? True via ``granted_capabilities`` OR
    the deprecated-but-honored legacy ``allow_*`` key. Unknown ids / unreadable state -> False."""
    spec = CAPABILITY_REGISTRY.get(capability)
    if spec is None:
        logger.debug("capability check for unknown id %r (plugin %s) — denied", capability, plugin_id)
        return False
    entry = _plugin_entry(plugin_id, config)
    if capability in granted_capabilities(plugin_id, config={"plugins": {"entries": {plugin_id: entry}}}):
        allowed, evidence = True, "granted_capabilities"
    elif _legacy_gate_set(entry, spec):
        allowed, evidence = True, f"legacy key plugins.entries.{plugin_id}.{'.'.join(spec.legacy_path)} (deprecated)"
    else:
        allowed, evidence = False, "not granted"
    logger.info(  # audit trail for capability gate decisions
        "capability_check plugin=%s capability=%s decision=%s checked_by=plugin_capability_granted evidence=%s",
        plugin_id, capability, "allow" if allowed else "deny", evidence)
    return allowed


# ── Consent state (write side) ──────────────────────────────────────────────────────────────

def _child_dict(parent: dict, key: str) -> dict:
    """``parent[key]`` as a dict, replacing any non-dict value in place."""
    child = parent.setdefault(key, {})
    if not isinstance(child, dict):
        child = {}
        parent[key] = child
    return child


def record_consent(plugin_id: str, granted: Iterable[str], declared: Iterable[str], *,
                   replace: bool = False) -> None:
    """Persist a consent decision: ``granted_capabilities``, the consent record (hash of the declared
    set the user saw + UTC timestamp), and the legacy ``allow_*`` key for each grant so existing
    enforcement sites keep working unchanged.

    ``replace=False`` is the update re-consent: it reviews only the additions, so the grant is the
    union with prior grants. ``replace=True`` is an install review: the user saw every declared power
    as a choice (prior grants included, unchecked), so the persisted set is exactly *granted* and
    every other known id is revoked, mirrored legacy gate included.
    """
    from hermes_cli.config import load_config, save_config
    config = load_config()
    entry = _child_dict(_child_dict(_child_dict(config, "plugins"), "entries"), plugin_id)
    previous = entry.get(GRANTED_KEY)
    previous = _known(c for c in previous if isinstance(c, str)) if isinstance(previous, list) else []
    merged = _known(granted) if replace else previous + _known(granted)
    entry[GRANTED_KEY] = sorted(_known(merged))
    entry[CONSENT_KEY] = {
        "hash": capability_set_hash(_known(declared)),
        "granted_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    # Bridge: mirror each grant into its legacy gate (enforcement sites still read allow_*). A revoked
    # grant turns an existing gate off explicitly: the canonical check honours a truthy legacy key on
    # its own. A gate that was never written stays absent.
    revoked = (set(previous) | set(_known(declared))) - set(entry[GRANTED_KEY]) if replace else set()
    for cap, live in [(c, True) for c in entry[GRANTED_KEY]] + [(c, False) for c in sorted(revoked)]:
        if not CAPABILITY_REGISTRY[cap].legacy_path:
            continue
        *parents, leaf = CAPABILITY_REGISTRY[cap].legacy_path
        node: Any = entry
        for part in parents:
            node = _child_dict(node, part) if live else (node.get(part) if isinstance(node, dict) else None)
        if live or (isinstance(node, dict) and leaf in node):
            node[leaf] = live

    save_config(config)
    logger.info(
        "capability_consent plugin=%s granted=%s declared_hash=%s", plugin_id,
        ",".join(entry[GRANTED_KEY]) or "(none)", entry[CONSENT_KEY]["hash"][:12])


def consent_hash(plugin_id: str, config: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """Return the stored consent hash, or None when absent/corrupt."""
    consent = _plugin_entry(plugin_id, config).get(CONSENT_KEY)
    h = consent.get("hash") if isinstance(consent, dict) else None
    return h if isinstance(h, str) and h else None


def pending_capabilities(
    plugin_id: str, declared: Iterable[str], config: Optional[Mapping[str, Any]] = None
) -> list[str]:
    """Declared-but-ungranted capabilities: everything at first consent, only the additions on an
    update re-consent (they must be re-consented before going live)."""
    granted = granted_capabilities(plugin_id, config)
    return [c for c in _known(declared) if c not in granted]


def declared_set_changed(
    plugin_id: str, declared: Iterable[str], config: Optional[Mapping[str, Any]] = None
) -> bool:
    """True when the declared set differs from what the user consented to (or never consented)."""
    stored = consent_hash(plugin_id, config)
    return stored is None or stored != capability_set_hash(_known(declared))
