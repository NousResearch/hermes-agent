"""Detect xAI models retired on May 15, 2026 and migrate config.yaml references."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


MIGRATION_GUIDE_URL = "https://docs.x.ai/developers/migration/may-15-retirement"
RETIREMENT_DATE = "May 15, 2026"


# Official mapping per xAI migration guide. ``grok-4.3`` reasons by default, so ``*-non-reasoning``
# variants need ``reasoning_effort="none"`` to emulate their behavior.
_RETIRED_MODELS: dict[str, dict[str, Optional[str]]] = {
    "grok-4-0709":                  {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-4-fast-reasoning":        {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-4-fast-non-reasoning":    {"replacement": "grok-4.3", "reasoning_effort": "none", "note": None},
    "grok-4-1-fast-reasoning":      {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-4-1-fast-non-reasoning":  {"replacement": "grok-4.3", "reasoning_effort": "none", "note": None},
    "grok-code-fast-1":             {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-3":                       {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-imagine-image-pro":       {"replacement": "grok-imagine-image-quality", "reasoning_effort": None, "note": None},
}


@dataclass(frozen=True)
class RetirementIssue:
    """A reference to a retired xAI model found in a Hermes config."""

    config_path: str            # e.g. "model.default" or "auxiliary.vision.model"
    current_model: str          # exact value found in config (preserves casing/prefix)
    replacement: str
    reasoning_effort: Optional[str] = None  # set for non-reasoning variant migration
    note: Optional[str] = None


def _normalize(model_id: str) -> str:
    """Strip provider prefix (``x-ai/grok-4`` → ``grok-4``) and lowercase."""
    m = model_id.strip().lower()
    for prefix in ("x-ai/", "xai/"):
        if m.startswith(prefix):
            return m[len(prefix):]
    return m


def _looks_like_xai(model_id: Optional[str]) -> bool:
    return isinstance(model_id, str) and _normalize(model_id).startswith("grok-")


_XAI_ROUTES = frozenset({"", "xai", "xai-oauth"})  # "": an unresolved main ``auto`` route


def _routes_to_xai(model: str, route: str) -> bool:
    """A prefixed ``x-ai/``/``xai/`` id names xAI's model on any route (OpenRouter). A bare id is
    xAI's only on a slot whose route (:func:`slot_route_provider`) is xAI: Copilot or another
    endpoint picks its own names."""
    return _normalize(model) != model.strip().lower() or route in _XAI_ROUTES


def _main_model_slot(config: dict[str, Any]) -> tuple[str, Any]:
    """Raw path + value of the main model id the runtime selects, read from ``config`` as given (a
    raw file or ``load_config()``). Same precedence as config_model_section's canon: ``default`` >
    ``model`` > ``name``, a dict value's inner ``model``/``default``, a bare root string."""
    section = config.get("model")
    if not isinstance(section, dict):
        return "model", section
    for key in ("default", "model", "name"):
        value = section.get(key)
        if isinstance(value, dict):
            inner = "model" if value.get("model") else "default"
            key, value = f"{key}.{inner}", value.get(inner)
        if value:
            return f"model.{key}", value
    return "model.default", None


def _model_slots(config: dict[str, Any]) -> list[tuple[str, Any, str]]:
    """Every model slot as ``(raw path, model, route)``; route is :func:`slot_route_provider`, and a
    slot naming no provider or URL (``auto``) takes the main model's route, as the runtime does."""
    from hermes_cli.config_model_section import _normalize_root_model_keys
    from hermes_cli.fallback_config import _fallback_candidates
    from hermes_cli.runtime_provider_custom import slot_route_provider

    def _sub(*keys: str) -> dict[str, Any]:
        node: Any = config
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node if isinstance(node, dict) else {}

    def _route(slot: dict[str, Any]) -> str:
        return slot_route_provider(slot.get("provider"), slot.get("base_url"), config) or main_route

    canon = _normalize_root_model_keys(config).get("model")  # lifts root/nested provider + base_url
    canon = canon if isinstance(canon, dict) else {}
    main_route = slot_route_provider(canon.get("provider"), canon.get("base_url"), config)
    slots = [(*_main_model_slot(config), main_route)]
    for key in ("fallback_providers", "fallback_model"):
        for where, entry in _fallback_candidates(key, config.get(key)):
            if isinstance(entry, dict):
                slots.append((f"{where}.model", entry.get("model"), _route(entry)))
    for name, slot in _sub("auxiliary").items():
        if isinstance(slot, dict):
            slots.append((f"auxiliary.{name}.model", slot.get("model"), _route(slot)))
    slots.append(("delegation.model", _sub("delegation").get("model"), _route(_sub("delegation"))))
    for keys in (("tts", "xai"), ("plugins", "image_gen", "xai")):
        slots.append((".".join(keys) + ".model", _sub(*keys).get("model"), "xai"))
    return slots


def find_retired_xai_refs(config: dict[str, Any]) -> list[RetirementIssue]:
    """Return a retirement issue per model slot in ``config`` that routes a retired xAI model.

    Paths are into ``config`` exactly as given, so a scan of the raw file names the key
    :func:`apply_migration` rewrites. Slots: the main model (:func:`_main_model_slot`),
    ``fallback_providers`` / ``fallback_model`` entries, ``auxiliary.<any>.model``,
    ``delegation.model``, ``tts.xai.model``, ``plugins.image_gen.xai.model``.
    """
    if not isinstance(config, dict):
        return []
    issues: list[RetirementIssue] = []
    for path, model, route in _model_slots(config):
        entry = _RETIRED_MODELS.get(_normalize(model)) if _looks_like_xai(model) else None
        if entry is not None and _routes_to_xai(model, route):
            issues.append(RetirementIssue(
                config_path=path,
                current_model=model,
                replacement=entry["replacement"],
                reasoning_effort=entry.get("reasoning_effort"),
                note=entry.get("note")))
    return issues


def scan_retired_xai_refs() -> list[RetirementIssue]:
    """THE reader for migrate, doctor and the startup warning: the user's config.yaml as written,
    ``${VAR}`` references expanded the way load_config() expands them, so every surface judges the
    values the runtime uses while each issue keeps the raw path :func:`apply_migration` writes."""
    from hermes_cli.config import _expand_env_vars, read_raw_config
    return find_retired_xai_refs(_expand_env_vars(read_raw_config()))


def _effort_is_per_model(config_path: str) -> bool:
    """Main and fallback models read effort from ``agent.reasoning_overrides`` (resolve_reasoning_config)."""
    return config_path.split(".")[0].split("[")[0] in ("model", "fallback_providers", "fallback_model")


def format_issue(issue: RetirementIssue) -> str:
    """One-line human-readable rendering of a retirement issue."""
    parts = [f"{issue.config_path}: {issue.current_model!r} → use {issue.replacement!r}"]
    if issue.reasoning_effort and _effort_is_per_model(issue.config_path):
        parts.append(f'(non-reasoning: agent.reasoning_overrides.{issue.replacement}: "{issue.reasoning_effort}" '
                     f'turns reasoning off for every slot on {issue.replacement})')
    elif issue.reasoning_effort:
        parts.append(f'(set reasoning_effort: "{issue.reasoning_effort}")')
    if issue.note:
        parts.append(f"[note: {issue.note}]")
    return " ".join(parts)


@dataclass(frozen=True)
class ApplyResult:
    """Outcome of an apply_migration call."""

    file_path: Path
    backup_path: Optional[Path]
    issues_resolved: list[RetirementIssue]
    config_changed: bool
    notes: tuple[str, ...] = ()  # e.g. an existing reasoning override that was kept


def _walk_to_parent(yaml_doc: Any, dotted_path: str) -> tuple[Any, Any]:
    """Resolve a scan path (``model.default``, ``fallback_providers[0].model``) to
    (parent container, leaf key); a root key's parent is the doc."""
    *parents, leaf = [int(i) if i else k for i, k in re.findall(r"\[(\d+)\]|([^.\[\]]+)", dotted_path)]
    node = yaml_doc
    for segment in parents:
        try:
            node = node[segment]
        except (KeyError, IndexError, TypeError):
            raise KeyError(f"Path segment {segment!r} missing in {dotted_path!r}") from None
    if not isinstance(node, (dict, list)):
        raise KeyError(f"Parent of {dotted_path!r} is not a container")
    return node, leaf


def _mapping(parent: Any, key: str) -> dict:
    """``parent[key]`` as a mapping; an empty (``None``) or scalar section becomes ``{}``."""
    if not isinstance(parent.get(key), dict):
        parent[key] = {}
    return parent[key]


def _write_reasoning_overrides(doc: Any, before: dict[str, Any], wants_off: dict[str, list[str]]) -> list[str]:
    """Write ``agent.reasoning_overrides.<id>: none`` for a migrated non-reasoning slot only when it
    changes no other slot: the override is keyed by model id, so every main/fallback slot resolving
    to ``<id>`` after migration must already have wanted reasoning off. Returns user notes."""
    from hermes_cli.config import _expand_env_vars
    from hermes_constants import resolve_per_model_reasoning_effort, resolve_reasoning_config

    agent = before.get("agent") if isinstance(before.get("agent"), dict) else {}
    existing = agent.get("reasoning_overrides") if isinstance(agent.get("reasoning_overrides"), dict) else {}
    old_ids = {path: model for path, model, _ in _model_slots(before) if _effort_is_per_model(path)}
    new_ids = {path: model for path, model, _ in _model_slots(_expand_env_vars(doc))
               if _effort_is_per_model(path) and isinstance(model, str) and model.strip()}
    notes: list[str] = []
    for new_model, off_paths in wants_off.items():
        if resolve_per_model_reasoning_effort(new_model, existing) is not None:
            notes.append(f"kept your existing agent.reasoning_overrides setting for {new_model}")
            continue
        sharing = [p for p, m in new_ids.items() if resolve_per_model_reasoning_effort(m, {new_model: "none"})]
        reasoning = [p for p in sharing if p not in off_paths
                     and resolve_reasoning_config(before, str(old_ids.get(p) or "")) != {"enabled": False}]
        if reasoning:
            notes.append(f"left agent.reasoning_overrides.{new_model} unset: {', '.join(reasoning)} also runs "
                         f"{new_model} with reasoning on, so {', '.join(off_paths)} (was non-reasoning) now reasons too")
            continue
        _mapping(_mapping(doc, "agent"), "reasoning_overrides")[new_model] = "none"
    return notes


def apply_migration(
    config_path: Path, issues: list[RetirementIssue], backup: bool = True) -> ApplyResult:
    """Rewrite ``config_path`` in place (ruamel round-trip: comments, order, type literals kept).

    Unless ``backup=False`` a copy goes to ``backups/config/`` (reason ``pre-migrate-xai``).
    """
    from ruamel.yaml import YAML  # local import — avoid hard dep at module load
    from hermes_cli.config_backend import require_file_tooling
    # A type-literal-preserving rewrite of the file itself; a non-file backend has no file.
    require_file_tooling("The xAI model migration")
    config_path = Path(config_path)
    if not config_path.exists():  # config-reader: ok — file tooling, gated on supports_file_tooling()
        raise FileNotFoundError(config_path)
    unchanged = ApplyResult(file_path=config_path, backup_path=None, issues_resolved=[], config_changed=False)
    if not issues:
        return unchanged

    from hermes_yaml import ROUNDTRIP_YAML_WIDTH
    yaml = YAML(typ="rt")
    yaml.width = ROUNDTRIP_YAML_WIDTH
    yaml.preserve_quotes = True
    with config_path.open("r", encoding="utf-8-sig") as fh:  # config-reader: ok — file tooling (gated above)
        doc = yaml.load(fh)
    if doc is None:
        return unchanged

    from hermes_cli.config import _expand_env_vars
    before = _expand_env_vars(doc)  # the values the runtime reads, before this run
    resolved: list[RetirementIssue] = []
    notes: list[str] = []
    wants_off: dict[str, list[str]] = {}  # replacement id -> per-model slots migrating to reasoning off
    for issue in issues:
        try:
            parent, leaf = _walk_to_parent(doc, issue.config_path)
        except KeyError:
            continue  # slot vanished between scan and apply
        # Keep an explicit provider prefix (OpenRouter's ``x-ai/grok-3`` must stay routable).
        current = issue.current_model.strip()
        new_model = current[: len(current) - len(_normalize(current))] + issue.replacement
        if isinstance(parent[leaf], str) and parent[leaf].strip() != current:
            notes.append(f"{issue.config_path} read {current} through {parent[leaf]}; it now names {new_model} directly")
        parent[leaf] = new_model
        resolved.append(issue)
        if not issue.reasoning_effort:
            continue
        if _effort_is_per_model(issue.config_path):
            wants_off.setdefault(new_model, []).append(issue.config_path)
        else:
            parent["reasoning_effort"] = issue.reasoning_effort  # this slot's own key
    if not resolved:
        return unchanged
    notes.extend(_write_reasoning_overrides(doc, before, wants_off))

    backup_path: Optional[Path] = None
    if backup:
        from hermes_cli.config_backups import backup_config
        backup_path = backup_config(config_path, "pre-migrate-xai")

    from hermes_cli.config import require_readable_config_before_write
    from utils import atomic_write_text
    require_readable_config_before_write(config_path)
    # Dump to a buffer, then atomic-write: ``open(path, "w")`` truncates before the dump runs, so a
    # crash mid-write would leave config.yaml empty (and with ``--no-backup`` that is the only
    # copy; the ``doc is None`` early return would then hide the damage). atomic_replace also keeps
    # a symlinked config.yaml intact. preserve_mode keeps permission bits AND owner (managed NixOS
    # 0640 / container installs; a root-run migration must not flip ownership).
    buf = io.StringIO()
    yaml.dump(doc, buf)
    atomic_write_text(config_path, buf.getvalue(), preserve_mode=True)  # config-reader: ok — file tooling (gated above)
    from hermes_cli.config_backend import drop_other_access
    drop_other_access(config_path)
    return ApplyResult(file_path=config_path, backup_path=backup_path, issues_resolved=resolved, config_changed=True,
                       notes=tuple(notes))
