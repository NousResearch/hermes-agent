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


_XAI_PROVIDERS = frozenset({"", "auto", "xai", "xai-oauth"})
_XAI_HOSTS = ("x.ai", "grok.com")


def _routes_to_xai(model: str, provider: Any, base_url: Any) -> bool:
    """A prefixed ``x-ai/``/``xai/`` id is xAI's on any route (OpenRouter). A bare id is xAI's only
    when no other provider or endpoint is named: Copilot or a custom server picks its own names."""
    if _normalize(model) != model.strip().lower():
        return True
    from hermes_cli.providers import normalize_provider
    from utils.urls import base_url_host_matches
    url = str(base_url or "").strip()
    return normalize_provider(str(provider or "")) in _XAI_PROVIDERS and (
        not url or any(base_url_host_matches(url, host) for host in _XAI_HOSTS))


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


def _model_slots(config: dict[str, Any]) -> list[tuple[str, Any, Any, Any]]:
    """Every model slot as ``(raw path, model, provider, base_url)``."""
    from hermes_cli.config_model_section import _normalize_root_model_keys
    from hermes_cli.fallback_config import _fallback_candidates

    def _sub(*keys: str) -> dict[str, Any]:
        node: Any = config
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        return node if isinstance(node, dict) else {}

    canon = _normalize_root_model_keys(config).get("model")  # lifts root/nested provider + base_url
    canon = canon if isinstance(canon, dict) else {}
    slots = [(*_main_model_slot(config), canon.get("provider"), canon.get("base_url"))]
    for key in ("fallback_providers", "fallback_model"):
        for where, entry in _fallback_candidates(key, config.get(key)):
            if isinstance(entry, dict):
                slots.append((f"{where}.model", entry.get("model"), entry.get("provider"), entry.get("base_url")))
    for name, slot in _sub("auxiliary").items():
        if isinstance(slot, dict):
            slots.append((f"auxiliary.{name}.model", slot.get("model"), slot.get("provider"), slot.get("base_url")))
    delegation = _sub("delegation")
    slots.append(("delegation.model", delegation.get("model"), delegation.get("provider"), delegation.get("base_url")))
    for keys in (("tts", "xai"), ("plugins", "image_gen", "xai")):
        slots.append((".".join(keys) + ".model", _sub(*keys).get("model"), "xai", None))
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
    for path, model, provider, base_url in _model_slots(config):
        entry = _RETIRED_MODELS.get(_normalize(model)) if _looks_like_xai(model) else None
        if entry is not None and _routes_to_xai(model, provider, base_url):
            issues.append(RetirementIssue(
                config_path=path,
                current_model=model,
                replacement=entry["replacement"],
                reasoning_effort=entry.get("reasoning_effort"),
                note=entry.get("note")))
    return issues


def _effort_is_per_model(config_path: str) -> bool:
    """Main and fallback models read effort from ``agent.reasoning_overrides`` (resolve_reasoning_config)."""
    return config_path.split(".")[0].split("[")[0] in ("model", "fallback_providers", "fallback_model")


def format_issue(issue: RetirementIssue) -> str:
    """One-line human-readable rendering of a retirement issue."""
    parts = [f"{issue.config_path}: {issue.current_model!r} → use {issue.replacement!r}"]
    if issue.reasoning_effort and _effort_is_per_model(issue.config_path):
        parts.append(f'(set agent.reasoning_overrides.{issue.replacement}: "{issue.reasoning_effort}")')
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

    from hermes_constants import resolve_per_model_reasoning_effort
    resolved: list[RetirementIssue] = []
    notes: list[str] = []
    for issue in issues:
        try:
            parent, leaf = _walk_to_parent(doc, issue.config_path)
        except KeyError:
            continue  # slot vanished between scan and apply
        # Keep an explicit provider prefix (OpenRouter's ``x-ai/grok-3`` must stay routable).
        current = issue.current_model.strip()
        new_model = current[: len(current) - len(_normalize(current))] + issue.replacement
        parent[leaf] = new_model
        resolved.append(issue)
        if not issue.reasoning_effort:
            continue
        if not _effort_is_per_model(issue.config_path):
            parent["reasoning_effort"] = issue.reasoning_effort
            continue
        overrides = _mapping(_mapping(doc, "agent"), "reasoning_overrides")
        kept = resolve_per_model_reasoning_effort(new_model, overrides)
        if kept is None:
            overrides[new_model] = issue.reasoning_effort
        else:
            notes.append(f"kept your existing agent.reasoning_overrides setting for {new_model}")
    if not resolved:
        return unchanged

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
