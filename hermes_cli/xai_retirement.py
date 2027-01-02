"""Detect retired xAI models and migrate config.yaml references."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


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
    # The guide names grok-build-0.1, which itself reached end of life on November 19, 2026.
    "grok-code-fast-1":             {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-3":                       {"replacement": "grok-4.3", "reasoning_effort": None,  "note": None},
    "grok-imagine-image-pro":       {"replacement": "grok-imagine-image-quality", "reasoning_effort": None, "note": None},
}

# The keys image generation reads (the legacy ``plugins.image_gen.xai.model`` is read by nothing). Quality
# retired in turn, and xAI now serves both ids as 2.0.
_IMAGE_GUIDE_URL = "https://docs.x.ai/developers/migration/imagine-image-quality-nov-2"
_RETIRED_IMAGE_PICKS: dict[str, dict[str, Optional[str]]] = {
    model: {"replacement": "grok-imagine-image-2.0", "retires_on": retires_on, "guide_url": _IMAGE_GUIDE_URL}
    for model, retires_on in (("grok-imagine-image-pro", RETIREMENT_DATE), ("grok-imagine-image-quality", "November 2, 2026"))
}


@dataclass(frozen=True)
class RetirementIssue:
    """A reference to a retired xAI model found in a Hermes config."""

    config_path: str            # e.g. "model.default" or "auxiliary.vision.model"
    current_model: str          # exact value found in config (preserves casing/prefix)
    replacement: str
    reasoning_effort: Optional[str] = None  # set for non-reasoning variant migration
    note: Optional[str] = None
    retires_on: str = RETIREMENT_DATE
    guide_url: str = MIGRATION_GUIDE_URL


def _normalize(model_id: str) -> str:
    """Strip provider prefix (``x-ai/grok-4`` → ``grok-4``) and lowercase."""
    m = model_id.strip().lower()
    for prefix in ("x-ai/", "xai/"):
        if m.startswith(prefix):
            return m[len(prefix):]
    return m


def _looks_like_xai(model_id: Optional[str]) -> bool:
    return isinstance(model_id, str) and _normalize(model_id).startswith("grok-")


def find_retired_xai_refs(config: dict[str, Any]) -> list[RetirementIssue]:
    """Walk all model slots in a Hermes config and return retirement issues.

    Slots scanned: the main model (``model.default``, or its ``model.model`` alias when default is
    unset, or a bare root ``model: <id>`` string; runtime_provider._get_model_config's order),
    ``auxiliary.<any>.model`` (introspective, covers future aux slots), ``delegation.model``,
    ``tts.xai.model``, ``image_gen.model`` (when the provider is xAI; ``hermes tools`` writes it there),
    ``image_gen.xai.model`` (the plugin's own key), legacy ``plugins.image_gen.xai.model``.
    """
    issues: list[RetirementIssue] = []
    if not isinstance(config, dict):
        return issues

    def _check(path: str, model: Any, table: dict[str, dict[str, Optional[str]]] = _RETIRED_MODELS) -> None:
        entry = table.get(_normalize(model)) if _looks_like_xai(model) else None
        if entry is not None:
            issues.append(RetirementIssue(
                config_path=path,
                current_model=model,
                replacement=entry["replacement"],
                reasoning_effort=entry.get("reasoning_effort"),
                note=entry.get("note"),
                retires_on=entry.get("retires_on") or RETIREMENT_DATE,
                guide_url=entry.get("guide_url") or MIGRATION_GUIDE_URL))

    def _section(*keys: str) -> Optional[dict[str, Any]]:
        node: Any = config
        for key in keys:
            if not isinstance(node, dict):
                return None
            node = node.get(key)
        return node if isinstance(node, dict) else None

    def _check_section(*path: str) -> None:
        section = _section(*path)
        if section is not None:
            _check(".".join(path) + ".model", section.get("model"))

    def _main_is_xai(model: Any, provider: Any) -> bool:
        # The main model is only judged when the config itself says it goes to xAI: an explicit
        # xai provider or an ``x-ai/``/``xai/`` id. A bare grok id on another provider (custom,
        # local, copilot, auto) may be served by that provider, so it is left alone.
        if isinstance(model, str) and model.strip().lower().startswith(("x-ai/", "xai/")):
            return True
        if not isinstance(provider, str) or not provider.strip():
            return False
        from hermes_cli.providers import normalize_provider
        canonical = normalize_provider(provider)
        if canonical not in ("xai", "xai-oauth"):
            return False
        # A user-defined endpoint under the name as written wins at runtime (_named_custom_rung):
        # it is xAI's model only when that endpoint is api.x.ai itself.
        from hermes_cli.runtime_provider_custom import _get_named_custom_provider
        from utils import base_url_hostname
        entry = _get_named_custom_provider(provider, config=config, resolve_credentials=False)
        if entry:
            return base_url_hostname(entry.get("base_url") or "") == "api.x.ai"
        return True

    main_model = config.get("model")
    if isinstance(main_model, str):
        if _main_is_xai(main_model, config.get("provider")):
            _check("model", main_model)
    elif isinstance(main_model, dict):
        key = "default" if main_model.get("default") else "model"
        provider = main_model.get("provider") or config.get("provider")
        if _main_is_xai(main_model.get(key), provider):
            _check(f"model.{key}", main_model.get(key))
    # Only the web search slot: other providers may still serve grok-build-0.1, and ``auxiliary`` can point at one.
    search_model = (_section("web", "xai") or {}).get("model")
    if isinstance(search_model, str) and _normalize(search_model) == "grok-build-0.1":
        issues.append(RetirementIssue("web.xai.model", search_model, "grok-4.7", retires_on="November 19, 2026",
                                      guide_url="https://docs.x.ai/developers/release-notes"))
    for slot_name, slot_cfg in (_section("auxiliary") or {}).items():
        if isinstance(slot_cfg, dict):
            _check(f"auxiliary.{slot_name}.model", slot_cfg.get("model"))
    for path in (("delegation",), ("tts", "xai"), ("plugins", "image_gen", "xai")):
        _check_section(*path)
    image_gen = _section("image_gen") or {}
    _check("image_gen.xai.model", (_section("image_gen", "xai") or {}).get("model"), _RETIRED_IMAGE_PICKS)
    if str(image_gen.get("provider") or "").strip().lower() == "xai":
        _check("image_gen.model", image_gen.get("model"), _RETIRED_IMAGE_PICKS)
    return issues


def _written_model(issue: RetirementIssue) -> str:
    """The id the migration writes: the main model keeps an explicit provider prefix
    (OpenRouter's ``x-ai/grok-3`` must stay routable); other slots get the bare replacement."""
    if not _is_main_slot(issue.config_path):
        return issue.replacement
    current = issue.current_model.strip()
    return current[: len(current) - len(_normalize(current))] + issue.replacement


def format_issue(issue: RetirementIssue) -> str:
    """One-line human-readable rendering of a retirement issue."""
    written = _written_model(issue)
    parts = [f"{issue.config_path}: {issue.current_model!r} → use {written!r}"]
    if issue.reasoning_effort and _is_main_slot(issue.config_path):
        # Main-model reasoning is read from agent.reasoning_overrides; the migration writes none.
        parts.append(
            f"({written} reasons by default; to keep reasoning off for it add "
            f"agent.reasoning_overrides: {{{written}: {issue.reasoning_effort}}} "
            f"(this also applies to any other use of {written}))")
    elif issue.reasoning_effort:
        parts.append(f'(set reasoning_effort: "{issue.reasoning_effort}")')
    if issue.note:
        parts.append(f"[note: {issue.note}]")
    parts.append(f"[xAI retirement: {issue.retires_on}]")
    return " ".join(parts)


def guide_urls(issues: Iterable[RetirementIssue]) -> list[str]:
    """Distinct migration-guide URLs among ``issues``, sorted for stable output."""
    return sorted({issue.guide_url for issue in issues if issue.guide_url})


@dataclass(frozen=True)
class ApplyResult:
    """Outcome of an apply_migration call."""

    file_path: Path
    backup_path: Optional[Path]
    issues_resolved: list[RetirementIssue]
    config_changed: bool
    notes: tuple[str, ...] = ()  # slots left as-is, with what the user should do instead


def _env_var_name(raw: str) -> str:
    """``VAR`` from a ``${VAR}`` / ``${VAR:-x}`` reference (load_config expands these)."""
    ref = raw[raw.index("${") + 2:]
    return ref.split("}")[0].split(":")[0].strip() or raw


def _is_main_slot(dotted_path: str) -> bool:
    return dotted_path.split(".")[0] == "model"


def _walk_to_parent(yaml_doc: Any, dotted_path: str) -> tuple[Any, str]:
    """Resolve a dotted slot path to (parent_mapping, leaf_key) in the raw file.

    The main model is reported as load_config normalizes it (``model.default``); its raw home is a
    root ``model: <id>`` string, else the first set of ``default``/``model``/``name`` (the order
    config_model_section's alias normalization reads).
    """
    if not isinstance(yaml_doc, dict):
        raise KeyError(f"Root document is not a mapping: {dotted_path!r}")
    if _is_main_slot(dotted_path):
        raw = yaml_doc.get("model")
        if isinstance(raw, str):
            return yaml_doc, "model"
        if isinstance(raw, dict):
            for key in ("default", "model", "name"):
                value = raw.get(key)
                if isinstance(value, dict):  # nested ``default: {provider: xai, model: grok-3}``
                    for inner in ("model", "default"):
                        if isinstance(value.get(inner), str) and value.get(inner):
                            return value, inner
                elif value:
                    return raw, key
        raise KeyError(f"No main model in the file for {dotted_path!r}")
    *parents, leaf = dotted_path.split(".")
    node = yaml_doc
    for segment in parents:
        if not isinstance(node, dict) or segment not in node:
            raise KeyError(f"Path segment {segment!r} missing in {dotted_path!r}")
        node = node[segment]
    return node, leaf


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

    resolved: list[RetirementIssue] = []
    notes: list[str] = []
    for issue in issues:
        try:
            parent, leaf = _walk_to_parent(doc, issue.config_path)
        except KeyError:
            continue  # slot vanished between scan and apply
        raw = parent.get(leaf) if isinstance(parent, dict) else None
        if isinstance(raw, str) and "${" in raw:
            # The file reads an env var: rewriting the literal would drop that indirection.
            notes.append(f"{issue.config_path} reads {raw} (= {issue.current_model}): "
                         f"set {_env_var_name(raw)}={_written_model(issue)}")
            continue
        if raw != issue.current_model:
            continue  # the scanned model is not this file's (a managed overlay supplies it)
        parent[leaf] = _written_model(issue)
        if issue.reasoning_effort and not _is_main_slot(issue.config_path):
            parent["reasoning_effort"] = issue.reasoning_effort
        resolved.append(issue)
    if not resolved:
        return ApplyResult(file_path=config_path, backup_path=None, issues_resolved=[],
                           config_changed=False, notes=tuple(notes))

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
