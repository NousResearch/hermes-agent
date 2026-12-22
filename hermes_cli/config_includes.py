"""``include:`` / ``includes:`` in config.yaml: merge order, change detection, save-side stripping.

A config file may name other YAML files (paths relative to the declaring file) whose values sit
under its own: the declaring file wins, nested includes recurse, cycles are skipped. Loaders cache
on the root file's signature, so each include's stat signature is recorded and re-checked without
reparsing YAML. A missing include is skipped with a warning and an empty one declares nothing; one
that cannot be resolved, stat'ed, read or parsed into a mapping raises ``ConfigIncludeError``: a
partial policy is not a safe fallback.
"""

from __future__ import annotations

import copy
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

from hermes_cli.config_env_refs import _env_ref_lookup
from hermes_cli.config_model_section import _normalize_root_model_keys
from hermes_constants import get_hermes_home
from utils import fast_safe_load, file_signature

logger = logging.getLogger(__name__)

CONFIG_INCLUDE_KEYS = ("include", "includes")
_PATH_REF = re.compile(r"\${([^}]+)}|\$(\w+)" + (r"|%([^%]+)%" if os.name == "nt" else ""))
IncludeSignatures = tuple[tuple[Any, ...], ...]


class ConfigIncludeError(ValueError):
    """An include could not be read; a partial policy is not a safe fallback."""


class IncludedConfig(dict):
    """Keep the dependencies of this particular read, not the latest read of the same path."""

    def __init__(self, data: dict[str, Any], signatures: IncludeSignatures):
        super().__init__(data)
        self.signatures = signatures

    def copy(self) -> IncludedConfig:
        return IncludedConfig(self, self.signatures)


def _expand_path_ref(match: re.Match) -> str:
    # Expand once: a scoped miss (or a dollar sign in the result) must never be
    # handed to os.path.expandvars, which reads the launch profile's environment.
    from hermes_cli.config import _env_ref_var_name

    name = _env_ref_var_name(next(part for part in match.groups() if part is not None))
    if name == "HERMES_HOME":
        return str(get_hermes_home())
    value = _env_ref_lookup(name) if name else None
    return match[0] if value is None else value


def without_include_keys(config: dict[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in config.items() if k not in CONFIG_INCLUDE_KEYS}


def iter_include_values(config: dict[str, Any]) -> list[Any]:
    values: list[Any] = []
    for key in CONFIG_INCLUDE_KEYS:
        raw = config.get(key)
        if raw is not None:
            values.extend(raw if isinstance(raw, list) else [raw])
    return values


def resolve_include_path(config_path: Path, raw: Any) -> Optional[Path]:
    if not isinstance(raw, str) or not raw.strip():
        logger.warning("Ignoring non-string config include entry in %s", config_path)
        return None
    path = Path(_PATH_REF.sub(_expand_path_ref, os.path.expanduser(raw.strip())))
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def read_config_yaml(path: Path) -> dict[str, Any]:
    """An include's mapping; an empty file (or a bare ``null``) declares nothing.

    Any other non-mapping root (a list, ``7``, ``false``) is an error, not an empty policy.
    """
    with open(path, encoding="utf-8-sig") as f:
        data = fast_safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config include root is a {type(data).__name__}, not a mapping")
    return data


def merge_config_includes(
    config_path: Path, config: dict[str, Any], *, seen: Optional[set[Path]] = None,
) -> tuple[dict[str, Any], IncludeSignatures]:
    """Merge relative includes in order, with the declaring file taking precedence."""
    if not any(key in config for key in CONFIG_INCLUDE_KEYS):
        return config, ()
    from hermes_cli.config import _deep_merge

    seen = set(seen or ()) | {config_path.resolve()}
    merged: dict[str, Any] = {}
    signatures: list[tuple[Any, ...]] = []
    for raw_include in iter_include_values(config):
        try:
            include_path = resolve_include_path(config_path, raw_include)
        except (OSError, RuntimeError) as e:
            raise ConfigIncludeError(f"Unresolvable config include {raw_include!r} in {config_path}") from e
        if include_path is None:
            continue
        if include_path in seen:
            logger.warning("Skipping recursive config include %s from %s", include_path, config_path)
            continue
        try:
            st = include_path.stat()
        except FileNotFoundError:
            logger.warning("Config include %s referenced by %s does not exist", include_path, config_path)
            signatures.append((str(config_path), raw_include, str(include_path), -1, -1, -1, -1))
            continue
        except OSError as e:
            # Only absence is the documented skip; an include we cannot inspect may hold policy.
            raise ConfigIncludeError(f"Unreadable config include {include_path}") from e
        signatures.append((str(config_path), raw_include, str(include_path), *file_signature(st)))
        try:
            include_config = read_config_yaml(include_path)
        except Exception as e:
            raise ConfigIncludeError(f"Invalid config include {include_path}") from e
        include_merged, include_sig = merge_config_includes(include_path, include_config, seen=seen)
        signatures.extend(include_sig)
        # Resolve aliases within a layer: a lower layer's model.default must
        # not win over the declaring file's model.name.
        merged = _deep_merge(merged, _normalize_root_model_keys(include_merged))
    own = _normalize_root_model_keys(without_include_keys(config))
    return _deep_merge(merged, own), tuple(signatures)


def config_includes_unchanged(signatures: IncludeSignatures) -> bool:
    """Stat dependencies without reparsing YAML; each reader owns its snapshot."""
    for parent, raw, previous_path, *previous_signature in signatures:
        try:
            path = resolve_include_path(Path(parent), raw)
        except (OSError, RuntimeError):
            return False  # reparse, so the loader's include boundary decides
        if path is None or str(path) != previous_path:
            return False
        try:
            signature = file_signature(path.stat())
        except FileNotFoundError:
            signature = (-1, -1, -1, -1)
        except OSError:
            return False
        if signature != tuple(previous_signature):
            return False
    return True


def recover_last_good(config_path: Path, path_key: str, error: ConfigIncludeError):
    """load_config()'s answer to an unreadable include: the last expanded config, or re-raise.

    A root-only backup cannot prove the included policy was loaded, so the root file's backups are
    not consulted. Recovery is never cached under the root signature: repairing only a newly
    introduced include must be visible on the next read.
    """
    from hermes_cli import config as _config

    lkg = _config._LAST_EXPANDED_CONFIG_BY_PATH.get(path_key)
    if lkg is None:
        raise error
    _config._warn_config_parse_failure(config_path, error, fallback="last-known-good")
    return _config.FailedConfigRead(_config._expand_env_vars(copy.deepcopy(lkg)), error=error)


def check_include_snapshot(source: dict[str, Any], current: Optional[IncludeSignatures] = None) -> None:
    """Check before locking, then verify the actual stripping baseline under the writer lock."""
    if not isinstance(source, IncludedConfig):
        return
    if (current is not None and current != source.signatures) or not config_includes_unchanged(source.signatures):
        raise ConfigIncludeError("Config include changed since load; reload before saving")


def includes_for_save(
    config_path: Path, raw: dict[str, Any], source: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recover the raw directives and the canonical, unexpanded values they contribute."""
    from hermes_cli.config import _canonicalize_config

    declarations = {key: raw[key] for key in CONFIG_INCLUDE_KEYS if key in raw}
    included, signatures = merge_config_includes(config_path, declarations)
    check_include_snapshot(source, signatures)
    return declarations, _canonicalize_config(included) if included else included


def _fallback_templates(chain: list, raw: dict, loaded: dict) -> tuple[list, list]:
    """Align both template baselines to the edited chain, including promoted legacy entries."""
    from hermes_cli.config import _expand_env_vars
    from hermes_cli.fallback_config import _entry_identity, _iter_fallback_entries

    # Match the runtime's first-wins route identity, not a list index or just
    # provider/model: two endpoints can have different credential templates.
    routes, positions = {}, {}
    for key in ("fallback_providers", "fallback_model"):
        templates, previous = raw.get(key), loaded.get(key)
        templates = templates if isinstance(templates, list) else [templates]
        previous = previous if isinstance(previous, list) else [previous]
        for index, template in enumerate(templates):
            if not isinstance(template, dict):
                continue
            entry = previous[index] if index < len(previous) else None
            if not isinstance(entry, dict):
                entry = _expand_env_vars(template)
            # Compare with what the CLI saw (it strips trailing URL slashes).
            for normalized in _iter_fallback_entries(key, entry):
                routes.setdefault(_entry_identity(normalized), (template, normalized))
                if key == "fallback_providers":
                    positions[index] = template, normalized
    # An in-place model change has a new identity. Keep the normal positional
    # comparison for such edits; only unchanged fields regain a reference.
    pairs = [routes.get(_entry_identity(item), positions.get(i, (None, None))) for i, item in enumerate(chain)]
    return [template for template, _ in pairs], [old for _, old in pairs]


def preserve_templates(current: dict, raw: dict, included: dict, loaded: Optional[dict]) -> dict:
    from hermes_cli.config import _deep_merge, _preserve_env_ref_templates

    if included:
        raw = _deep_merge(included, raw)
        chain = current.get("fallback_providers")
        if isinstance(chain, list) and chain and all(isinstance(item, dict) for item in chain):
            templates, previous = _fallback_templates(chain, raw, loaded or {})
            # The route identity already aligned the entries. Do not rematch
            # the list by name: names themselves can be environment references.
            restored = _preserve_env_ref_templates(
                {key: value for key, value in current.items() if key != "fallback_providers"}, raw, loaded)
            restored["fallback_providers"] = [
                _preserve_env_ref_templates(item, template, old)
                for item, template, old in zip(chain, templates, previous)
            ]
            return restored
    return _preserve_env_ref_templates(current, raw, loaded)


def saved_snapshot(config_path: Path, saved: dict, included: dict) -> dict:
    """Rebuild the complete recovery view from the same layers used for the write."""
    from hermes_cli import config
    from hermes_cli.config_store import _merge_user_layer

    # A partial writer only knows the root. Never promote that sparse mapping
    # to last-known-good, or a broken include would silently drop policy.
    user = config._deep_merge(included, without_include_keys(saved))
    merged, _, _ = _merge_user_layer(config_path, copy.deepcopy(config.DEFAULT_CONFIG), user)
    expanded = config._expand_env_vars(config._canonicalize_config(merged))
    return config._merge_managed_overlay(expanded)[0]


def strip_included_config_values(
    config: dict[str, Any], included: dict[str, Any], *,
    preserve_keys: Optional[set[tuple[str, ...]]] = None,
) -> dict[str, Any]:
    """Keep explicit overrides; do not materialize unchanged included values."""
    preserve_keys = set(preserve_keys or ())
    omitted = object()

    def strip(value: Any, baseline: Any, path: tuple[str, ...]) -> Any:
        if path in preserve_keys:
            return copy.deepcopy(value)
        if isinstance(value, dict):
            baseline_dict = baseline if isinstance(baseline, dict) else {}
            out = {}
            for key, child in value.items():
                stripped = strip(child, baseline_dict.get(key, omitted), path + (key,))
                if stripped is not omitted:
                    out[key] = stripped
            return out if out else omitted
        return omitted if baseline is not omitted and value == baseline else copy.deepcopy(value)

    result = {}
    for key, value in config.items():
        stripped = strip(value, included.get(key, omitted), (key,))
        if stripped is not omitted:
            result[key] = stripped
    return result


def strip_for_save(
    normalized: dict[str, Any], included: dict[str, Any], declarations: dict[str, Any],
    preserve_keys: set[tuple[str, ...]], *, strip_defaults: bool,
) -> dict[str, Any]:
    """What save_config writes: included values only where overridden, plus the declarations."""
    from hermes_cli.config import DEFAULT_CONFIG, _deep_merge, _strip_default_values

    if included:
        normalized = strip_included_config_values(normalized, included, preserve_keys=preserve_keys)
    if strip_defaults:
        # A schema default (e.g. an empty fallback chain) can be a real override:
        # compare against what a reload would inherit if the key were omitted.
        defaults = _deep_merge(DEFAULT_CONFIG, included) if included else DEFAULT_CONFIG
        normalized = _strip_default_values(normalized, defaults, preserve_keys=preserve_keys)
    normalized.update(copy.deepcopy(declarations))
    return normalized
