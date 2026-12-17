"""Managed scope — IT-pushed, user-immutable config & env layer.

DISTINCT from ``hermes_cli.config.is_managed()`` / ``HERMES_MANAGED`` (a coarse package-manager
write-lock that blocks all mutation); this layer injects specific immutable values. The two are
independent and may coexist. v1 enforcement is filesystem permissions only (see
``docs/design/managed-scope.md`` §7); ``get_managed_dir()`` is the single seam for adding
macOS / Windows native locations later.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


# Stale-module bridge: this module binds ``utils`` names at import time, so a fresh
# import in a post-pull updater process (pre-handoff purge keeps root modules cached) dies
# unless the stale ``utils`` is dropped first. See hermes_cli.stale_modules.
from hermes_cli.stale_modules import drop_stale_root_modules

drop_stale_root_modules()

from utils import fast_safe_load, file_cache_version, file_signature  # file_signature: bound for the bridge above
from hermes_cli.profile_env import load_env_file
from hermes_platform.host.facts import os_family

logger = logging.getLogger(__name__)


def default_managed_dir(platform: str) -> Optional[Path]:
    """``/etc/hermes`` on POSIX. None on Windows (``platform`` is ``sys.platform``'s value): there
    that path is ``<drive>:\\etc\\hermes``, a folder any local account may create, so it says nothing
    about who wrote it; IT sets ``HERMES_MANAGED_DIR`` instead. Other-platform locations belong ONLY here."""
    return None if platform == "win32" else Path("/etc/hermes")


_DEFAULT_MANAGED_DIR = default_managed_dir(os_family())

_CACHE_LOCK = threading.Lock()
# path_key -> (*file_cache_version, parsed)
_CONFIG_CACHE: dict[str, tuple] = {}
_ENV_CACHE: dict[str, tuple] = {}
_WARNED: set[tuple[str, str]] = set()  # (file, error) parse failures already logged


def _under_pytest() -> bool:
    """True inside the test suite: ignore the system ``/etc/hermes`` so a real managed scope on a
    dev/CI box can't leak policy into the suite. An explicit ``HERMES_MANAGED_DIR`` still wins."""
    return "PYTEST_CURRENT_TEST" in os.environ


def get_managed_dir() -> Optional[Path]:
    """Resolve the managed-scope directory, or None when no scope is present.

    Priority: ``$HERMES_MANAGED_DIR`` (IT-only bootstrap override; never persisted to any .env;
    honored only when non-empty AND the directory exists), then ``/etc/hermes`` when it exists
    (``default_managed_dir``: none on Windows). A missing directory resolves to None — the common
    case, so it must be cheap + side-effect-free.
    """
    override = os.environ.get("HERMES_MANAGED_DIR", "").strip()
    if override:
        p = Path(override)
    elif _under_pytest() or _DEFAULT_MANAGED_DIR is None:
        return None
    else:
        p = _DEFAULT_MANAGED_DIR
    return p if p.is_dir() else None


def _raise_if_managed_dir_unreadable() -> None:
    """For strict loads that found no scope: ``Path.is_dir`` also says False when the stat fails,
    which must not read as "no managed scope"."""
    override = os.environ.get("HERMES_MANAGED_DIR", "").strip()
    path = Path(override) if override else _DEFAULT_MANAGED_DIR
    if path is None or (not override and _under_pytest()):
        return
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return


def invalidate_managed_cache() -> None:
    """Drop cached managed config/env. For tests and post-edit reloads."""
    with _CACHE_LOCK:
        _CONFIG_CACHE.clear()
        _ENV_CACHE.clear()
        _WARNED.clear()


def _cached_read(path: Path, cache: dict[str, tuple], parse, *, strict: bool = False):
    """Shared stat-signature-keyed read; returns a deepcopy of the parsed value.

    ``None`` when the file is absent or fails to parse (fail-open). A parse failure is logged
    LOUDLY — the admin needs to know their policy isn't applied — but never raises, so a malformed
    managed file can't brick startup. *strict* re-raises read/parse failures (only a missing file is
    absent) for a security gate that must fail closed instead.
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return None  # absent
    except OSError:
        if strict:
            raise
        return None
    key = file_cache_version(path, st)
    path_key = str(path)
    from hermes_cli.config_backend import versioned_cache_value

    with _CACHE_LOCK:
        cached = versioned_cache_value(cache, path_key, key)
        if cached is not None:
            return copy.deepcopy(cached)
    try:
        parsed = parse(path)
    except Exception as exc:
        if strict:
            raise
        logger.warning(
            "managed scope: failed to parse %s: %s — IGNORING this managed file. "
            "Admin policy from this file is NOT being applied. Fix and restart.",
            path, exc)
        return None
    with _CACHE_LOCK:
        cache[path_key] = (*key, copy.deepcopy(parsed))
    return parsed


def _load_managed_file(name: str, cache: dict[str, tuple], parse, *, strict: bool = False) -> dict:
    managed_dir = get_managed_dir()
    if managed_dir is None:
        if strict:
            _raise_if_managed_dir_unreadable()
        return {}
    parsed = _cached_read(managed_dir / name, cache, parse, strict=strict)
    if isinstance(parsed, dict):
        return parsed
    if strict and parsed is not None:
        raise ValueError(f"managed {name}: the top level must be a mapping")
    return {}


CONFIG_FRAGMENT_DIR = "config.d"
_FRAGMENT_SUFFIXES = (".yaml", ".yml")


@dataclass
class ManagedConfigReport:
    """The composed managed config and where each pinned leaf came from.

    ``origins`` maps a dotted leaf key to the file whose value won; ``conflicts`` lists
    ``(key, winner, overridden files)`` where an earlier file set a different value for that key (or
    a parent/child of it); ``problems`` lists ``(file, error)`` for files that could not be applied."""
    config: dict = field(default_factory=dict)
    sources: list = field(default_factory=list)
    origins: dict = field(default_factory=dict)
    conflicts: list = field(default_factory=list)
    problems: list = field(default_factory=list)


def managed_config_files(managed_dir: Optional[Path] = None, *, strict: bool = False) -> list[Path]:
    """Managed config files in merge order, without parsing: ``config.yaml``, then every
    ``config.d/*.yaml`` / ``*.yml`` sorted by file name (hidden files skipped). Later files win per key.
    *strict* raises when ``config.d`` exists but cannot be listed."""
    if managed_dir is None:
        managed_dir = get_managed_dir()
    if managed_dir is None:
        return []
    base = managed_dir / "config.yaml"
    try:
        base.stat()  # config-reader: ok — managed overlay, existence probe only
        files = [base]
    except FileNotFoundError:
        files = []
    except OSError:
        files = [base]  # unreadable is not absent: the read reports it (or raises under strict)
    try:
        entries = sorted(os.scandir(managed_dir / CONFIG_FRAGMENT_DIR), key=lambda e: e.name)
    except (FileNotFoundError, NotADirectoryError):
        return files
    except OSError:
        if strict:
            raise
        logger.warning("managed scope: cannot list %s — its policy fragments are NOT being applied",
                       managed_dir / CONFIG_FRAGMENT_DIR, exc_info=True)
        return files
    return files + [Path(e.path) for e in entries
                    if not e.name.startswith(".") and e.name.endswith(_FRAGMENT_SUFFIXES) and e.is_file()]


def managed_config_signature() -> tuple:
    """A cache key that changes when any managed config file is added, removed or edited."""
    managed_dir = get_managed_dir()
    if managed_dir is None:
        return ()
    sig = []
    for path in managed_config_files(managed_dir):
        try:
            sig.append((path.name, file_cache_version(path)))
        except OSError as exc:
            sig.append((path.name, type(exc).__name__))
    return (str(managed_dir), tuple(sig))


def _read_config_layer(path: Path, strict: bool, problems: list) -> Optional[dict]:
    try:
        parsed = _cached_read(path, _CONFIG_CACHE, _parse_managed_config, strict=True)
        if parsed is not None and not isinstance(parsed, dict):
            raise ValueError(f"managed {path.name}: the top level must be a mapping")
        return parsed
    except Exception as exc:
        if strict:
            raise
        if (str(path), str(exc)) not in _WARNED:  # once per file and error, not on every config read
            _WARNED.add((str(path), str(exc)))
            logger.warning(
                "managed scope: failed to parse %s: %s — IGNORING this managed file. "
                "Admin policy from this file is NOT being applied. Fix and restart.", path, exc)
        problems.append((path, str(exc)))
        return None


def _leaf_value(d: dict, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return _MISSING
        d = d[part]
    return d


_MISSING = object()


def _record_origins(report: ManagedConfigReport, layers: list[tuple[Path, dict]]) -> None:
    """Fill ``origins`` and ``conflicts`` from the layers in merge order (later wins per leaf)."""
    flat = [(path, layer, _flatten_keys(layer)) for path, layer in layers]
    for key in sorted(_flatten_keys(report.config)):
        writers = [i for i, (_p, _l, keys) in enumerate(flat) if key in keys]
        if not writers:
            continue
        win = writers[-1]
        value = _leaf_value(flat[win][1], key)
        lost = tuple(path for i, (path, layer, keys) in enumerate(flat[:win])
                     if (key in keys and _leaf_value(layer, key) != value)
                     or any(k.startswith(key + ".") or key.startswith(k + ".") for k in keys))
        report.origins[key] = flat[win][0]
        if lost:
            report.conflicts.append((key, flat[win][0], lost))


def managed_config_report(*, strict: bool = False) -> ManagedConfigReport:
    """Compose ``config.yaml`` and ``config.d`` fragments (see :func:`managed_config_files`).

    Mappings merge per key; any other value (string, number, list) from a later file replaces the
    earlier one. A file that cannot be read or parsed is skipped with a loud warning and listed in
    ``problems`` (the others still apply), or raises under *strict*, so a security gate fails closed.
    Empty under a config backend that takes config and locks from elsewhere (remote mode, D18; boot
    warns about the files)."""
    from hermes_cli.config_backend import get_config_backend

    report = ManagedConfigReport()
    if not get_config_backend().honors_managed_config():
        return report
    managed_dir = get_managed_dir()
    if managed_dir is None:
        if strict:
            _raise_if_managed_dir_unreadable()
        return report
    report.sources = managed_config_files(managed_dir, strict=strict)
    layers = [(p, layer) for p in report.sources
              if (layer := _read_config_layer(p, strict, report.problems)) is not None]
    if len(layers) == 1 and layers[0][0].parent == managed_dir:
        report.config = layers[0][1]  # config.yaml alone: returned exactly as written
    elif layers:
        from hermes_cli.config import _deep_merge  # lazy: config imports managed_scope
        promoted = [(p, promote_bare_models({}, layer)[1]) for p, layer in layers]
        for _path, layer in promoted:
            report.config = _deep_merge(report.config, layer)
        layers = promoted
    _record_origins(report, layers)
    return report


def load_managed_config(*, strict: bool = False) -> dict:
    """The composed managed config (``config.yaml`` + ``config.d`` fragments), or {} when absent.
    Always {} in remote mode. *strict* raises on an unreadable or malformed file instead of skipping it."""
    return managed_config_report(strict=strict).config


def _parse_managed_config(path: Path):
    doc = fast_safe_load(path.read_text(encoding="utf-8-sig"))
    return {} if doc is None else doc  # an empty file is an empty layer; `[]` or `false` is malformed


def load_managed_env() -> dict[str, str]:
    """Parsed managed .env (KEY=VALUE), or {} when absent (fail-open)."""
    return _load_managed_file(".env", _ENV_CACHE, _parse_managed_env)


def _parse_managed_env(path: Path) -> dict[str, str]:
    path.read_text(encoding="utf-8-sig")  # load_env_file swallows decode errors; an admin file must fail LOUD
    return load_env_file(path)


def promote_bare_models(config: dict, managed: dict) -> tuple[dict, dict]:
    """Promote bare root ``model: x`` strings to ``{"default": x}`` before the deep merge: always on
    the managed side, and on the user side when the managed model is a mapping, so a managed
    ``model.provider`` keeps the user's model. A promoted side is a shallow copy; the other is
    returned as passed."""
    if isinstance(managed.get("model"), str):
        managed = {**managed, "model": {"default": managed["model"]}}
    if isinstance(config.get("model"), str) and isinstance(managed.get("model"), dict):
        config = {**config, "model": {"default": config["model"]}}
    return config, managed


def apply_managed_overlay(config: dict, *, strict: bool = False, expand: bool = True) -> dict:
    """Overlay administrator-pinned config values on top of an already-built dict.

    ``${VAR}`` refs in the managed config expand against the PROCESS env only, so a user cannot
    shadow a managed literal via a ref they control; a bare root ``model: x/y`` string is promoted
    to ``model.default`` so it can't clobber the dict shape callers expect; managed values
    deep-merge ON TOP per leaf while sibling keys stay user-controlled. Returns ``config`` unchanged
    when no scope is present; an error also returns it unchanged, or raises under *strict*.
    Otherwise returns a merged copy. Use ``expand=False`` only for provenance reads
    that must retain the original templates in both layers.
    """
    try:
        managed = load_managed_config(strict=strict)
        if not managed:
            return config
        # Imported lazily to avoid an import cycle (config imports managed_scope).
        from hermes_cli.config import _deep_merge, _expand_env_vars, _normalize_root_model_keys
        normalized = _normalize_root_model_keys(_expand_env_vars(managed) if expand else managed)
        return _deep_merge(*promote_bare_models(config, normalized))
    except Exception:
        if strict:
            raise
        logger.warning("managed scope: failed to apply config overlay", exc_info=True)
        return config


def _flatten_keys(d: dict, prefix: str = "") -> set:
    keys: set = set()
    for k, v in d.items():
        dotted = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v:
            keys |= _flatten_keys(v, dotted)
        else:
            keys.add(dotted)
    return keys


def managed_config_keys() -> set:
    """Dotted leaf keys pinned by the managed config (e.g. {'model.default'})."""
    return _flatten_keys(load_managed_config())


def managed_config_origin(dotted_key: str) -> Optional[Path]:
    """The managed file whose value for the exact dotted key wins, or None when unpinned."""
    return managed_config_report().origins.get(dotted_key)


def is_key_managed(dotted_key: str) -> bool:
    """True if the exact dotted config key is pinned by the managed layer."""
    return dotted_key in managed_config_keys()


def is_env_managed(name: str) -> bool:
    """True if the env var name is pinned by the managed .env layer."""
    return name in load_managed_env()


def pinned_terminal_backend() -> Optional[str]:
    """The non-empty ``terminal.backend`` the managed config pins, or None. An empty or null value
    names no backend to run, so it pins nothing."""
    terminal = apply_managed_overlay({}).get("terminal")
    backend = terminal.get("backend") if isinstance(terminal, dict) else None
    return (backend.strip() or None) if isinstance(backend, str) else None
