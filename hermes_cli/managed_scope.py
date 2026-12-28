"""Managed scope — IT-pushed, user-immutable config & env layer.

DISTINCT from ``hermes_cli.config.is_managed()`` / ``HERMES_MANAGED`` (a coarse package-manager
write-lock that blocks all mutation); this layer injects specific immutable values. The two are
independent and may coexist. The managed folder's enforcement is filesystem permissions only (see
``docs/design/managed-scope.md`` §7); ``get_managed_dir()`` is its single seam. Config keys may also
arrive through the OS's machine-policy channel (macOS configuration profile, Windows HKLM policy):
``load_native_policy()`` reads those read-only and they win over the folder's config.yaml.
"""
from __future__ import annotations

import copy
import logging
import os
import threading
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
# platform -> (monotonic read time, validated native policy); re-read after the TTL so an
# MDM/Group Policy refresh reaches a long-running process without a stat-able file to key on.
_NATIVE_CACHE: dict[str, tuple] = {}
_NATIVE_CACHE_TTL_S = 5.0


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
        _NATIVE_CACHE.clear()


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


def load_managed_config(*, strict: bool = False) -> dict:
    """The managed config layer: the managed folder's config.yaml with native machine policy
    (``load_native_policy``) deep-merged on top, or {} when neither exists. Each part fails open on
    its own (a malformed part is ignored loudly). Always {} under a config backend that takes config
    and locks from elsewhere (remote mode, D18; boot warns about the file), native policy included.
    *strict* raises on an unreadable or malformed part instead of ignoring it."""
    from hermes_cli.config_backend import get_config_backend

    if not get_config_backend().honors_managed_config():
        return {}
    folder = _load_managed_file("config.yaml", _CONFIG_CACHE, _parse_managed_config, strict=strict)
    native = load_native_policy(strict=strict)
    if not native:
        return folder
    from hermes_cli.config import _deep_merge  # lazy: config imports this module

    return _deep_merge(folder, native)


# --- Native machine policy ------------------------------------------------------------------------
# Read-only. Hermes never writes a profile or a registry value; the OS management channel (MDM
# configuration profile, Group Policy / Intune) is the only writer we trust, so each reader checks
# that the source could only have come from an administrator.

MACOS_POLICY_DOMAIN = "com.nousresearch.hermes"
MACOS_MANAGED_PREFS_DIR = Path("/Library/Managed Preferences")  # machine-wide; per-user subfolders are ignored
WINDOWS_POLICY_KEY = r"SOFTWARE\Policies\NousResearch\Hermes"
WINDOWS_POLICY_VALUE = "Config"  # REG_SZ / REG_MULTI_SZ holding a YAML (or JSON) mapping
_TRUSTED_POLICY_OWNER_UIDS = frozenset({0})
_POLICY_SCALARS = (str, int, float, bool, type(None))


def _native_policy_platform() -> Optional[str]:
    """Platform whose native policy store to read; None under pytest (as for ``/etc/hermes``)."""
    return None if _under_pytest() else os_family()


def _validate_policy_tree(value, path: str = "") -> None:
    """Native policy must be a config-shaped mapping: string keys, YAML-representable leaves."""
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str) or not k:
                raise ValueError(f"policy key {path + repr(k)} must be a non-empty string")
            _validate_policy_tree(v, f"{path}{k}.")
    elif isinstance(value, list):
        for item in value:
            _validate_policy_tree(item, path)
    elif not isinstance(value, _POLICY_SCALARS):
        raise ValueError(f"policy value at {path.rstrip('.') or '<root>'} has unsupported type {type(value).__name__}")


def _macos_policy_path() -> Path:
    return MACOS_MANAGED_PREFS_DIR / f"{MACOS_POLICY_DOMAIN}.plist"


def _read_macos_policy() -> Optional[dict]:
    """The machine-wide managed preferences plist an MDM configuration profile installs, or None.
    Refused unless the file and its folder are owned by root and not group/world-writable."""
    import plistlib
    import stat

    path = _macos_policy_path()
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    for p, s in ((path, st), (path.parent, path.parent.lstat())):
        if stat.S_ISLNK(s.st_mode) or s.st_uid not in _TRUSTED_POLICY_OWNER_UIDS or s.st_mode & 0o022:
            raise PermissionError(f"{p} is not administrator-owned and write-protected; refusing it as policy")
    with path.open("rb") as fh:
        return plistlib.load(fh)


def _read_windows_policy() -> Optional[dict]:
    """``HKLM\\SOFTWARE\\Policies\\NousResearch\\Hermes`` value ``Config`` (64-bit view), or None.
    ``HKLM\\SOFTWARE\\Policies`` is writable only by administrators and SYSTEM by default."""
    import importlib
    from typing import Any

    winreg: Any = importlib.import_module("winreg")  # Windows-only: untyped on the other platforms
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, WINDOWS_POLICY_KEY, 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            value, kind = winreg.QueryValueEx(key, WINDOWS_POLICY_VALUE)
    except FileNotFoundError:
        return None
    if kind == winreg.REG_MULTI_SZ and isinstance(value, list):
        value = "\n".join(value)
    elif kind != winreg.REG_SZ:
        raise ValueError(f"{WINDOWS_POLICY_VALUE} must be REG_SZ or REG_MULTI_SZ")
    doc = fast_safe_load(value)
    return {} if doc is None else doc


_NATIVE_POLICY_READERS = {"darwin": _read_macos_policy, "win32": _read_windows_policy}
_NATIVE_POLICY_LABELS = {
    "darwin": lambda: f"macOS configuration profile {MACOS_POLICY_DOMAIN}",
    "win32": lambda: f"Windows machine policy HKLM\\{WINDOWS_POLICY_KEY}\\{WINDOWS_POLICY_VALUE}",
}


def load_native_policy(*, strict: bool = False) -> dict:
    """Config keys pinned through the OS's own machine-policy channel, or {} (none on Linux and
    other platforms, which keep the ``/etc/hermes`` folder). Untrusted or malformed policy is
    ignored loudly and never half-applied; *strict* raises instead."""
    import time

    platform = _native_policy_platform()
    reader = _NATIVE_POLICY_READERS.get(platform) if platform else None
    if platform is None or reader is None:
        return {}
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _NATIVE_CACHE.get(platform)
    if not strict and hit is not None and now - hit[0] < _NATIVE_CACHE_TTL_S:
        return copy.deepcopy(hit[1])
    try:
        doc = reader()
        doc = {} if doc is None else doc
        if not isinstance(doc, dict):
            raise ValueError("the top level must be a mapping")
        _validate_policy_tree(doc)
    except Exception as exc:
        if strict:
            raise
        logger.warning("managed scope: ignoring %s: %s. Administrator policy from it is NOT applied.",
                       _NATIVE_POLICY_LABELS[platform](), exc)
        doc = {}
    with _CACHE_LOCK:
        _NATIVE_CACHE[platform] = (now, copy.deepcopy(doc))
    return doc


def managed_policy_sources() -> list[str]:
    """Human-readable origins of the managed config layer, lowest precedence first."""
    folder = _load_managed_file("config.yaml", _CONFIG_CACHE, _parse_managed_config)
    sources = [str(get_managed_dir())] if folder else []
    label = _NATIVE_POLICY_LABELS.get(_native_policy_platform() or "")
    if label is not None and load_native_policy():
        sources.append(label())
    return sources


def managed_key_source(dotted_key: str) -> Optional[str]:
    """The native-policy label when OS machine policy pins *dotted_key*, else None (the folder)."""
    label = _NATIVE_POLICY_LABELS.get(_native_policy_platform() or "")
    return label() if label is not None and dotted_key in _flatten_keys(load_native_policy()) else None


def managed_config_signature() -> tuple:
    """Cache-key part for the managed config layer, all zeros when there is none: the managed
    folder's config.yaml file version, its last field suffixed with a digest of native policy
    (the Windows registry has no file to stat), so editing either invalidates merged configs."""
    managed_dir = get_managed_dir()
    try:
        sig = file_cache_version(managed_dir / "config.yaml") if managed_dir else (0, 0, 0, 0, "")  # config-reader: ok — managed overlay
    except OSError:
        sig = (0, 0, 0, 0, "")
    native = load_native_policy()
    if not native:
        return sig
    import hashlib
    import json

    digest = hashlib.sha256(json.dumps(native, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return (*sig[:-1], f"{sig[-1]}|native:{digest}")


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
