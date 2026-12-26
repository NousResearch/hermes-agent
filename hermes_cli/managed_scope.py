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
import sys
import threading
import time
from pathlib import Path
from typing import Dict, NamedTuple, Optional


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


def _under_pytest() -> bool:
    """True inside the test suite: ignore the system ``/etc/hermes`` so a real managed scope on a
    dev/CI box can't leak policy into the suite. An explicit ``HERMES_MANAGED_DIR`` still wins."""
    return "PYTEST_CURRENT_TEST" in os.environ


# ── Windows machine policy ───────────────────────────────────────────────────
# An administrator names the managed folder in ``HKLM\SOFTWARE\Policies\NousResearch\Hermes``
# (value ``ManagedDir``, REG_SZ), the location Group Policy ADMX templates and MDM ingestion write.
# Hermes guesses no folder: it trusts the named one only when the key, the folder, every parent
# folder and every entry inside are owned by SYSTEM, Administrators or TrustedInstaller, grant no
# other account a right that could change or replace them, and none is a junction or symlink.

POLICY_KEY = r"SOFTWARE\Policies\NousResearch\Hermes"
POLICY_VALUE = "ManagedDir"
POLICY_SOURCE = rf"HKLM\{POLICY_KEY}\{POLICY_VALUE}"
_TRUSTED_SIDS = frozenset({
    "S-1-5-18",  # SYSTEM
    "S-1-5-32-544",  # BUILTIN\Administrators
    "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464",  # TrustedInstaller
})
_NEVER_IN_A_TOKEN = frozenset({"S-1-3-0", "S-1-3-1"})  # CREATOR OWNER / GROUP: inheritance placeholders
_OWNER_RIGHTS = "S-1-3-4"  # stands for the owner, which is itself checked
_INHERIT_ONLY_ACE = 0x08
_ACCESS_ALLOWED, _ACCESS_DENIED = 0, 1
_DELETE, _WRITE_DAC, _WRITE_OWNER = 0x10000, 0x40000, 0x80000
_GENERIC_ALL, _GENERIC_WRITE = 0x10000000, 0x40000000
_FILE_DELETE_CHILD = 0x40
# Ancestors: renaming/replacing a child, or the folder itself, or rewriting its ACL. Adding NEW
# children is harmless there (the next path component already exists).
ANCESTOR_WRITE = _FILE_DELETE_CHILD | _DELETE | _WRITE_DAC | _WRITE_OWNER | _GENERIC_ALL | _GENERIC_WRITE
# The managed folder, its entries and the registry key: also add/write data (FILE_ADD_FILE =
# FILE_WRITE_DATA = KEY_SET_VALUE = 0x2; FILE_ADD_SUBDIRECTORY = FILE_APPEND_DATA = KEY_CREATE_SUB_KEY = 0x4).
OBJECT_WRITE = ANCESTOR_WRITE | 0x2 | 0x4 | 0x10 | 0x100  # + FILE_WRITE_EA, FILE_WRITE_ATTRIBUTES
# Registry rights use different low bits: 0x10 is KEY_NOTIFY, not a write.
REGISTRY_WRITE = ANCESTOR_WRITE | 0x2 | 0x4
_DRIVE_FIXED = 3
_REG_SZ = 1
_POLICY_TTL = 5.0  # seconds a verdict is reused; permission fixes show up after this


class Ace(NamedTuple):
    type: int
    flags: int
    mask: int
    sid: str


class Security(NamedTuple):
    """Owner SID string, DACL (None = NULL DACL: everyone has full access) and reparse flag."""
    owner: Optional[str]
    aces: Optional[tuple]
    reparse: bool = False


class ManagedPolicy(NamedTuple):
    """A machine policy naming the managed folder. ``path`` is the trusted folder, or None when it
    is missing (no scope, like a missing ``/etc/hermes``) or refused (``problem`` says why)."""
    source: str
    value: str
    path: Optional[Path]
    problem: Optional[str]


def security_problem(sec: Security, write_mask: int, what: str) -> Optional[str]:
    """Why *sec* lets an account other than SYSTEM/Administrators/TrustedInstaller change the object
    (None when it does not). Deny ACEs are ignored, so a deny that cancels an allow still refuses."""
    if sec.reparse:
        return f"{what} is a junction, symlink or other reparse point"
    if sec.owner not in _TRUSTED_SIDS:
        return f"{what} is owned by {sec.owner or 'an unknown account'}, not SYSTEM, Administrators or TrustedInstaller"
    if sec.aces is None:
        return f"{what} has no access list (everyone may change it)"
    for ace in sec.aces:
        if ace.flags & _INHERIT_ONLY_ACE or ace.type == _ACCESS_DENIED:
            continue
        if ace.type != _ACCESS_ALLOWED:
            return f"{what} has an access entry of unsupported type {ace.type}"
        if ace.sid in _TRUSTED_SIDS or ace.sid in _NEVER_IN_A_TOKEN or ace.sid == _OWNER_RIGHTS:
            continue
        if ace.mask & write_mask:
            return f"{what} lets {ace.sid} change it (access mask {ace.mask:#x})"
    return None


def _policy_path_problem(value: str, windows: bool) -> Optional[str]:
    from pathlib import PureWindowsPath

    if not value:
        return "the policy value is empty"
    if windows:
        pure = PureWindowsPath(value)
        if len(pure.drive) != 2 or pure.drive[1] != ":" or pure.root != "\\":
            return f"{value!r} is not an absolute path on a local drive (no relative, UNC or device paths)"
        parts = pure.parts
    else:
        if not Path(value).is_absolute():
            return f"{value!r} is not an absolute path"
        parts = Path(value).parts
    return f"{value!r} contains '..'" if ".." in parts else None


def validate_policy_dir(path: Path, read_security) -> Optional[str]:
    """Why *path* is not a folder only administrators control (None when it is). Reads ACLs only."""
    for ancestor in reversed(path.parents):
        problem = security_problem(read_security(ancestor), ANCESTOR_WRITE, f"parent folder {ancestor}")
        if problem:
            return problem
    pending = [path]
    while pending:
        folder = pending.pop()
        problem = security_problem(read_security(folder), OBJECT_WRITE, f"folder {folder}")
        if problem:
            return problem
        with os.scandir(folder) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry_path)
                    continue
                problem = security_problem(read_security(entry_path), OBJECT_WRITE, f"file {entry_path}")
                if problem:
                    return problem
    return None


def _fixed_drive(root: str) -> bool:
    """Whether a Windows drive root is a fixed local volume, not a mapped or removable one."""
    if sys.platform != "win32":
        return False
    import ctypes

    return ctypes.WinDLL("kernel32").GetDriveTypeW(root) == _DRIVE_FIXED


def _missing_policy_route_problem(path: Path, read_security) -> Optional[str]:
    for ancestor in reversed(path.parents):
        if not os.path.lexists(ancestor):
            break
        problem = security_problem(read_security(ancestor), ANCESTOR_WRITE, f"parent folder {ancestor}")
        if problem:
            return problem
    return None


def _resolve_policy(read_policy, read_security, windows: bool) -> Optional[ManagedPolicy]:
    found = read_policy()
    if found is None:
        return None
    value, reg_type, key_security = found
    text = value.strip() if isinstance(value, str) else ""
    problem = None
    if reg_type != _REG_SZ:
        problem = f"the value must be REG_SZ (type {reg_type} given; REG_EXPAND_SZ would expand per-user variables)"
    problem = problem or security_problem(key_security, REGISTRY_WRITE, f"registry key HKLM\\{POLICY_KEY}")
    problem = problem or _policy_path_problem(text, windows)
    if not problem and windows and not _fixed_drive(text[:3]):
        problem = f"{text!r} is not on a fixed local drive (mapped network and removable drives are refused)"
    path = Path(text) if not problem else None
    if path is not None:
        try:
            if not os.path.lexists(path):
                # Missing means no scope only when no untrusted link or parent controls the route.
                problem = _missing_policy_route_problem(path, read_security)
                if not problem:
                    return ManagedPolicy(POLICY_SOURCE, text, None, None)
            else:
                problem = validate_policy_dir(path, read_security)
        except OSError as exc:
            problem = f"could not read the permissions under {path}: {exc}"
    if problem:
        logger.warning("managed scope: machine policy %s refused: %s — no managed scope is applied, and "
                       "HERMES_MANAGED_DIR is ignored while the policy is set.", POLICY_SOURCE, problem)
        return ManagedPolicy(POLICY_SOURCE, text, None, problem)
    return ManagedPolicy(POLICY_SOURCE, text, path, None)


_POLICY_CACHE: dict = {}
# Whether ``machine_policy`` reads the registry. Only code in this process can turn it off (the test
# suite does, so a real policy on a dev or CI box cannot leak in); no environment variable can.
READ_MACHINE_POLICY = True


def machine_policy() -> Optional[ManagedPolicy]:
    """The Windows machine policy naming the managed folder, or None when there is none (every
    non-Windows host; also when ``READ_MACHINE_POLICY`` is off)."""
    if os_family() != "win32" or not READ_MACHINE_POLICY:
        return None
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _POLICY_CACHE.get("policy")
        if cached is not None and now - cached[0] < _POLICY_TTL:
            return cached[1]
    try:
        policy = _resolve_policy(read_windows_policy, read_windows_security, windows=True)
    except OSError as exc:
        policy = ManagedPolicy(POLICY_SOURCE, "", None, f"cannot inspect machine policy: {exc}")
    with _CACHE_LOCK:
        _POLICY_CACHE["policy"] = (now, policy)
    return policy


def _security_from_descriptor(descriptor, reparse: bool = False) -> Security:
    """Owner + DACL from a self-relative security descriptor buffer (Windows only)."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    advapi.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_wchar_p)]
    advapi.GetSecurityDescriptorOwner.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                                  ctypes.POINTER(wintypes.BOOL)]
    advapi.GetSecurityDescriptorDacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.BOOL),
                                                 ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(wintypes.BOOL)]
    advapi.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]

    def sid_text(psid) -> Optional[str]:
        out = ctypes.c_wchar_p()
        if not psid or not advapi.ConvertSidToStringSidW(psid, ctypes.byref(out)):
            return None
        try:
            return out.value
        finally:
            kernel.LocalFree(out)

    owner, defaulted = ctypes.c_void_p(), wintypes.BOOL()
    if not advapi.GetSecurityDescriptorOwner(descriptor, ctypes.byref(owner), ctypes.byref(defaulted)):
        raise ctypes.WinError(ctypes.get_last_error())
    present, pacl = wintypes.BOOL(), ctypes.c_void_p()
    if not advapi.GetSecurityDescriptorDacl(descriptor, ctypes.byref(present), ctypes.byref(pacl),
                                            ctypes.byref(defaulted)):
        raise ctypes.WinError(ctypes.get_last_error())
    if not present or not pacl.value:
        return Security(sid_text(owner), None, reparse)
    ace_count = ctypes.cast(pacl, ctypes.POINTER(ctypes.c_uint16))[2]  # ACL: rev, sbz1, AclSize, AceCount
    aces = []
    for index in range(ace_count):
        pace = ctypes.c_void_p()
        if not advapi.GetAce(pacl, index, ctypes.byref(pace)):
            raise ctypes.WinError(ctypes.get_last_error())
        address = int(pace.value or 0)
        raw = ctypes.cast(pace, ctypes.POINTER(ctypes.c_uint8))
        ace_type, flags = raw[0], raw[1]
        if ace_type in (_ACCESS_ALLOWED, _ACCESS_DENIED):  # ACE_HEADER(4) + Mask(4) + SID
            mask = ctypes.cast(address + 4, ctypes.POINTER(ctypes.c_uint32))[0]
            aces.append(Ace(ace_type, flags, mask, sid_text(address + 8) or "?"))
        else:
            aces.append(Ace(ace_type, flags, 0, "?"))
    return Security(sid_text(owner), tuple(aces), reparse)


def read_windows_security(path: Path) -> Security:
    """Owner and DACL of *path* itself (a reparse point is reported, never followed). Read-only."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    from ctypes import wintypes

    from hermes_dir_acl import is_reparse_point

    if is_reparse_point(path):
        return Security(None, (), reparse=True)
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi.GetFileSecurityW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD)]
    wanted = 0x1 | 0x4  # OWNER_ | DACL_SECURITY_INFORMATION
    needed = wintypes.DWORD()
    advapi.GetFileSecurityW(str(path), wanted, None, 0, ctypes.byref(needed))
    buffer = ctypes.create_string_buffer(max(needed.value, 1))
    if not advapi.GetFileSecurityW(str(path), wanted, buffer, needed, ctypes.byref(needed)):
        raise ctypes.WinError(ctypes.get_last_error())
    return _security_from_descriptor(buffer)


def read_windows_policy():
    """``(value, reg_type, key Security)`` of the HKLM policy value, or None when it is not set."""
    if sys.platform != "win32":
        raise OSError("Windows only")
    import ctypes
    import winreg
    from ctypes import wintypes

    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, POLICY_KEY, 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY)
    except FileNotFoundError:
        return None
    with key:
        try:
            value, reg_type = winreg.QueryValueEx(key, POLICY_VALUE)
        except FileNotFoundError:
            return None
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        advapi.RegGetKeySecurity.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                             ctypes.POINTER(wintypes.DWORD)]
        size = wintypes.DWORD(0)
        advapi.RegGetKeySecurity(key.handle, 0x1 | 0x4, None, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(max(size.value, 1))
        status = advapi.RegGetKeySecurity(key.handle, 0x1 | 0x4, buffer, ctypes.byref(size))
        if status:
            raise ctypes.WinError(status)
        return value, reg_type, _security_from_descriptor(buffer)


def get_managed_dir() -> Optional[Path]:
    """Resolve the managed-scope directory, or None when no scope is present.

    Priority: a Windows machine policy (``machine_policy``: an HKLM ``Policies`` value only an
    administrator can set, naming a folder only administrators can change; when it is set, the
    per-user-settable ``$HERMES_MANAGED_DIR`` is never consulted, and a refused folder means no
    scope), then ``$HERMES_MANAGED_DIR`` (IT-only bootstrap override; never persisted to any .env;
    honored only when non-empty AND the directory exists), then ``/etc/hermes`` when it exists
    (``default_managed_dir``: none on Windows). A missing directory resolves to None — the common
    case, so it must be cheap + side-effect-free.
    """
    policy = machine_policy()
    if policy is not None:
        return policy.path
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
    which must not read as "no managed scope". A machine policy whose folder was refused fails the
    strict load too: the administrator asked for a policy that is not being applied."""
    policy = machine_policy()
    if policy is not None:
        if policy.problem:
            raise PermissionError(f"managed scope machine policy refused: {policy.problem}")
        return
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
        _POLICY_CACHE.clear()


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
    """Parsed managed config.yaml, or {} when absent/malformed (fail-open). Always {} under a config
    backend that takes config and locks from elsewhere (remote mode, D18; boot warns about the file).
    *strict* raises on an unreadable or malformed file instead of returning {}."""
    from hermes_cli.config_backend import get_config_backend

    if not get_config_backend().honors_managed_config():
        return {}
    return _load_managed_file("config.yaml", _CONFIG_CACHE, _parse_managed_config, strict=strict)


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
