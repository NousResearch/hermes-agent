"""Shared file safety rules used by both tools and ACP shims.

Every guard here is defense-in-depth, NOT a security boundary: the terminal
tool runs as the same OS user and can read/write anything. The value is a
clear denial for models that respect tool errors plus a visible audit trail.
"""

from __future__ import annotations

import ipaddress
import os
import posixpath
import re
import socket
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Optional

from hermes_cli.home_data_layout import (
    CREDENTIAL_STORE_DIRS, HERMES_PROTECTED_SUBPATHS, HOME_ENV_FILES, PROXY_TOKEN_FILE, SECRET_CACHE_STORES)
from hermes_platform.host.facts import os_family


# The google-workspace skill's OAuth stores at the HERMES_HOME root: the live refresh token,
# the OAuth client secret and the in-flight PKCE exchange state. Only the skill's own scripts touch
# them (direct file I/O, never through these guards); terminal_backends.credential_files still mounts the two
# the skill declares in required_credential_files.
GOOGLE_WORKSPACE_CREDENTIAL_FILES = ("google_token.json", "google_client_secret.json", "google_oauth_pending.json")


# Shell startup files are execution-bearing user configuration. Keep this
# inventory shared with the terminal approval detector so file writes and
# shell commands cannot silently drift into different allowlists.
SHELL_RC_RELATIVE_PATHS: tuple[str, ...] = (
    ".bashrc",
    ".bash_aliases",
    ".profile",
    ".bash_profile",
    ".bash_login",
    ".zshenv",
    ".zshrc",
    ".zprofile",
    ".zlogin",
    ".zlogout",
    ".config/fish/config.fish",
)
SHELL_RC_ZSH_FILENAMES: tuple[str, ...] = (
    ".zshenv",
    ".zshrc",
    ".zprofile",
    ".zlogin",
    ".zlogout",
)


def _resolve_configured_path(value: str, home: str) -> str:
    """Resolve a path-valued shell environment variable against ``home``."""
    from agent.secret_scope import serves_routed_profile
    expanded = value if serves_routed_profile() else os.path.expandvars(value)
    if expanded == "~" or expanded.startswith("~/"):
        expanded = home + expanded[1:]
    if not os.path.isabs(expanded):
        expanded = os.path.join(home, expanded)
    return os.path.realpath(expanded)


def build_shell_rc_approval_paths(home: str) -> set[str]:
    """Return default and environment-relocated shell startup file paths."""
    paths = {
        os.path.realpath(os.path.join(home, relative))
        for relative in SHELL_RC_RELATIVE_PATHS
    }

    from agent.secret_scope import current_secret_scope, serves_routed_profile
    environment = (current_secret_scope() or {}) if serves_routed_profile() else os.environ
    zdotdir = environment.get("ZDOTDIR")
    if zdotdir:
        zsh_dir = _resolve_configured_path(zdotdir, home)
        paths.update(
            os.path.join(zsh_dir, filename)
            for filename in SHELL_RC_ZSH_FILENAMES
        )

    xdg_config_home = environment.get("XDG_CONFIG_HOME")
    if xdg_config_home:
        paths.add(
            os.path.join(
                _resolve_configured_path(xdg_config_home, home),
                "fish",
                "config.fish",
            )
        )

    for variable in ("BASH_ENV", "ENV"):
        configured = environment.get(variable)
        if configured:
            paths.add(_resolve_configured_path(configured, home))

    return {os.path.realpath(path) for path in paths}


def _constants_path(getter_name: str) -> Path:
    """Call ``hermes_constants.<getter_name>()`` (local import avoids cycles); ``~/.hermes`` on any failure."""
    try:
        import hermes_constants

        return getattr(hermes_constants, getter_name)()
    except Exception:
        return Path(os.path.expanduser("~/.hermes"))


def _hermes_home_path() -> Path:
    """Active HERMES_HOME (profile-aware). Tests monkeypatch this name."""
    return _constants_path("get_hermes_home")


def _hermes_root_path() -> Path:
    """Hermes root dir (parent of any profile, never per-profile)."""
    return _constants_path("get_default_hermes_root")


def _hermes_dirs() -> list[Path]:
    """Resolved active HERMES_HOME and global root, deduplicated.

    Both are checked so credential stores at <root>/... stay guarded when
    running under a profile (HERMES_HOME = <root>/profiles/<name>).
    """
    return list(dict.fromkeys(_resolve_each((_hermes_home_path(), _hermes_root_path()))))


def _profile_homes() -> list[Path]:
    """Resolved ``<root>/profiles/<name>`` homes, active or not."""
    with suppress(OSError):
        return _resolve_each(p for p in (_hermes_root_path() / "profiles").iterdir() if p.is_dir())
    return []


def _credential_store_dirs() -> list[Path]:
    """``_hermes_dirs()`` plus every named profile home. A sibling profile's auth.json,
    .env or mcp-tokens/ is as much a credential store as the active one's, but the agent
    has no business reading or rewriting it from this profile (#37617, #46411)."""
    return list(dict.fromkeys([*_hermes_dirs(), *_profile_homes()]))


def _resolve_each(paths) -> list[Path]:
    """``p.resolve()`` for each path, skipping ones that fail to resolve."""
    out: list[Path] = []
    for p in paths:
        with suppress(Exception):
            out.append(p.resolve())
    return out


def deny_key(path: str | Path) -> str:
    """``path`` as text for credential-DENY comparisons: casefolded on macOS and Windows, whose
    default filesystems open ``~/.ssh`` for ``~/.SSH`` while realpath/resolve keep the typed case;
    exact on Linux, where the two are different files. Never for allowlist containment (safe roots,
    cache roots): folding there would widen what is allowed."""
    text = os.fspath(path)
    return text.casefold() if os_family() in ("darwin", "win32") else text


def deny_path_under(resolved: str | Path, base: str | Path) -> bool:
    """``_is_under`` for deny lists: ``resolved`` equals ``base`` or lies below it, compared by ``deny_key``."""
    target, root = deny_key(resolved), deny_key(base)
    return target == root or target.startswith(root.rstrip(os.sep) + os.sep)


def stores_near(stores: tuple[set[str], list[str], list[str]], base: str) -> tuple[set[str], list[str], list[str]]:
    """*stores* without the directories that can match no direct child of *base* (a resolved directory):
    a child is in or under a store only when *base* is, or when the store itself lies below *base*. For
    an entry whose realpath is ``base/name`` only; a link's can be anywhere and needs all of *stores*."""
    def related(store: str, folded_base: str) -> bool:
        return (folded_base == store or folded_base.startswith(store.rstrip(os.sep) + os.sep)
                or store.startswith(folded_base.rstrip(os.sep) + os.sep))

    files, dirs, anchored = stores
    base_key, base_folded = deny_key(base), base.casefold()
    return (files, [d for d in dirs if related(deny_key(d), base_key)],
            [store for store in anchored if related(store, base_folded)])


_PSEUDO_FILESYSTEM_WRITE_ROOTS = ("/dev", "/proc", "/sys")
# Ordinary tmpfs scratch under /dev that programs legitimately write files into.
_DEV_SCRATCH_ROOT = "/dev/shm"


def is_pseudo_filesystem_write_path(path: str) -> bool:
    """True for a /dev, /proc or /sys mutation target (no filesystem I/O)."""
    raw = str(path)
    if not raw.startswith("/"):
        return False
    normalized = "/" + posixpath.normpath(raw).lstrip("/")
    # The exemption compares exactly: deny_key folds case, which may widen a deny list, never an exemption.
    if normalized == _DEV_SCRATCH_ROOT or normalized.startswith(_DEV_SCRATCH_ROOT + "/"):
        return False
    key = deny_key(normalized)
    return any(key == deny_key(root) or key.startswith(deny_key(root) + "/") for root in _PSEUDO_FILESYSTEM_WRITE_ROOTS)


def _is_under(resolved: str | Path, base: str | Path) -> bool:
    """True when ``resolved`` equals ``base`` or lies below it (stdlib-only for python -S bootstrap)."""
    try:
        path_str, root_str = os.fspath(resolved), os.fspath(base)
        if not path_str or not root_str:
            return False
        target = Path(os.path.normpath(path_str))
        root = Path(os.path.normpath(root_str))
        return ".." not in target.relative_to(root).parts
    except (OSError, RuntimeError, TypeError, ValueError):
        return False


def _resolve_target(path: str) -> Optional[Path]:
    """``Path(expanduser(path)).resolve()``, or None when resolution fails (a hosted agent's path:
    its lexical form, see ``sandbox_lexical_path``)."""
    from terminal_backends.hosted_scope import sandbox_lexical_path
    path = local_drive_spelling(path)
    if (lexical := sandbox_lexical_path(path)) is not None:
        return Path(lexical)
    with suppress(OSError, RuntimeError):
        return Path(os.path.expanduser(str(path))).resolve()
    return None


def _guard_homes(path: str = "") -> set[str]:
    """Every home the write guards must cover. Process ``~`` alone is wrong whenever the
    process HOME is not the OS user's real home — ``TERMINAL_HOME_MODE=profile``,
    containers, and spawned workers pin ``HOME`` to ``{HERMES_HOME}/home``, which leaves
    the real home's credential paths unguarded against absolute-path writes while file
    tools happily write there (and ``_expand_tilde`` may route ``~`` to yet another
    home). Deny/approval lists are built over the union: process home, real home,
    subprocess home, and the profile home. A ``~name/...`` input resolves to a named
    account's home, which joins the set so ``~root/.ssh/authorized_keys`` stays denied."""
    homes = {os.path.expanduser("~")}
    with suppress(Exception):
        from hermes_constants import get_real_home, get_subprocess_home, _profile_home_path

        for candidate in (get_real_home(), get_subprocess_home(), _profile_home_path()):
            if candidate:
                homes.add(str(candidate))
    raw = str(path)
    if len(raw) > 1 and raw.startswith("~") and raw[1] not in "/\\":
        name = raw[1:].split("/", 1)[0].split("\\", 1)[0]
        expanded = os.path.expanduser(f"~{name}")
        if not expanded.startswith("~"):
            homes.add(expanded)
    return {os.path.realpath(h) for h in homes}


def _homes_and_resolved(path: str) -> tuple[set[str], str]:
    """``(guard homes, realpath(expanduser(path)))`` — the write-guard coordinate pair (a hosted
    agent's path: its lexical form, see ``sandbox_lexical_path``)."""
    from terminal_backends.hosted_scope import sandbox_lexical_path
    lexical = sandbox_lexical_path(path)
    return _guard_homes(path), lexical if lexical is not None else os.path.realpath(os.path.expanduser(str(path)))


# ---------------------------------------------------------------------------
# Windows NT-namespace path guard
#
# Pre-approval file accesses reject Windows NT-namespace (``\??\``) paths so
# the remaining unguarded path touches cannot be turned into an NTLM
# credential leak.
#
# The vector: on Windows, merely *resolving or touching* a path such as
# ``\\??\\UNC\\attacker.example\\share\\x`` (or the ``\\\\?\\UNC\\`` /
# ``GLOBALROOT`` re-entry forms) makes the OS initiate SMB authentication to
# the remote host, leaking the user's NTLM hash — even when the read itself
# fails or would later be denied. NT object-namespace paths also bypass
# normal Win32 path normalization, which lets them dodge deny-prefix checks
# built on ``realpath()`` string comparison. A model tricked by injected
# content into "reading" such a path leaks credentials before any denylist
# built on resolved paths can fire.
#
# Consequently this check MUST run on the *raw* path string before any
# ``Path.resolve()`` / ``os.path.realpath()`` call, and it does — it is the
# first check in both :func:`get_read_block_error` and the write-denial
# classifier.
#
# Scope (deliberately narrow to avoid false positives):
#   * ``\\??\\...``            — NT object-namespace paths. Never legitimate
#                                tool input on any platform.
#   * ``\\\\.\\...``           — Win32 device namespace (``\\\\.\\pipe\\``,
#                                ``\\\\.\\PhysicalDrive0``, ...). Not a file
#                                read/write target for agent tools.
#   * ``\\\\?\\UNC\\...``      — extended-length UNC form (remote host).
#   * ``\\\\?\\GLOBALROOT...`` — re-entry into the NT namespace.
#
# Plain drive-letter extended-length paths (``\\\\?\\C:\\...``) stay ALLOWED:
# they are a routine local form (see hermes_cli/windows_ssh_runtime.py) and
# carry no remote-auth trigger. Plain UNC shares (``\\\\server\\share``) are
# also unchanged here — blocking ordinary UNC reads is a policy question,
# not part of this namespace-bypass guard.
#
# The guard runs on every platform: these prefixes are never legitimate
# inputs on POSIX either, and path strings can be relayed toward Windows
# hosts (remote terminal backends, desktop bridges).
# ---------------------------------------------------------------------------

def is_nt_namespace_path(path: str) -> bool:
    """Return True if ``path`` is a Windows NT-/device-namespace path.

    Checks the raw string only — never resolves the path (resolving is the
    credential-leak trigger this guard exists to prevent).
    """
    s = str(path).replace("/", "\\")
    if s.startswith("\\??\\"):
        return True
    if s.startswith("\\\\.\\"):
        return True
    if s.startswith("\\\\?\\"):
        rest = s[4:]
        upper = rest.upper()
        if upper.startswith("UNC\\") or upper.startswith("GLOBALROOT\\"):
            return True
    return False


# Other spellings of a LOCAL path that Windows opens like the plain one: the
# extended-length drive form ``\\?\C:\...`` (allowed above) and the
# administrative share of the local machine (``\\localhost\C$\...``,
# ``\\127.0.0.1\C$\...``, ``\\<this computer>\C$\...``). The name-based denies
# below compare resolved strings, which keep these prefixes, so each guard
# rewrites them to the drive spelling first (#154282).
_ADMIN_SHARE = re.compile(r"^\\\\(?P<host>[^\\]+)\\(?P<drive>[A-Za-z])\$(?P<rest>\\.*)?$")
_LOOPBACK_SHARE_HOSTS = frozenset({"localhost", "[::1]", "0--1.ipv6-literal.net"})


@lru_cache(maxsize=1)
def _this_computer_name() -> str:
    with suppress(OSError):
        return socket.gethostname().split(".", 1)[0].lower()
    return ""


def _is_loopback_share_host(host: str) -> bool:
    host = host.rstrip(".").lower()
    if host in _LOOPBACK_SHARE_HOSTS:
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(host).is_loopback
    return bool(host) and host.split(".", 1)[0] == _this_computer_name()


def local_drive_spelling(path: str) -> str:
    """On Windows, the plain ``C:\\...`` spelling of ``path`` when it names a local file through
    ``\\\\?\\C:\\...`` or a loopback administrative share; otherwise (and off Windows) ``path``."""
    if os.name != "nt":
        return path
    s = str(path).replace("/", "\\")
    if s.startswith("\\\\?\\") and len(s) >= 6 and s[5] == ":" and s[4].isalpha():
        return s[4:]
    share = _ADMIN_SHARE.match(s)
    if share and _is_loopback_share_host(share["host"]):
        return f"{share['drive']}:{share['rest'] or os.sep}"
    return path


def get_nt_namespace_error(path: str, *, verb: str = "Access") -> Optional[str]:
    """Return an error message when ``path`` uses the NT/device namespace."""
    if not is_nt_namespace_path(path):
        return None
    return (
        f"{verb} denied: '{path}' uses a Windows NT/device namespace prefix "
        "(\\??\\, \\\\.\\, \\\\?\\UNC\\, or GLOBALROOT). These paths bypass "
        "normal path normalization and can trigger outbound SMB "
        "authentication (NTLM credential leak) merely by being resolved. "
        "Use a normal absolute path instead."
    )


def build_write_denied_paths(home: str) -> set[str]:
    """Return exact sensitive paths that must never be written."""
    # ``~/.ssh/config`` is deliberately NOT hard-denied: no key bytes, and editing
    # it is routine. It can carry ProxyCommand / Match exec, so it goes through the
    # approval gate instead (_approval_paths_by_key).
    home_files = (
        (".ssh", "authorized_keys"), (".ssh", "id_rsa"), (".ssh", "id_ed25519"),
        *((name,) for name in HOME_CREDENTIAL_FILES),
    )
    # Secret material under HERMES_HOME, on the active profile, every sibling profile
    # and the global root: overwriting the root .env leaks credentials across every profile that
    # inherits it, and the root Anthropic PKCE store is still read by default /
    # non-profile sessions when a profile is active. google_oauth.json is an OAuth
    # token store; SECRET_CACHE_STORES hold secret values and the Photon sidecar token.
    #
    # auth.json, auth.lock, config.yaml and webhook_subscriptions.json are
    # deliberately NOT here: #45947 freed those control files on purpose
    # ("true containment belongs in Docker/remote backends and OS permissions,
    # not an expanding hardcoded denylist"). They stay read-denied, not write-denied.
    hermes_files = (
        *HOME_ENV_FILES, ".anthropic_oauth.json",
        os.path.join("auth", "google_oauth.json"), *GOOGLE_WORKSPACE_CREDENTIAL_FILES,
        *SECRET_CACHE_STORES, PROXY_TOKEN_FILE,
    )
    paths = [
        *(os.path.join(home, *f) for f in home_files),
        *(str(base / f) for base in _credential_store_dirs() for f in hermes_files),
        "/etc/sudoers", "/etc/passwd", "/etc/shadow",
    ]
    return {os.path.realpath(p) for p in paths}


# Home-root single-file credential stores. Also hidden by the dashboard Files API (hermes_cli.web_routers.files);
# agent/redact.py treats a read of one as secret-bearing output. ``_netrc`` is the name curl and git use on Windows.
HOME_CREDENTIAL_FILES = (".netrc", "_netrc", ".pgpass", ".npmrc", ".pypirc", ".git-credentials")

# Home-relative credential directories (POSIX paths). Also dropped from profile exports (hermes_cli.profiles)
# and hidden by the dashboard Files API.
HOME_CREDENTIAL_DIRS = (".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".codex", ".config/gh", ".config/gcloud")


# Basename globs (matched case-folded) that name credential material wherever it sits. Outbound uploads
# refuse or skip them under every root, including operator-allowed ones (agent.outbound_files).
CREDENTIAL_NAME_GLOBS = (
    ".env*", ".envrc", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*",
    "*_history", *HOME_CREDENTIAL_FILES)


def is_credential_name(name: str) -> bool:
    """True when basename ``name`` matches ``CREDENTIAL_NAME_GLOBS`` (case-folded, like ``is_project_env_basename``)."""
    import fnmatch
    folded = name.casefold()
    return any(fnmatch.fnmatchcase(folded, glob) for glob in CREDENTIAL_NAME_GLOBS)


def credential_locations() -> tuple[frozenset[str], tuple[str, ...]]:
    """``(files, dirs)`` as ``deny_key`` text: every resolved home credential store plus the Hermes credential
    files and directories of every Hermes home, for callers that vet many paths against one snapshot."""
    files, dirs = resolved_home_credential_stores()
    for home in _credential_store_dirs():
        files.update(os.path.realpath(home / name) for name in _CREDENTIAL_FILE_NAMES)
        dirs.extend(os.path.realpath(home / entry[0]) for entry in _READ_DENIED_DIRS)
    return frozenset(map(deny_key, files)), tuple(map(deny_key, dirs))


def is_broad_root(resolved: str) -> bool:
    """True for ``/`` (or a drive root) and every guard home: never a sensible tree to send anywhere."""
    return os.path.dirname(resolved) == resolved or resolved in _guard_homes()


def hermes_credential_homes() -> list[Path]:
    """Every resolved Hermes home the credential guards cover (the active home, the root, each profile home),
    for a caller that anchors a Hermes-only store name to them instead of matching it anywhere."""
    return _credential_store_dirs()


def resolved_home_credential_stores() -> tuple[set[str], list[str]]:
    """``(files, dirs)``: the home credential stores (HOME_CREDENTIAL_FILES / _DIRS) of every guard
    home, realpath'd, so a caller can refuse a path whose resolved form lands in one even when a
    symlink gave the store an innocuous name (``~/.ssh -> ~/keys``)."""
    files: set[str] = set()
    dirs: list[str] = []
    for home in _guard_homes():
        files.update(os.path.realpath(os.path.join(home, name)) for name in HOME_CREDENTIAL_FILES)
        dirs.extend(os.path.realpath(os.path.join(home, *d.split("/"))) for d in HOME_CREDENTIAL_DIRS)
    return files, dirs


def build_write_denied_prefixes(home: str) -> list[str]:
    """Return sensitive directory prefixes that must never be written."""
    paths = [
        *(os.path.join(home, *d.split("/")) for d in HOME_CREDENTIAL_DIRS),
        "/etc/sudoers.d", "/etc/systemd",
    ]
    return [os.path.realpath(p) + os.sep for p in paths]


def get_safe_write_roots() -> set[str]:
    """Resolved HERMES_WRITE_SAFE_ROOT paths (``os.pathsep``-separated list)."""
    roots: set[str] = set()
    for path in filter(None, os.getenv("HERMES_WRITE_SAFE_ROOT", "").split(os.pathsep)):
        with suppress(OSError, ValueError):
            roots.add(os.path.realpath(os.path.expanduser(path)))
    return roots


# Login shell startup files: approval-gated for the file tools and, via
# approval.detection.patterns._SHELL_RC_FILES, for terminal writes. One inventory so the two
# gates cannot drift apart (#85321).
SHELL_RC_FILES = SHELL_RC_RELATIVE_PATHS


def _approval_paths_by_key(home: str) -> dict[str, str]:
    """Paths that need human APPROVAL to write but are not hard-denied credentials -> the approval key.

    ``~/.ssh/config`` holds no key bytes but can carry ``ProxyCommand`` / ``Match exec``; shell rc
    files run at login. Interactive file tools prompt; callers without a human channel fail closed.
    Each class has its own key so an approve-always answer for ``~/.ssh/config`` never authorizes
    ``~/.bashrc`` (or vice versa)."""
    paths = {os.path.realpath(os.path.join(home, ".ssh", "config")): "ssh_config_write"}
    paths.update({path: "shell_rc_write" for path in build_shell_rc_approval_paths(home)})
    return paths


def _classify_write_denial(path: str, *, entry: bool = False) -> Optional[str]:
    """Return a credential, safe-root, device, or NT-namespace denial, else None.

    ``entry=True`` is for ops that unlink/rename the directory entry itself (a
    symlink, not its target): the entry — parent realpath'd, final component
    kept — is vetted as well as the target it resolves to."""
    # NT/device-namespace check runs on the RAW string, before realpath():
    # resolving such a path is itself the NTLM-leak trigger, and namespace
    # prefixes defeat string-prefix denylist comparison after normalization.
    if is_nt_namespace_path(path):
        return "nt_namespace"
    path = local_drive_spelling(path)
    if is_pseudo_filesystem_write_path(os.path.expanduser(path)):
        return "device"
    homes, resolved = _homes_and_resolved(path)

    # The runtime's own interpreter/venv is never agent-writable (an overwrite
    # bricks the next start exactly like a delete, #58748) — and this must fire
    # BEFORE the approval-gated allow so ~/.ssh-style gating cannot re-open it.
    from agent.runtime_self_protection import is_protected_path, split_entry

    if is_protected_path(path) or (entry and is_protected_path(path, follow=False)):
        return "credential"
    denial = _classify_resolved_write_denial(homes, resolved)
    if denial or not entry:
        return denial
    parent, leaf = split_entry(os.path.expanduser(str(path)))
    from terminal_backends.hosted_scope import sandbox_lexical_path
    lexical_parent = sandbox_lexical_path(parent or ".")
    entry_path = os.path.join(lexical_parent if lexical_parent is not None else os.path.realpath(parent or "."), leaf)
    return _classify_resolved_write_denial(homes, entry_path)


def _classify_resolved_write_denial(homes: set[str], resolved: str) -> Optional[str]:
    """Credential / protected-subpath / safe-root verdict for an already-resolved path."""
    if is_pseudo_filesystem_write_path(resolved):
        return "device"
    # Only ``~/.ssh/config`` skips the credential deny (so the ``.ssh/`` prefix doesn't swallow it)
    # and reaches the approval prompt. Shell rc files need no exemption, and granting one would let
    # ``~/.bashrc`` -> ``~/.ssh/authorized_keys`` turn the credential deny into a shell_rc_write
    # prompt. The protected-subpath and HERMES_WRITE_SAFE_ROOT checks below still apply.
    key = deny_key(resolved)
    ssh_configs = {deny_key(os.path.realpath(os.path.join(home, ".ssh", "config"))) for home in homes}
    if key not in ssh_configs and any(
        key in map(deny_key, build_write_denied_paths(home))
        or any(key.startswith(deny_key(prefix)) for prefix in build_write_denied_prefixes(home))
        for home in homes
    ):
        return "credential"

    for base in _credential_store_dirs():
        for sub in HERMES_PROTECTED_SUBPATHS:
            with suppress(Exception):
                if deny_path_under(resolved, os.path.realpath(os.path.join(str(base), *sub.split("/")))):
                    return "credential"

    safe_roots = get_safe_write_roots()
    if safe_roots and not any(_is_under(resolved, root) for root in safe_roots):
        return "safe_root"

    return None


def is_write_denied(path: str) -> bool:
    """Return True if path is blocked by the write denylist or safe root."""
    return _classify_write_denial(path) is not None


def get_write_denied_error(path: str, *, verb: str = "Write", entry: bool = False) -> Optional[str]:
    """Return a user/model-facing error when writes to ``path`` are blocked
    (``entry``: see :func:`_classify_write_denial`)."""
    denial = _classify_write_denial(path, entry=entry)
    if denial == "safe_root":
        roots_display = os.pathsep.join(sorted(get_safe_write_roots()))
        return (
            f"{verb} denied: '{path}' is outside HERMES_WRITE_SAFE_ROOT "
            f"({roots_display}). Unset the variable or add this path's directory prefix."
        )
    if denial == "nt_namespace":
        return get_nt_namespace_error(path, verb=verb)
    if denial == "device":
        return f"{verb} denied: '{path}' is a device or kernel pseudo-filesystem path."
    return f"{verb} denied: '{path}' is a protected system/credential file." if denial else None


def is_write_approval_required(path: str) -> bool:
    """Return True if ``path`` is an approval-gated write target.

    These paths (``~/.ssh/config`` and login shell rc files) are not
    credentials and are not hard-denied, but a write to them must be
    confirmed by a human because they can influence process execution
    (SSH ``ProxyCommand``, or commands in ``~/.bashrc``). Callers with
    an interactive/gateway channel should prompt; callers without one
    should treat this as a block (fail closed).
    """
    return write_approval_key(path) is not None


def write_approval_key(path: str) -> Optional[str]:
    """Approval key gating a write to ``path`` (``ssh_config_write`` / ``shell_rc_write``), or None."""
    homes, resolved = _homes_and_resolved(local_drive_spelling(path))
    key = deny_key(resolved)
    return next((k for home in homes for p, k in _approval_paths_by_key(home).items() if deny_key(p) == key), None)


def is_shell_rc_path(path: str) -> bool:
    """Return True if ``path`` is a login shell startup file.

    The approval-gated set is the union of ``~/.ssh/config`` and the shell
    startup inventory from ``build_shell_rc_approval_paths``. The two
    classes carry different execution risks (SSH ``ProxyCommand`` /
    ``Match exec`` versus login-time sourcing) and callers gate them with
    independent approval keys so a session approval given for one class
    cannot silently authorize the other. This predicate lets the caller
    select the right key across the same guarded homes as the write predicate.
    """
    homes, resolved = _homes_and_resolved(local_drive_spelling(path))
    return any(resolved in build_shell_rc_approval_paths(home) for home in homes)


# Secret-bearing project-local env file basenames, blocked anywhere on disk.
_BLOCKED_PROJECT_ENV_BASENAMES: set[str] = {
    ".env", ".env.local", ".env.development", ".env.production", ".env.test", ".env.staging", ".envrc",
}

_DID_SUFFIX = (
    " (Defense-in-depth — not a security boundary; the terminal tool can still bypass.)"
)

# Exact-file credential stores under HERMES_HOME / <root>. The agent never
# needs these directly — provider tools consume them through internal channels.
_CREDENTIAL_FILE_NAMES = (
    "auth.json", "auth.json.corrupt", "auth.lock", ".anthropic_oauth.json", *HOME_ENV_FILES,
    "webhook_subscriptions.json",
    os.path.join("auth", "google_oauth.json"), *SECRET_CACHE_STORES, PROXY_TOKEN_FILE,
    *GOOGLE_WORKSPACE_CREDENTIAL_FILES,
)

# Directory-prefix read denies under HERMES_HOME / <root>: (subdir, message for
# the directory itself, message for a file inside). browser-profile/ is a copy
# of the user's Cookies / Login Data — the same credential class as auth.json.
_READ_DENIED_DIRS = (
    ("mcp-tokens",
     "is the Hermes MCP token directory and cannot be read directly.",
     "is a Hermes MCP token file and cannot be read directly."),
    ("browser-profile",
     "is the Hermes real-profile browser snapshot directory (copied cookies/logins) and cannot be read directly.",
     "is inside the Hermes real-profile browser snapshot (copied cookies/logins) and cannot be read directly."),
    # vault.key + vault.json.enc sit side by side; key + ciphertext = plaintext, so the whole dir is one credential.
    ("vault",
     "is the Hermes credential vault directory and cannot be read directly (secrets are filled server-side by browser_vault).",
     "is inside the Hermes credential vault (encrypted secrets + local key) and cannot be read directly (browser_vault resolves them server-side)."),
    # session-token is the Webapp's browser credential (a bare token no redaction pattern masks); the
    # rest are its grants to native apps and its Web Access registration.
    ("webapp",
     "is the Hermes Webapp sign-in directory and cannot be read directly.",
     "is a Hermes Webapp sign-in file (the browser credential or its sign-in records) and cannot be read directly."),
)
# The other credential trees (pairing, messaging-platform sessions) get a generic message.
_READ_DENIED_DIRS += tuple(
    (store, "is a Hermes credential store directory and cannot be read directly.",
     "is inside a Hermes credential store and cannot be read directly.")
    for store in CREDENTIAL_STORE_DIRS if store not in {entry[0] for entry in _READ_DENIED_DIRS})


# Device/fd paths whose reads hang the process. Checked by path only — no I/O.
_BLOCKED_DEVICE_PATHS = frozenset({
    "/dev/zero", "/dev/random", "/dev/urandom", "/dev/full",     # never reach EOF
    "/dev/stdin", "/dev/tty", "/dev/console",                    # block on input
    "/dev/stdout", "/dev/stderr",                                # nonsensical to read
    "/dev/fd/0", "/dev/fd/1", "/dev/fd/2",                       # fd aliases
})
# /proc/<pid>/... (and /proc/<pid>/task/<tid>/...) files that leak secrets,
# argv, memory layout (ASLR oracle: maps family, auxv, pagemap) or raw memory.
_BLOCKED_PROC_SUFFIXES = (
    "/fd/0", "/fd/1", "/fd/2",  # stdio aliases
    "/environ", "/cmdline", "/maps", "/smaps", "/smaps_rollup", "/numa_maps",
    "/mem", "/auxv", "/pagemap")


def is_blocked_device_path(path: str) -> bool:
    """True for a concrete device/fd/proc path that can hang reads or leak process state.

    Path-only (no I/O, no ``~`` expansion): callers pass an expanded path. POSIX spellings only, so
    after ``normpath`` a Windows path never matches."""
    normalized = os.path.normpath(path)
    if normalized in _BLOCKED_DEVICE_PATHS:
        return True
    return normalized.startswith("/proc/") and normalized.endswith(_BLOCKED_PROC_SUFFIXES)


def is_project_env_basename(name: str) -> bool:
    """True if ``name`` is a secret-bearing project env filename.

    Shared by the read guard (:func:`get_read_block_error`, which blocks reading
    these anywhere on disk) and the media-delivery denylist
    (``gateway/platforms/base.validate_media_delivery_path``) so the delivery /
    exfil side can't drift from the read side. Case-insensitive basename match, by full Unicode case folding:
    ``.lower()`` keeps ``ſ``, which APFS folds to ``s``, so ``.env.ſtaging`` opens ``.env.staging``.
    """
    return name.casefold() in _BLOCKED_PROJECT_ENV_BASENAMES


def get_read_block_error(path: str) -> Optional[str]:
    """Return an error message when a read targets a denied Hermes path.

    Blocked: device/fd/proc files that hang reads or leak process state (``/dev/zero``,
    ``/proc/<pid>/environ``; the literal path and the one it resolves to), internal skill-hub
    caches (prompt-injection carriers), credential stores under HERMES_HOME, every profile home and
    the global root (exact files, plus anything under ``mcp-tokens/``, ``browser-profile/``,
    ``vault/`` and ``webapp/``), and project-local ``.env`` files anywhere on disk (``.env.example`` is the documented-shape substitute).

    Callers that resolve relative paths against a non-process cwd (e.g.
    ``TERMINAL_CWD``) MUST pass an absolute path: ``resolve()`` here anchors at
    the process cwd, so a relative ``"auth.json"`` would miss the denylist.
    """
    # NT/device-namespace check runs on the RAW string, before resolve():
    # on Windows, resolving \??\UNC\host\share (or \\?\UNC\, GLOBALROOT)
    # already triggers outbound SMB auth — the NTLM leak happens before any
    # resolved-path denylist could fire. Namespace prefixes also bypass
    # normal path normalization, defeating prefix-comparison denylists.
    nt_error = get_nt_namespace_error(path, verb="Read")
    if nt_error:
        return nt_error
    from terminal_backends.hosted_scope import sandbox_lexical_path
    local = local_drive_spelling(path)
    lexical = sandbox_lexical_path(local)
    resolved = Path(lexical) if lexical is not None else Path(local).expanduser().resolve()
    hermes_dirs = _credential_store_dirs()
    reason = None
    if is_blocked_device_path(os.path.expanduser(local)) or is_blocked_device_path(str(resolved)):
        reason = (
            "is a device or process file: reading it can hang or leak process state "
            "(environment, command line, memory layout)." + _DID_SUFFIX
        )
    elif any(deny_path_under(resolved, hd / "skills" / ".hub") for hd in hermes_dirs):
        reason = (
            "is an internal Hermes cache file and cannot be read directly to prevent "
            "prompt injection. Use the skills_list or skill_view tools instead."
        )
    elif any(deny_key(resolved) in map(deny_key, _resolve_each(hd / name for hd in hermes_dirs))
             for name in _CREDENTIAL_FILE_NAMES):
        reason = (
            "is a Hermes credential store and cannot be read directly. Provider tools "
            "consume these credentials through internal channels." + _DID_SUFFIX
        )
    else:
        for subdir, dir_msg, file_msg in _READ_DENIED_DIRS:
            for blocked_dir in _resolve_each(hd / subdir for hd in hermes_dirs):
                if deny_path_under(resolved, blocked_dir):
                    reason = (dir_msg if deny_key(resolved) == deny_key(blocked_dir) else file_msg) + _DID_SUFFIX
                    break
            if reason:
                break
        if reason is None and is_project_env_basename(resolved.name):
            reason = (
                "is a secret-bearing environment file and cannot be read to prevent credential "
                "leakage. If you need to check the file structure, read .env.example instead." + _DID_SUFFIX
            )
    return f"Access denied: {path} {reason}" if reason else None


def raise_if_read_blocked(path: str) -> None:
    """Raise ``ValueError`` if ``path`` is a denied Hermes read (see ``get_read_block_error``).

    Shared chokepoint for provider input-loading sites (e.g. image-gen local
    paths). Best-effort: unexpected internal errors no-op rather than break
    local-file loading; a real block still propagates.
    """
    try:
        blocked = get_read_block_error(path)
    except Exception:
        return
    if blocked:
        raise ValueError(blocked)


def _resolve_active_profile_name() -> str:
    """Active profile name from HERMES_HOME: ``~/.hermes`` -> ``"default"``,
    ``~/.hermes/profiles/X`` -> ``"X"``; ``"default"`` on any resolution failure."""
    try:
        parts = _hermes_home_path().resolve().relative_to(_hermes_root_path().resolve() / "profiles").parts
    except (OSError, RuntimeError, ValueError):
        return "default"
    return parts[0] if parts else "default"


# --- Sandbox-mirror write guard ---
# Non-local terminal backends bind a sandbox-local dir to the container's $HOME:
#   <HERMES_HOME>/profiles/<name>/sandboxes/<backend>/<task>/home/.hermes/...
# A host-side write there lands on a mirror the host never reads: silent success,
# divergent copies. Path-shape-only detection, independent of the active profile;
# the inner-container case (bind mount strips the prefix) is classify_container_mirror_target.

_SANDBOX_MIRROR_WARNING = (
    "Sandbox-mirror write blocked by soft guard: {target_path} "
    "sits under {mirror_root!r}, which is {body} "
    "Use the host-side tool for authoritative state (e.g. ``memory`` for memories), "
    "or address the host path directly. To bypass {bypass} with ``cross_profile=True``. "
    "(Defense-in-depth — not a security boundary; the terminal tool can still bypass.)"
)


def _mirror_info(target: Path, mirror_root: Path, inner_path: str) -> dict:
    """Common ``classify_*_mirror_target`` result shape."""
    return {"target_path": str(target), "mirror_root": str(mirror_root), "inner_path": inner_path}


def classify_sandbox_mirror_target(path: str) -> Optional[dict]:
    """Classify a write target as a sandbox-mirror of authoritative Hermes state: ``None``
    for non-mirror paths, else ``target_path`` (resolved), ``mirror_root`` (the
    ``…/home/.hermes`` prefix) and ``inner_path`` (what the agent meant on the host)."""
    target = _resolve_target(path)
    parts = target.parts if target is not None else ()
    # Need at least: sandboxes / <backend> / <task> / home / .hermes / <thing>; inner_idx = the .hermes part.
    inner_idx = next(
        (i + 4 for i, part in enumerate(parts)
         if part == "sandboxes" and i + 5 < len(parts) and parts[i + 3] == "home" and parts[i + 4] == ".hermes"),
        None,
    )
    if inner_idx is None:
        return None
    inner = str(Path(*parts[inner_idx + 1:])) if inner_idx + 1 < len(parts) else ""
    return _mirror_info(target, Path(*parts[: inner_idx + 1]), inner)


def _mirror_warning(info: Optional[dict], body: str, bypass: str) -> Optional[str]:
    """Render ``_SANDBOX_MIRROR_WARNING`` for a classify_* result (``body`` may use ``{inner_path}``)."""
    if info is None:
        return None
    return _SANDBOX_MIRROR_WARNING.format(**info, body=body.format(inner_path=info["inner_path"]), bypass=bypass)


def get_sandbox_mirror_warning(path: str) -> Optional[str]:
    """Model-facing soft-guard warning when ``path`` lands in a sandbox mirror, else ``None``;
    the caller surfaces it as a tool-result error and ``cross_profile=True`` bypasses."""
    return _mirror_warning(
        classify_sandbox_mirror_target(path),
        "a per-task mirror created by a non-local terminal backend (docker/daytona/etc.). "
        "Writes here land on a copy that the host Hermes process never reads — the "
        "authoritative file is likely {inner_path!r} under the real HERMES_HOME.",
        "this guard after explicit user direction, retry the call",
    )


def classify_container_mirror_target(path: str, mirror_prefix: str | None = None) -> Optional[dict]:
    """Classify a write target as a container-side sandbox mirror. Inside the container
    the bind mount strips the ``sandboxes/`` prefix (the agent sees plain ``/root/.hermes/…``),
    so the caller supplies ``mirror_prefix`` once it knows file tools run in a docker sandbox.
    ``None`` without a prefix or outside it, else ``target_path``/``mirror_root``/``inner_path``."""
    target, mirror = _resolve_target(path), _resolve_target(mirror_prefix) if mirror_prefix else None
    if target is None or mirror is None or not _is_under(target, mirror):
        return None
    return _mirror_info(target, mirror, target.relative_to(mirror).as_posix())


def get_container_mirror_warning(path: str, mirror_prefix: str | None = None) -> Optional[str]:
    """Model-facing soft-guard warning when ``path`` lands in the container's mirror, else ``None``."""
    return _mirror_warning(
        classify_container_mirror_target(path, mirror_prefix),
        "the container's bind-mounted home — a per-task mirror that the host Hermes "
        "process never reads. The authoritative file is {inner_path!r} under "
        "the real HERMES_HOME.",
        "after explicit user direction, retry",
    )
