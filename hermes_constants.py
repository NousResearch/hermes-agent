"""Shared constants for Hermes Agent.

Import-safe, stdlib-only — importable from anywhere without circular-import risk.
"""

import contextlib
import contextvars
import errno
import hashlib
import itertools
import os
import re
import shutil
import stat
import sys
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from pathlib import Path
from typing import Any

_profile_fallback_warned: bool = False

# TUI busy-indicator styles (CLI /statusbar indicator, TUI gateway config, /help registry).
# Keep in sync with INDICATOR_STYLES / DEFAULT_INDICATOR_STYLE in ui-tui/src/app/interfaces.ts.
INDICATOR_STYLES: tuple[str, ...] = ("ascii", "emoji", "kaomoji", "unicode")
DEFAULT_INDICATOR_STYLE: str = "kaomoji"

# Browser-hosted attachments are staged on the Hermes host and then read back
# as a base64 data URL for the normal remote attachment RPC. Keep the upload
# and read-back boundaries identical so a successful picker/drop can always be
# attached afterward.
WEBAPP_ATTACHMENT_MAX_BYTES: int = 16 * 1024 * 1024


def set_hermes_home_override(path: str | Path | None):
    """Set a context-local Hermes home override (``None``: the process home); returns a token for
    :func:`reset_hermes_home_override`.

    Deliberately does not mutate ``os.environ`` (shared by every thread in the process). The
    override is one field of the runtime scope state (``hermes_scope``), so with a scope bound a
    call naming another profile moves the whole scope (local) or raises ``ScopeSwitchRefused``
    (hosted); see ``agent.runtime_scope.legacy_switch``. New code binds a scope instead
    (``agent.runtime_scope.bind_profile_scope``).
    """
    from hermes_scope import current_scope, push_state
    path = _expand_hermes_home(str(path)) if path else path
    if current_scope() is not None:
        from agent.runtime_scope import legacy_switch
        switched = legacy_switch(path)
        if switched is not None:
            return switched
    return push_state(home=None if path is None else str(path))


def reset_hermes_home_override(token) -> None:
    """Undo the ``set_hermes_home_override`` that returned *token*."""
    token.reset()


def get_hermes_home_override() -> str | None:
    """Return the active context-local Hermes home override, if any.

    Read through ``sys.modules``, not an import: this module is on the boot path (launchers,
    ``hermes_bootstrap``, ``pm``) and must work alone, including in a checkout an update left
    half-written. Nothing can be bound before ``hermes_scope`` has finished importing, so while
    it is absent or still initialising (another thread's first import) there is no override."""
    current_state = getattr(sys.modules.get("hermes_scope"), "current_state", None)
    return (current_state().home or None) if current_state is not None else None


def _expand_hermes_home(path: str) -> Path:
    """Expand environment and user-home syntax in a Hermes home path."""
    return Path(os.path.expanduser(os.path.expandvars(path)))


def _platform_default_hermes_home(environ: Mapping[str, str], user_home: Callable[[], Path]) -> Path:
    """The platform default that *environ* names, with the literal data-directory suffix."""
    suffix = environ.get("HERMES_DATA_DIR_SUFFIX", "")
    if sys.platform == "win32":
        local_appdata = environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_appdata) if local_appdata else user_home() / "AppData" / "Local"
        return base / ("hermes" + suffix)
    return user_home() / (".hermes" + suffix)


def _get_platform_default_hermes_home() -> Path:
    """Return the platform default with the literal data-directory suffix."""
    return _platform_default_hermes_home(os.environ, Path.home)


def _account_home() -> Path:
    """The OS account's home from the password database, never ``$HOME``: harnesses and profile isolation
    repoint HOME (root under ``sudo`` has uid 0 too, which keeps the #108674 remap). Falls back to the
    shared real-home resolver where pwd cannot answer."""
    try:
        import pwd
        return Path(pwd.getpwuid(os.getuid()).pw_dir)  # windows-footgun: ok — POSIX-only module inside try/except
    except (ImportError, KeyError, OSError, AttributeError):
        return Path(get_real_home())


def account_default_hermes_home() -> Path:
    """The platform default of the OS ACCOUNT, never of a foreign process ``HOME``.

    Host service identities (``systemctl --user`` units, LaunchAgents) belong to the account, and their
    definitions are found under the account home. A process started with ``HOME=<scratch>`` used to call
    ``<scratch>/.hermes`` native, name the bare ``hermes-gateway`` unit, and stop the account's real
    gateway through it. When the process HOME is the account home the two answers are the same home.
    """
    account = _account_home()
    try:
        same = Path.home().resolve() == account.resolve()
    except (OSError, RuntimeError):
        same = False
    return _get_platform_default_hermes_home() if same else _platform_default_hermes_home(os.environ, lambda: account)


def _apply_pardir(spelled: str) -> str:
    """*spelled* with its ``..`` applied as the OS applies them. POSIX resolves a ``..`` after the
    symlink before it, so a ``..`` that follows a symlink climbs the link's target (that prefix comes
    back realpath'd), and any other ``..`` drops the component before it, which keeps the spelling
    of a symlinked root or ``profiles/`` dir. Windows collapses ``..`` lexically first, as
    ``normpath`` does."""
    if os.name == "nt":
        return os.path.normpath(spelled)
    if "\0" in spelled:
        raise ValueError("embedded null byte")
    path = os.sep
    for part in (spelled if os.path.isabs(spelled) else os.path.join(os.getcwd(), spelled)).split(os.sep):
        if part == os.pardir:
            path = os.path.dirname(os.path.realpath(path) if os.path.islink(path) else path)
        elif part and part != os.curdir:
            path = os.path.join(path, part)
    return path


def _hermes_root_of(native_home: Path, env_path: Path | None) -> Path:
    """The root that holds *env_path*: the native home, a custom root, or *env_path* itself."""
    if env_path is None:
        return native_home
    try:
        env_path.resolve().relative_to(native_home.resolve())  # under ~/.hermes (normal or profile mode)
    except ValueError:  # Docker/custom root: <root>/profiles/<name> -> <root>, else HERMES_HOME itself
        return profile_layout_root(env_path)
    return native_home


def profile_layout_root(env_path: Path) -> Path:
    """Strip a named-profile suffix without rewriting an unrelated home or a plain root alias."""
    home = _profile_layout_home(env_path)
    return home.parent.parent if home.parent.name == "profiles" else env_path


def profile_layout_name(env_path: Path) -> str | None:
    """The ``<name>`` of the ``profiles/<name>`` suffix :func:`profile_layout_root` strips, or None:
    ``<root>/profiles/x/../w`` and ``<root>/profiles/w/sub/..`` are both ``w``."""
    home = _profile_layout_home(env_path)
    return home.name if home.parent.name == "profiles" else None


def _profile_layout_home(env_path: Path) -> Path:
    """*env_path* with its ``..`` applied as the OS applies them; unchanged without ``..``."""
    if os.pardir in env_path.parts and "\0" not in str(env_path):
        return Path(_apply_pardir(str(env_path)))
    return env_path


_ENV_REFERENCE = re.compile(r"%([^%]+)%|\$\{([^}]+)\}|\$([A-Za-z0-9_-]+)")


def hermes_root_for_environment(environ: Mapping[str, str]) -> Path | None:
    """The Hermes root that a process started with *environ* resolves, or None.

    Applies the root rules of ``get_default_hermes_root`` to another process's
    environment. ``%NAME%``, ``${NAME}`` and ``$NAME`` references and a leading
    ``~`` expand from *environ* alone, never from this process. Returns None
    when the answer depends on anything outside *environ*: a relative
    HERMES_HOME, an undefined variable, or a missing user profile folder.
    """
    names = {key.upper(): value for key, value in environ.items()}
    profile = names.get("USERPROFILE" if sys.platform == "win32" else "HOME", "").strip()

    def user_home() -> Path:
        if not profile:
            raise LookupError("no user profile folder")
        return Path(profile)

    raw = names.get("HERMES_HOME", "").strip()
    try:
        native_home = _platform_default_hermes_home(names, user_home)
        if not raw:
            return native_home
        expanded = _ENV_REFERENCE.sub(lambda match: names[match.group(match.lastindex).upper()], raw)
        if expanded == "~" or expanded.startswith(("~/", "~\\")):
            expanded = str(user_home()) + expanded[1:]
    except LookupError:
        return None
    env_path = Path(expanded)
    return _hermes_root_of(native_home, env_path) if env_path.is_absolute() else None


def sudo_invoker_default_home() -> Path | None:
    """The invoking user's native ``~/.hermes`` when this process is root under ``sudo``, else None.

    sudo strips HERMES_HOME and sets HOME=/root, so the process's own default is root's; the profile
    store and the system service being operated on belong to SUDO_USER.
    """
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return None
    sudo_user = os.environ.get("SUDO_USER", "").strip()
    if not sudo_user or sudo_user == "root":
        return None
    import pwd

    try:
        return Path(pwd.getpwnam(sudo_user).pw_dir) / ".hermes"
    except KeyError:  # SUDO_USER not in passwd (chroot/container)
        return None


def _warn_profile_fallback_once() -> None:
    """Warn once when HERMES_HOME is unset but a non-default profile is sticky-active (wrong fallback)."""
    global _profile_fallback_warned
    if _profile_fallback_warned:
        return
    # Latch on the FIRST check regardless of outcome (one-shot contract). Previously the latch
    # was only set on the warning branch, so with no active_profile (or "default") the stat +
    # read re-ran on every get_hermes_home() call (#90065).
    _profile_fallback_warned = True
    try:
        fallback_home = _get_platform_default_hermes_home()
        active_path = fallback_home / "active_profile"
        active = active_path.read_text(encoding="utf-8").strip() if active_path.exists() else ""
    except (UnicodeDecodeError, OSError):
        active = ""
    if active and active != "default":
        # Direct stderr, not logging: runs at import time (often before logging is
        # configured) and root-logger propagation would double-emit.
        msg = (
            f"[HERMES_HOME fallback] HERMES_HOME is unset but active "
            f"profile is {active!r}. Falling back to {fallback_home}, which "
            f"is the DEFAULT profile — not {active!r}. Any data this "
            f"process writes will land in the wrong profile. The "
            f"subprocess spawner should pass HERMES_HOME explicitly "
            f"(see issue #18594)."
        )
        with contextlib.suppress(Exception):
            sys.stderr.write(msg + "\n")
            sys.stderr.flush()


def get_hermes_home() -> Path:
    """Hermes home: context-local override → ``HERMES_HOME`` env var → platform default."""
    override = get_hermes_home_override()
    if override:
        return Path(override)  # Bound profile directories are literal; expand at the input boundary.
    if not os.environ.get("HERMES_HOME", "").strip():
        _warn_profile_fallback_once()
    return get_process_hermes_home()


# Resolved keys, keyed by the path string that was handed in. Path.resolve()
# is a filesystem call, and this function sits under every ToolRegistry
# lookup through current_scope_key(), so without this the registry pays a
# syscall per lookup. A process only ever sees a handful of home paths, so
# the dict stays tiny. Only paths that really exist are stored, see below.
_HOME_KEY_CACHE: dict[str, str] = {}


def hermes_home_key(path: str | Path | None = None) -> str:
    """Stable registry key for a Hermes home/profile dir.

    ``strict=False`` so profiles whose directories don't exist yet still get a key.

    The resolved value is remembered per input path. A directory that does
    not exist yet is resolved without touching the cache, because the answer
    can change once it is created (e.g. part of the path turns out to be a symlink).
    """
    candidate = Path(path) if path is not None else get_hermes_home()
    raw = str(candidate)
    cached = _HOME_KEY_CACHE.get(raw)
    if cached is not None:
        return cached
    expanded = candidate.expanduser()
    try:
        resolved = expanded.resolve(strict=True)
    except OSError:
        # Not on disk yet: lenient resolve, not stored, so the real answer is
        # picked up once the directory appears.
        return os.path.normcase(str(expanded.resolve(strict=False)))
    key = os.path.normcase(str(resolved))
    _HOME_KEY_CACHE[raw] = key
    return key


def reset_hermes_home_key_cache() -> None:
    """Forget every remembered home key (for tests that move a home dir on disk)."""
    _HOME_KEY_CACHE.clear()


def get_process_hermes_home() -> Path:
    """Hermes home of the running process, ignoring task overrides.

    For process-level assets (theme YAML, dashboard plugin manifests) that must stay visible while a
    request is scoped to another profile (e.g. embedded ``/chat`` under ``--open-profile``). Follows
    ``HERMES_HOME`` live on purpose: routed-profile DECISIONS compare against
    :func:`get_routing_process_hermes_home` instead (#119242).
    """
    val = os.environ.get("HERMES_HOME", "").strip()
    return _expand_hermes_home(val) if val else _get_platform_default_hermes_home()


# Host-pinned identity of the profile this process serves as its own (None: follow HERMES_HOME).
_PINNED_PROCESS_HERMES_HOME: str | None = None


def pin_process_hermes_home(path: str | Path | None) -> None:
    """Pin the home this process serves as its own profile, for "is this task routed?" decisions.

    An embedding host that serves several profiles and mirrors the active turn's profile into
    ``os.environ["HERMES_HOME"]`` for legacy readers (Hermes WebUI) otherwise makes every turn's own
    profile look like the launch profile: ``agent.secret_scope.serves_routed_profile()`` turns
    False and that turn's MCP connections fall back to bare, cross-profile names; the sibling
    launch-home checks (``profile_env.is_process_home``, ``terminal_backends.local._is_routed_home``,
    ``hermes_cli.env_loader._process_hermes_home``) misjudge the same way. ``None`` clears the pin.

    Process-global on purpose: it names the process's own identity, not a per-task value. It is NOT
    folded into :func:`get_process_hermes_home`: :func:`get_hermes_home` falls back to that for
    tasks carrying no override, and the host's mirror exists precisely so those readers see the
    served profile. Hosts that never mutate ``HERMES_HOME`` need not call this (no-op).
    """
    global _PINNED_PROCESS_HERMES_HOME
    _PINNED_PROCESS_HERMES_HOME = None if path is None else str(path)


def process_hermes_home_is_pinned() -> bool:
    return _PINNED_PROCESS_HERMES_HOME is not None


def get_routing_process_hermes_home() -> Path:
    """Launch home for routed-profile decisions: the pinned home, else :func:`get_process_hermes_home`."""
    pinned = _PINNED_PROCESS_HERMES_HOME
    return _expand_hermes_home(pinned) if pinned else get_process_hermes_home()


# The emergency disk reserve at the Hermes root (``storage_space``): random bytes, not profile data.
DISK_RESERVE_NAME = ".disk_reserve"

# Hermes-managed runtime downloads at the root of a home (GGUF models, llama.cpp runtimes,
# managed Node): re-downloadable on demand and routinely tens to hundreds of GB, plus the disk
# reserve. Shared by ``hermes backup`` (excludes them) and ``profile create --clone-all`` (skips
# them from the default profile) so the two lists cannot drift apart.
LOCAL_RUNTIME_ROOT_DIRS: frozenset[str] = frozenset({"models", "runtimes", "node", DISK_RESERVE_NAME})

# Where connector tool results save the files they return, under each profile's home.
CONNECTOR_DOWNLOADS_SUBDIR = Path("downloads", "connectors")

# get_default_hermes_root() memo keyed on (native home, expanded HERMES_HOME) so it stays
# fresh when a test or plugin mutates either input; saves ~80us/call at 31+ sites.
_default_hermes_root_memo: tuple[str, str, Path] | None = None


def get_default_hermes_root(*, home: str | Path | None = None) -> Path:
    """Root of an explicit home, or the process home when none is supplied."""
    global _default_hermes_root_memo
    native_home = _get_platform_default_hermes_home()
    env_home = str(home).strip() if home is not None else os.environ.get("HERMES_HOME", "").strip()
    env_path = _expand_hermes_home(env_home) if env_home else None
    memo_key = (str(native_home), str(env_path) if env_path is not None else "")
    memo = _default_hermes_root_memo
    if memo is not None and memo[:2] == memo_key:
        return memo[2]
    result = _hermes_root_of(native_home, env_path)
    _default_hermes_root_memo = (*memo_key, result)
    return result


# Tombstone lives beside the profile dir (not inside) so a stale mkdir or rmtree cannot erase it.
_DELETED_PROFILES_DIR = ".deleted"
# Files marking a real Hermes home; arbitrary dirs with a ``profiles`` segment lack them.
_HERMES_HOME_MARKERS = ("config.yaml", ".env", "state.db")


def _is_hermes_profiles_root(profiles_dir: Path) -> bool:
    """True when *profiles_dir* is provably ``<hermes-home>/profiles``.

    Accepts the classic ``~/.hermes`` layout, a root carrying Hermes-home marker files, a
    ``profiles/.deleted`` tombstone dir (only ``profile delete`` creates it), or the default root.
    """
    root = profiles_dir.parent
    if root.name == ".hermes":
        return True
    try:
        # Markers first: a real root carries config.yaml, so the usual answer costs one stat.
        if any((root / marker).exists() for marker in _HERMES_HOME_MARKERS) or (
            profiles_dir / _DELETED_PROFILES_DIR
        ).is_dir():
            return True
    except OSError:
        pass
    try:
        return root.resolve(strict=False) == get_default_hermes_root().resolve(strict=False)
    except OSError:
        return False


def named_profile_home(path: str | Path) -> Path | None:
    """Return ``<root>/profiles/<name>`` when *path* is that home or under it.

    Requires ``<name>`` not to start with ``.`` and the ``profiles`` parent to be a real Hermes home;
    a default home whose path merely contains a ``profiles`` segment is not a named profile.
    """
    current = path if isinstance(path, Path) else Path(path)  # the caller's own: mkdir reads its parts next
    if os.pardir in current.parts and "\0" not in str(current):  # x/../w is w: the walk reads parents as text
        current = Path(_apply_pardir(str(current)))
    for candidate in itertools.chain((current,), current.parents):  # lazily: the first one usually answers
        if (candidate.parent.name == "profiles" and not candidate.name.startswith(".")
                and _is_hermes_profiles_root(candidate.parent)):
            return candidate
        if candidate.name == ".hermes":  # default home: a coincidental profiles/ ancestor is not a root
            return None
    return None


def _given_then_resolved(path: Path) -> Iterator[Path]:
    yield path
    yield path.resolve(strict=False)


def _may_be_one_dir(left: Path, right: Path) -> bool:
    """False only when both paths exist and lead to different directories now (two stats)."""
    try:
        return os.path.samestat(os.stat(left), os.stat(right))
    except (OSError, ValueError):
        return True


def profile_name_for_home(path: str | Path | None) -> str | None:
    """Return the canonical profile id owning *path*, or ``None`` when it is not a profile home.

    The default home is the Hermes root itself, so its basename is an installation detail (``.hermes``
    on POSIX and commonly ``hermes`` on Windows), not the profile id ``default``.
    """
    if path is None or not str(path).strip():
        return None
    current = Path(path).expanduser()
    try:
        if os.pardir in current.parts:  # x/../w is w, never x: the walk below reads parents lexically
            current = Path(_apply_pardir(str(current)))
        default_root = get_default_hermes_root()
        # The resolved spelling is only needed when the given one names nothing, and the root's
        # only when both lead to one directory: each resolve is an lstat per path component.
        for candidate in _given_then_resolved(current):
            if candidate == default_root or (
                    _may_be_one_dir(candidate, default_root)
                    and candidate == default_root.resolve(strict=False)):
                return "default"
            named = named_profile_home(candidate)
            if named is not None:
                return named.name
            # A stored profile home is authoritative: its owner already resolved it, so the
            # <root>/profiles/<name> shape names the profile even when <root> carries no markers.
            if candidate.parent.name == "profiles" and not candidate.name.startswith("."):
                return candidate.name
    except (OSError, RuntimeError, ValueError):
        return None
    return None


def profile_tombstone_path(profile_home: Path) -> Path:
    return profile_home.parent / _DELETED_PROFILES_DIR / profile_home.name


def archived_tombstone_name(parts: tuple[str, ...]) -> str | None:
    """The profile name a backup member's normalized *parts* record as deleted or renamed, else None."""
    return parts[2] if len(parts) == 3 and parts[:2] == ("profiles", _DELETED_PROFILES_DIR) else None


def named_profile_is_deleted(profile_home: str | Path) -> bool:
    return profile_tombstone_path(Path(profile_home)).exists()


# A directory under profiles/ is a profile only when something identifies it as one.
# Runtime side-effects (cron heartbeats, log rotation, caches) create dirs that carry
# none of these; a pre-tombstone ghost shell or a stray infrastructure dir must never be
# listed, served, ticked, or seeded with the default install's credentials.
_PROFILE_IDENTITY_MARKERS = ("config.yaml", ".env", "SOUL.md", "profile.yaml", "auth.json", "state.db")
# Canonical named-profile id grammar; every profile-directory gate imports this one object.
# ``\Z``, not ``$``: ``$`` also matches before a trailing newline, and the id reaches shell
# command lines (the dashboard's open-terminal) and wrapper/unit names.
PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\Z")


def named_profile_has_identity(profile_home: str | Path) -> bool:
    # A dangling symlinked marker (clone/migration leftover) is still an identity claim:
    # ``is_file()`` follows links, so it alone would make such a profile unlistable.
    home = Path(profile_home)
    return any((home / marker).is_file() or (home / marker).is_symlink() for marker in _PROFILE_IDENTITY_MARKERS)


def named_profile_has_servable_identity(profile_home: str | Path) -> bool:
    """Stricter than :func:`named_profile_has_identity`: is this dir a profile a host should change
    its own posture for?

    An EMPTY ``.env`` is all a crashed ``hermes profile create`` leaves behind, and it is enough for
    ``named_profile_has_identity``. Listing such a shell is harmless; counting it as a second tenant
    is not — it flips the whole host's credential reads fail-closed at the next boot. Every other
    marker, and a non-empty or symlinked ``.env``, still counts.
    """
    home = Path(profile_home)
    for marker in _PROFILE_IDENTITY_MARKERS:
        path = home / marker
        if path.is_symlink():
            return True
        try:
            if path.is_file() and (marker != ".env" or path.stat().st_size > 0):
                return True
        except OSError:
            continue
    return False


def named_profile_is_live(profile_home: str | Path) -> bool:
    """A resolvable named profile: an existing dir with identity that has not been deleted.
    ``-p``/``--profile`` resolution and ``profile_exists`` share this so a stale ghost shell can
    never be started as a backend (whose ``ensure_hermes_home`` would rebuild the full tree)."""
    home = Path(profile_home)
    return home.is_dir() and named_profile_has_identity(home) and not named_profile_is_deleted(home)


# A tombstone's record: a delete still under way (or interrupted), or one whose rmtree finished.
TOMBSTONE_INCOMPLETE = b"incomplete\n"
TOMBSTONE_DELETED = b"deleted\n"


def named_profile_delete_incomplete(profile_home: str | Path) -> bool:
    """A tombstoned home left by a delete, even if rmtree already removed its identity files."""
    home = Path(profile_home)
    if not home.is_dir() or not named_profile_is_deleted(home):
        return False
    if named_profile_has_identity(home):  # legacy tombstones from before delete recorded its state
        return True
    try:  # only a record that reads as a finished delete may be replaced as a shell
        return profile_tombstone_path(home).read_bytes().strip() != TOMBSTONE_DELETED.strip()
    except OSError:
        return True


def mark_named_profile_deleted(profile_home: str | Path, *, incomplete: bool = False) -> None:
    marker = profile_tombstone_path(Path(profile_home))
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(TOMBSTONE_INCOMPLETE if incomplete else TOMBSTONE_DELETED)


def clear_named_profile_deleted(profile_home: str | Path) -> None:
    profile_tombstone_path(Path(profile_home)).unlink(missing_ok=True)


_RESTORING = contextvars.ContextVar("_RESTORING", default=False)


@contextlib.contextmanager
def restoring_profile_homes():
    """A backup restore in this context writes into retired homes as it did before the guard below: the
    guard does not refuse it and clears no record (which records the restore extracts is up to the
    restore). Other threads and processes are still guarded."""
    token = _RESTORING.set(True)
    try:
        yield
    finally:
        _RESTORING.reset(token)


def _refuse_retired_profile_home(event: str, args: tuple) -> None:
    """Audit hook: an ``os.mkdir`` in this process does not create a missing named profile home of this
    process's root whose delete or rename left its record in ``profiles/.deleted/``. ``Path.mkdir``,
    ``os.makedirs``, ``shutil.copytree`` and ``make_user_dir`` all end in ``os.mkdir``, so a writer still
    bound to the old home gets ``FileNotFoundError`` for an absolute or cwd-relative path, within the
    limits below. Best effort, not a security boundary: when this root cannot be read it allows the
    mkdir. Create, import and distribution install clear the record when they bring a name back, as
    before this guard. A backup restore runs with the guard off
    (:func:`restoring_profile_homes`), as before it. Only this process's own root is guarded. Not
    covered: a ``dir_fd``-relative mkdir, a path through a symlink to ``profiles/`` under another name, a
    process that never imports this module, and a delete that lands between this check and the mkdir.
    A home one of those makes keeps its record: list and serve skip
    it, and create replaces it after a delete when it holds no identity files, else (and always after a
    rename) names it as an unfinished delete.

    Installed at import, the one side effect besides tool registration that AGENTS.md allows: it guards
    every process that imports this module, where an explicit install per entry point would leave each
    entry point that misses it unguarded."""
    if event != "os.mkdir" or _RESTORING.get():
        return
    try:
        path = os.fsdecode(args[0])
    except TypeError:
        return
    if os.path.isabs(path):
        if "profiles" not in path:  # fast path: most mkdirs are nowhere near a profiles dir
            return
    elif args[2] != -1:  # relative to a dir_fd; no Hermes creator uses one
        return
    raw, path = path, os.path.normpath(os.path.abspath(path))
    if os.name != "nt" and os.pardir in raw.split(os.sep):  # Windows collapses it first, as normpath did
        path = _apply_pardir(raw)
    parent, name = os.path.split(path)
    if os.path.basename(parent) != "profiles" or name.startswith(".") or not name:
        return
    home = Path(path)  # an existing home is left to EEXIST: an unfinished delete keeps its home and record
    if (not os.path.lexists(path) and os.path.lexists(profile_tombstone_path(home))
            and named_profile_home(home) == home and _is_this_hermes_root(os.path.dirname(parent))):
        raise FileNotFoundError(errno.ENOENT, f"Profile '{name}' was deleted or renamed; create it again with "
                                f"`hermes profile create {name}`", path)


def _is_this_hermes_root(root: str) -> bool:
    """*root* is this process's Hermes root, through any symlink: a ``profiles/.deleted`` tree elsewhere
    (a user's own project, another install) is not this guard's to refuse."""
    try:
        return os.path.samefile(root, get_default_hermes_root())
    except (OSError, RuntimeError, ValueError):
        return False


if not getattr(sys, "_hermes_retired_profile_guard", False):  # once per process: tests reload this module
    sys.addaudithook(_refuse_retired_profile_home)
    sys._hermes_retired_profile_guard = True  # ty: ignore[missing-attribute] -- a per-process marker that survives reloads


def assert_named_profile_home_live(path: str | Path) -> Path | None:
    """Refuse missing or tombstoned named profile homes; return the named home owning *path*
    (``None`` for a default or custom home), so a caller acting on it never classifies twice."""
    home = named_profile_home(path)
    if home is not None and (named_profile_is_deleted(home) or not home.exists()):
        raise FileNotFoundError(
            f"Named profile home does not exist: {home}. "
            "Create the profile explicitly before using it."
        )
    return home


def mkdir_under_hermes_home(path: str | Path) -> Path:
    """Create *path*, but never materialize a deleted/missing named profile.

    A named home is never created, even when a delete or rename lands after the liveness check:
    a descendant then raises ``FileNotFoundError``, and the home as *path* is left missing for the
    caller's write to fail. Default and custom homes keep ``parents=True``; a *path* spelled through
    ``..`` is created as :func:`_mkdir_through_pardir` walks it, so the ``..`` cannot reach another profile.
    """
    target = Path(path)
    home = assert_named_profile_home_live(target)
    # Lazy so this module still imports alone; hermes_dir_acl (stdlib only) ships beside it in every
    # closure that creates home dirs, and a missing copy fails loudly instead of silently skipping the
    # elevated grant (tests/pm/test_bootstrap_import_closure.py).
    from hermes_dir_acl import make_user_dir
    if os.pardir in target.parts:  # with or without a named home: parents=True would make a missing one
        _mkdir_through_pardir(home, target)
    elif home is None:
        make_user_dir(target, parents=True, exist_ok=True)
    elif target != home:
        _mkdir_below_home(home, target)
    else:
        with contextlib.suppress(FileNotFoundError):  # a home deleted since the check stays missing
            _repair_found_home(home)
    return target


def _repair_found_home(home: Path) -> None:
    """Repair the named *home* where it is found, never make it: ``EEXIST`` when it is not a
    directory; when it cannot be reached, the stat's own error with its errno (``ENOENT``,
    ``ENOTDIR``, ``EACCES``, ``ELOOP``; ``ELOOP`` is a plain ``OSError``, not ``FileNotFoundError``)."""
    from hermes_dir_acl import repair_user_dir
    if not stat.S_ISDIR(home.stat().st_mode):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(home))
    repair_user_dir(home)


def _mkdir_below_home(home: Path, path: Path) -> None:
    """Create *path* leaf first, its missing parents likewise, never *home* itself."""
    from hermes_dir_acl import make_user_dir
    try:
        make_user_dir(path, exist_ok=True)
    except FileNotFoundError:
        if path.parent == home:
            raise
        _mkdir_below_home(home, path.parent)
        if path.name != "..":  # ``missing/..`` is the dir this walk just reached, already handled
            make_user_dir(path, exist_ok=True)


def _mkdir_through_pardir(home: Path | None, path: Path) -> None:
    """:func:`_mkdir_below_home` for a *path* spelled through ``..``.

    A directory not plainly below *home* (spelled through ``..``, or reached by climbing one) is judged
    where mkdir puts it: never inside a missing or retired named profile, and a named home itself is
    only found, never made, so ``profiles/w/../gone/sub`` and ``profiles/gone/../w/sub`` never create
    ``gone``. Once the climb is plainly below *home*, the rest is :func:`_mkdir_below_home`'s."""
    from hermes_dir_acl import make_user_dir
    if home is not None and os.pardir not in path.parts and home in path.parents:
        _mkdir_below_home(home, path)
        return
    if path.name != os.pardir:
        landed = Path(_apply_pardir(str(path))) if os.pardir in path.parts else path
        if assert_named_profile_home_live(path) == landed:
            _repair_found_home(path)  # found, not made, as the direct spelling finds it
            return
    try:
        make_user_dir(path, exist_ok=True)
    except FileNotFoundError:
        if path.parent in (home, path):  # path: a root that is missing (an unmounted drive) has no parent
            raise
        _mkdir_through_pardir(home, path.parent)
        if path.name != os.pardir:  # ``missing/..`` is the dir this walk just reached, already handled
            make_user_dir(path, exist_ok=True)


def _packaged_dir(env_var: str, default: Path | None, subdir: str) -> Path:
    """Resolve a package-manager-relocatable directory.

    Order: *env_var* (Nix wrapper / explicit override) → caller ``default`` (source checkout) →
    ``<HERMES_HOME>/<subdir>``.
    """
    override = os.getenv(env_var, "").strip()
    return Path(override) if override else default if default is not None else get_hermes_home() / subdir


def get_optional_skills_dir(default: Path | None = None) -> Path:
    """Return the optional-skills directory, honoring package-manager wrappers."""
    return _packaged_dir("HERMES_OPTIONAL_SKILLS", default, "optional-skills")


def get_bundled_skills_dir(default: Path | None = None) -> Path:
    """Return the bundled skills directory, honoring package-manager wrappers (``HERMES_BUNDLED_SKILLS``)."""
    return _packaged_dir("HERMES_BUNDLED_SKILLS", default, "skills")


def get_hermes_dir(new_subpath: str, old_name: str, *, home: Path | None = None) -> Path:
    """Resolve a Hermes subdirectory, honouring a populated legacy ``<old_name>/`` (no migration).

    An empty legacy dir does NOT count (install scaffolds, manual mkdir) so it cannot shadow the new path.

    A bare empty ``<old_name>/`` directory does **not** count as "the legacy install is in use" — install
    scaffolds, manual ``mkdir`` work, and cleared-then-abandoned locations all create empty stubs that would
    otherwise silently shadow real data populated at ``<new_subpath>/``. See #27602 for the pairing-store
    regression where a dormant empty ``pairing/`` orphaned approved-user data in ``platforms/pairing/``.
    """
    home = home or get_hermes_home()
    old_path = home / old_name
    return old_path if _legacy_path_has_content(old_path) else home / new_subpath


def iter_hermes_node_dirs(home: Path | None = None) -> list[Path]:
    """Historical layout for old-updater diagnostics, never runtime selection."""
    node_dir = (home or get_hermes_home()) / "node"
    return [node_dir, node_dir / "bin"] if sys.platform == "win32" else [node_dir / "bin", node_dir]


_WINDOWS_NODE_SHIMS = {
    "npm": ["npm.cmd", "npm.exe", "npm"], "npx": ["npx.cmd", "npx.exe", "npx"], "node": ["node.exe", "node"],
}


def _candidate_node_command_names(command: str) -> list[str]:
    base = Path(command).name
    if sys.platform != "win32" or "." in base:
        return [base]
    # Prefer npm.cmd: PowerShell may block npm.ps1 by policy; CreateProcess cannot launch a bare .ps1.
    return _WINDOWS_NODE_SHIMS.get(base.lower(), [f"{base}.cmd", f"{base}.exe", base])

def _run_version_probe(argv: list[str], **kwargs):
    """Run a hidden ``--version`` probe; ``None`` when it cannot run."""
    import subprocess
    try:
        from hermes_cli._subprocess_compat import windows_hide_flags
        return subprocess.run(  # noqa: PLW1510 -- forwarding wrapper: callers pass subprocess kwargs via **kwargs (check may arrive through it); an explicit check=False would raise TypeError
            argv, capture_output=True, timeout=10, creationflags=windows_hide_flags(), **kwargs,
        
        )
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return None


def _version_probe_ok(path: str) -> bool:
    """True when ``<path> --version`` exits 0 under the Hermes-managed Node PATH."""
    result = _run_version_probe([path, "--version"], env=with_hermes_node_path())
    return result is not None and result.returncode == 0


# Install tree root (this file lives at <install_root>/hermes_constants.py). Used by secure_parent_dir() to
# skip chmod on the install dir — chmodding it 0700 breaks hermes-user traversal in Docker (UID 10000). See
# #25821, #93050.
_INSTALL_ROOT = Path(__file__).resolve().parent


def _is_executable_file(path: str) -> bool:
    """``exists()`` follows symlinks, so a dangling link never spawns a probe."""
    return os.path.exists(path) and os.access(path, os.X_OK)


def node_tool_runnable(path: str | None) -> bool:
    """True only when *path* is a Node/npm/npx binary that actually runs (``--version`` probe)."""
    if not path:
        return False
    present = Path(path).is_file() if sys.platform == "win32" else _is_executable_file(path)
    return present and _version_probe_ok(path)


def hermes_managed_node_tree_present(home: Path | None = None) -> bool:
    """Read-only legacy artifact detection for already-running old updaters."""
    names = [n for c in ("node", "npm", "npx") for n in _candidate_node_command_names(c)]
    return any((directory / name).is_file() for directory in iter_hermes_node_dirs(home) for name in names)


def find_node_executable(command: str) -> str | None:
    """Read PM's selected Node/npm/npx; ``None`` when PM has not installed it.

    Never falls back to the user's PATH copy (callers ``pm.ensure`` on ``None``):
    mixing toolchains breaks native-addon ABIs and npm caches. Explicit
    executable paths remain caller-owned. Discovery never installs, probes,
    repairs, or activates the retired ``HERMES_HOME/node`` layout.
    """
    command = str(command)
    if any(sep in command for sep in ("/", "\\")):
        if sys.platform == "win32":
            return command if Path(command).is_file() else None
        return shutil.which(command)
    base = command.lower()
    for suffix in (".cmd", ".exe", ".ps1"):
        base = base.removesuffix(suffix)
    package_name = {"node": "node", "npm": "npm", "npx": "npm"}.get(base)
    if package_name is not None:
        from pm import installed_package

        installed = installed_package(package_name)
        if installed is None or installed.binary is None:
            return None
        if base != "npx":
            return str(installed.binary)
        for name in _candidate_node_command_names("npx"):
            candidate = installed.binary.parent / name
            if candidate.is_file():
                return str(candidate)
        return None
    if sys.platform != "win32":
        return shutil.which(command)
    directories = [d for d in os.environ.get("PATH", "").split(os.pathsep) if d]
    for name in _candidate_node_command_names(command):
        for directory in directories:
            candidate = Path(directory) / name
            if candidate.is_file():
                return str(candidate)
    return None


def with_hermes_node_path(env: dict[str, str] | None = None) -> dict[str, str]:
    """Compose installed PM npm and its Node dependency without provisioning."""
    from pm import env_for

    return env_for("npm", base_env=env)


def _legacy_path_has_content(path: Path) -> bool:
    """True iff *path* is a non-directory file or a populated directory.

    Non-not-found ``OSError`` means "assume occupied" (never orphan legacy data). Symlinks are
    judged on their target; a dangling one does NOT count.
    """
    try:
        st = path.lstat()
        if stat.S_ISLNK(st.st_mode):
            st = path.stat()  # judge a symlink on its target; dangling → FileNotFoundError
    except FileNotFoundError:
        return False
    except OSError:  # e.g. PermissionError on a parent: assume occupied
        return True
    if not stat.S_ISDIR(st.st_mode):
        return True
    try:
        next(path.iterdir())
    except StopIteration:
        return False
    except OSError:
        pass
    return True


def display_hermes_home(home: Path | None = None) -> str:
    """User-facing ``~/`` display string for HERMES_HOME (``~/.hermes/profiles/coder``).

    ``home`` overrides the lookup for callers that run before the CLI has applied the sticky
    ``active_profile`` (``get_hermes_home()`` would emit the wrong-profile fallback warning there).
    """
    if home is None:
        home = get_hermes_home()
    try:  # as_posix(): str() on Windows yields chimeras like ~/AppData\Local\hermes/skills/
        return "~/" + home.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(home)


def profile_cli_selector(home: str | Path | None = None) -> str:
    """``-p <name> `` (trailing space) pinning copy-pasteable ``hermes ...`` guidance to the profile
    of *home* (default: the active one): a bare ``hermes`` follows the sticky ``active_profile`` file, which can name a
    different database than the one that failed (#105887). A named profile gets ``-p <name> ``;
    the root home (``default``, including a custom HERMES_HOME root) gets ``-p default `` only
    while another profile is sticky, else ``""``. A home outside any root's profile tree gets
    ``""`` (only HERMES_HOME names it)."""
    name = profile_name_for_home(home or get_hermes_home())
    if name != "default":
        return f"-p {name} " if name else ""
    try:  # the file the CLI's own -p pre-parse reads (hermes_cli.main._apply_profile_override)
        sticky = (get_default_hermes_root() / "active_profile").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        sticky = ""
    return "-p default " if sticky and sticky != "default" else ""


def secure_parent_dir(path: Path) -> None:
    """Chmod ``0o700`` on *path*'s parent, refusing ``/`` and top-level dirs (misresolved HERMES_HOME)."""
    parent = path.parent.resolve()
    if parent == Path("/") or len(parent.parts) < 3:
        return
    # Refuse the install tree: chmod 0700 breaks hermes-user traversal in Docker (UID 10000).
    # A credential file here means HERMES_HOME misresolved; surface it (caused production lockouts).
    # See #25821, #93050.
    if parent == _INSTALL_ROOT or _INSTALL_ROOT in parent.parents:
        import logging

        logging.getLogger(__name__).warning(
            "Not restricting permissions on %s: it is inside the "
            "hermes-agent install directory (%s). Credential files are "
            "normally stored under the hermes home directory instead.", parent, _INSTALL_ROOT,
        )
        return
    with contextlib.suppress(OSError):
        os.chmod(parent, 0o700)


def _norm_home_path(path: str | None) -> str:
    """Return a comparable absolute path string, or ``""`` for empty input."""
    raw = (path or "").strip()
    if not raw:
        return ""
    try:
        return os.path.normcase(os.path.abspath(os.path.expanduser(raw)))
    except Exception:
        return os.path.normcase(raw)


def _profile_home_path(env: dict[str, str] | None = None) -> str | None:
    """Return ``{HERMES_HOME}/home`` when the profile-home directory exists."""
    hermes_home = get_hermes_home_override() or (env or {}).get("HERMES_HOME") or os.getenv("HERMES_HOME")
    if not hermes_home:
        return None
    profile_home = str(_expand_hermes_home(hermes_home) / "home")
    return profile_home if os.path.isdir(profile_home) else None


def _is_profile_home(candidate: str | None, profile_home: str | None) -> bool:
    return bool(candidate and profile_home and _norm_home_path(candidate) == _norm_home_path(profile_home))


def _env_get(env: dict[str, str], key: str, default: str = "") -> str:
    """Stripped *key* from *env*, falling back to the process environment."""
    return str(env.get(key) or os.getenv(key, default)).strip()


def _iter_real_home_candidates(env: dict[str, str] | None = None) -> list[str]:
    """Return likely OS-user home candidates in trust order."""
    env = env or {}
    candidates = [_env_get(env, "HERMES_REAL_HOME"), _env_get(env, "HOME")]
    with contextlib.suppress(Exception):
        import pwd
        candidates.append(pwd.getpwuid(os.getuid()).pw_dir.strip())  # windows-footgun: ok — POSIX-only module inside try/except
    candidates.append(_env_get(env, "USERPROFILE"))
    drive, path = _env_get(env, "HOMEDRIVE"), _env_get(env, "HOMEPATH")
    if drive and path:
        candidates.append(f"{drive}{path}" if path.startswith(("\\", "/")) else os.path.join(drive, path))
    expanded = os.path.expanduser("~")
    if expanded != "~":
        candidates.append(expanded)
    return [c for c in candidates if c]


def get_real_home(env: dict[str, str] | None = None) -> str:
    """The OS user's real home, avoiding the Hermes profile HOME.

    ``HOME`` belongs to the OS account and external CLIs keeping credentials under ``~``; a parent
    already running with ``HOME={HERMES_HOME}/home`` is repaired back when possible.
    """
    profile_home = _profile_home_path(env)
    seen: set[str] = set()
    for candidate in _iter_real_home_candidates(env):
        key = _norm_home_path(candidate)
        if not key or key in seen:
            continue
        seen.add(key)
        if not _is_profile_home(candidate, profile_home):
            return candidate
    import tempfile
    try:
        return tempfile.gettempdir()
    except (RuntimeError, OSError):
        # no HOME/USERPROFILE at all (env-less child on Windows): tempfile cannot expand ``~``
        return "/tmp"  # no-tmp: ok — last-resort fallback for an env with no home; not a write target we choose


_HOME_MODE_ALIASES = {"isolated": "profile", "profile_home": "profile", "profile-home": "profile",
                      "host": "real", "user": "real", "real_home": "real", "real-home": "real"}


def _bound_terminal_home_mode() -> str | None:
    """The bound profile's ``TERMINAL_HOME_MODE``, or ``None`` with no terminal scope bound or a policy
    without the key: a session policy frozen before ``home_mode`` was projected keeps the process value
    it ran with, not ``auto``. A served profile's turn must not read the LAUNCH profile's bridged value
    from ``os.environ`` (#146103). Read through ``sys.modules`` for the same boot-path reason as
    ``get_hermes_home_override``: no scope can be bound before ``terminal_backends.terminal_scope`` is imported."""
    get_terminal_scope = getattr(sys.modules.get("terminal_backends.terminal_scope"), "get_terminal_scope", None)
    policy = get_terminal_scope() if get_terminal_scope is not None else None
    mode = None if policy is None else policy.get("TERMINAL_HOME_MODE")
    return None if mode is None else str(mode).strip() or "auto"


def get_subprocess_home(env: dict[str, str] | None = None) -> str | None:
    """Subprocess ``HOME`` override, or ``None``.

    ``auto``: hosts keep real HOME (repairing a profile-home parent), containers use
    ``{HERMES_HOME}/home``; ``real``: always real HOME; ``profile``: always the profile home.
    """
    env = env or {}
    profile_home = _profile_home_path(env)
    mode = (_bound_terminal_home_mode() or _env_get(env, "TERMINAL_HOME_MODE", "auto")).lower() or "auto"
    mode = _HOME_MODE_ALIASES.get(mode, mode)

    if mode == "profile":
        return profile_home
    real_home = get_real_home(env)
    current_home = _env_get(env, "HOME")
    repaired = real_home if _norm_home_path(real_home) != _norm_home_path(current_home) else None
    if mode == "real":
        return repaired

    if profile_home and is_container():
        return profile_home
    if not current_home or _is_profile_home(current_home, profile_home):
        return repaired
    return None


def apply_subprocess_home_env(env: MutableMapping[str, str]) -> None:
    """Apply Hermes' subprocess HOME contract to *env* in-place: ``HOME``/``HERMES_REAL_HOME``
    per the home mode, and the temp vars re-pointed at ``env["HERMES_HOME"]``'s scratch dir."""
    real_home = get_real_home(env)
    if real_home:
        env["HERMES_REAL_HOME"] = real_home
    home = get_subprocess_home(env)
    if home:
        env["HOME"] = home
    apply_scratch_tmp_env(env)


# --- Scratch dir: Hermes' own temp space, never the system /tmp ---
# System temp is tmpfs on most Linux distros and containers, so browser profiles, PTY probes,
# download spools and every ``tempfile.mkdtemp()`` a Hermes-launched script performs eat RAM
# and vanish on reboot. ``HERMES_HOME/cache/scratch`` is real storage with an IDLE retention:
# an entry lives while anything inside it is still being written and goes 24h after the last
# write anywhere in its subtree. A fixed age was wrong both ways — a directory's own mtime only
# moves when a direct child is added or removed, so a lane writing deep inside a tree looked
# untouched and lost its worktree at the deadline, while finished trees (a 7 GB clone with its
# own venv per campaign lane) sat for three days and filled the disk.
SCRATCH_TMP_ENV_VARS = ("TMPDIR", "TMP", "TEMP")
SCRATCH_DIR_MARKER_ENV = "HERMES_SCRATCH_DIR"
SCRATCH_MAX_IDLE_HOURS = 24
_SCRATCH_PRUNE_STAMP = ".last_prune"
_SCRATCH_PRUNE_INTERVAL_SECONDS = 3600
_scratch_pruned_roots: set[Path] = set()

# AF_UNIX socket paths cap at 104 bytes (macOS) / 108 (Linux). Chrome appends
# ``com.google.Chrome.XXXXXX/SingletonSocket`` (~45) and the code kernel
# ``hermes_rpc_<32 hex>.sock`` (~49) to the temp root, so a root longer than this budget
# makes the bind fail (Chrome: "Socket path too long" at startup).
SOCKET_TMPDIR_MAX_LEN = 50

# EX_CONFIG (sysexits.h): a permanent refusal. systemd parks it (RestartPreventExitStatus), the s6
# finish script maps it to 125, and the Windows task's wscript parent maps it to 0. launchd does not
# park a launcher that exits with it: its exit mapping runs only after the launcher has booted.
# Here, not in gateway.restart, so a launcher whose dependencies cannot load can still use it.
GATEWAY_FATAL_CONFIG_EXIT_CODE = 78


def socket_safe_tmpdir() -> str:
    """Temp root short enough for AF_UNIX sockets. The scratch dir usually fits; macOS
    ``TMPDIR`` never does and a deep profile home may not, so those fall back to the OS
    default root for sockets only (everything else stays in the scratch dir)."""
    import tempfile
    if sys.platform == "darwin":
        return "/tmp"  # no-tmp: ok — AF_UNIX 104-byte socket path limit on darwin
    candidate = tempfile.gettempdir()
    if len(candidate) <= SOCKET_TMPDIR_MAX_LEN or not os.path.isdir("/tmp"):  # no-tmp: ok — probe, not a write target
        return candidate
    return "/tmp"  # no-tmp: ok — AF_UNIX 108-byte socket path limit on Linux


# ---- Launch-only env vars ----
# Only the real launch environment (service unit ``Environment=``, container image, operator
# export) may set these. Every Hermes user-writable layer skips them, so a user ``.env`` or a
# user-configured secret source cannot repoint a deployment bootstrap value. ``HERMES_MANAGED_DIR``
# would void administrator policy at a directory the user controls (#135200); ``HERMES_HOME``
# moves identity, policy and plugin scope wholesale — one write to ``~/.hermes/.env`` would
# otherwise relocate SOUL.md, config.yaml, plugins, skills and cron on the next start (#144685).
# ``GATEWAY_STATUS_REPORT_URL`` turns on gateway status reports to a URL the hosting deployment
# chose (``gateway/status_report``): the launch stamp is its opt-in, so no user-writable layer may
# turn reports on or point them somewhere else. ``HERMES_INSTALL_STATE_DIR`` names the folder a
# launcher gave its process for install state (``pm.environments.named_install_state_dir``): a value
# read from a file after start-up would move every later lock and marker somewhere else.
# Skipped by ``hermes_cli.env_loader._load_dotenv_with_fallback``,
# ``hermes_cli.config.reload_env``, ``agent.secret_sources.registry.apply_all`` (reported as
# ``skipped_protected``) and ``onepassword.apply_onepassword_secrets``; refused by the ``.env``
# writers (``validate_env_var_name_for_write``) and never mirrored by ``_publish_env_value``.
LAUNCH_ONLY_ENV_KEYS = frozenset({"HERMES_MANAGED_DIR", "HERMES_HOME", "GATEWAY_STATUS_REPORT_URL",
                                  "HERMES_INSTALL_STATE_DIR", "HERMES_POOL_CLAIM_SECRET"})


def is_launch_only_env_key(name: str) -> bool:
    """True when ``name`` is a launch-only key in any letter case. Windows env names are
    case-insensitive, so ``hermes_managed_dir=`` in a ``.env`` would set ``HERMES_MANAGED_DIR``;
    folding on POSIX too is harmless (a lowercase name there is a distinct var nothing reads)."""
    return name.upper() in LAUNCH_ONLY_ENV_KEYS


# ---- Managed mode (NixOS declarative config) ----
# Canonical home of "is this install package-manager managed": ``hermes_cli.config`` re-exports
# these, and :func:`apply_secure_dir_policy` below reads them. Lives here because constants
# must stay import-safe from the CLI.
_MANAGED_TRUE_VALUES = ("true", "1", "yes")
# Only the NixOS module ever wrote a bare "true" or an empty marker.
_LEGACY_MANAGED_SYSTEM = "nixos"
# Homebrew is no longer a supported distribution: these markers fall through to git/unknown
# detection instead of blocking config writes.
_IGNORED_MANAGED_VALUES = frozenset({"brew", "homebrew"})
# Explicit opt-out (``HERMES_MANAGED=false``): without this a bool-shaped value became a package
# manager literally named "false" and is_managed() blocked `hermes update` (#12864).
_MANAGED_FALSE_VALUES = frozenset({"false", "0", "no", "off"})


def get_managed_system(home: str | Path | None = None, *, use_process_env: bool = True) -> str | None:
    """Return the package manager owning this install, if any.
    Signals: HERMES_MANAGED env var (systemd service) or a ``.managed`` marker file in
    HERMES_HOME (NixOS activation script — interactive shells don't see the service env).
    An unreadable or empty marker still counts as managed (the legacy NixOS shape).

    ``home`` names the home whose marker file is read, for callers that already resolved it
    (:func:`get_scratch_dir` at boot, before ``--profile`` re-homes the process).
    Defaults to the effective home. Pass ``use_process_env=False`` for another
    profile's file policy: only that home's marker describes its manager."""
    marker = (os.getenv("HERMES_MANAGED", "").strip().lower() or None) if use_process_env else None
    managed_marker = (Path(home) if home is not None else get_hermes_home()) / ".managed"
    if marker is None and managed_marker.exists():
        try:
            marker = managed_marker.read_text(encoding="utf-8", errors="replace").strip().lower()
        except OSError:
            marker = ""
    if marker is None or marker in _IGNORED_MANAGED_VALUES or marker in _MANAGED_FALSE_VALUES:
        return None
    if marker == "" or marker in _MANAGED_TRUE_VALUES:
        return _LEGACY_MANAGED_SYSTEM
    return marker


def _container_or_chmod_skipped() -> bool:
    """Container/chmod-skip detection: the ``HERMES_CONTAINER``/``HERMES_SKIP_CHMOD`` operator
    overrides on top of the canonical :func:`_detect_container` signals (same breadth as
    :func:`is_container` — Docker/Podman/LXC/Kubernetes, cgroup and root-mountinfo). The cached
    :func:`is_container` itself is deliberately avoided: it ignores these env overrides and is
    computed only once per process, so tests could not flip it. Volume-mounted config is not
    forced to owner-only in containers: gateway and dashboard may run as different UIDs, or
    the mount itself needs broader permissions."""
    if os.environ.get("HERMES_CONTAINER") or os.environ.get("HERMES_SKIP_CHMOD"):
        return True
    return _detect_container()


def _resolve_hermes_uid_gid() -> tuple[int | None, int | None]:
    """Read HERMES_UID / HERMES_GID (set by Docker deployments); (None, None) if unset/invalid/Windows.
    The entrypoint chowns HERMES_HOME once, but subdirs created at runtime (``profiles/<name>/``)
    need the same chown or they land root:root and block later uid-mapped workers.

    Docker containers running Hermes commonly set these to map the in-container user to a host user so
    volume-mounted state files end up with the right ownership. See #34107.
    """
    if sys.platform == "win32":
        return None, None

    def _env_int(name: str) -> int | None:
        try:
            return int(os.environ.get(name, "").strip() or None)
        except (TypeError, ValueError):
            return None

    return _env_int("HERMES_UID"), _env_int("HERMES_GID")


def _chown_to_hermes_uid(path) -> None:
    """Chown ``path`` to ``HERMES_UID:HERMES_GID`` when set; EPERM/ENOENT are non-fatal (the
    entrypoint's startup chown -R fixes ownership on the next restart).

    Used by :func:`apply_secure_dir_policy` to keep ownership consistent across all directories
    created by ``ensure_hermes_home`` on Docker deployments. See #34107.
    """
    uid, gid = _resolve_hermes_uid_gid()
    if uid is None and gid is None:
        return
    try:
        os.chown(path, uid if uid is not None else -1, gid if gid is not None else -1)
    except (OSError, AttributeError, NotImplementedError):
        pass


def apply_secure_dir_policy(path, *, home: str | Path | None = None) -> None:
    """Apply the canonical Hermes home-directory permission policy to *path*.

    Owner-only ``0700`` by default, but the operator's explicit and managed sharing choices
    win (#117347): managed installs are left exactly as the package manager / activation
    script set them (#77579); in a container only an explicit ``HERMES_HOME_MODE`` is applied
    (a bind-mounted data dir is often shared with sibling containers, #10757); elsewhere
    ``HERMES_HOME_MODE`` (e.g. ``0701``, ``2770``) is passed to the host's ``chmod``. Special
    bits may be cleared by the host filesystem (macOS commonly clears setgid on directories
    whose group the caller does not belong to). ``HERMES_UID`` / ``HERMES_GID`` ownership is
    applied when those env vars are set (#34107).

    ``home`` (keyword-only: both arguments are path-likes) names the home whose managed-mode
    marker is read, for callers that already resolved it; without it the effective home is
    consulted.

    Import-safe twin of ``hermes_cli.config._secure_dir`` (which delegates here), so callers
    outside the CLI package — like :func:`get_scratch_dir` — share one policy implementation.
    """
    if get_managed_system(home) is not None:
        return
    explicit_mode = os.environ.get("HERMES_HOME_MODE", "").strip()
    # Cron checks these directories every cycle. When the requested mode already matches and
    # no ownership override applies, skip both container detection and the redundant chmod.
    if not explicit_mode and _resolve_hermes_uid_gid() == (None, None):
        try:
            if stat.S_IMODE(os.stat(path).st_mode) == 0o700:
                return
        except OSError:
            pass
    if _container_or_chmod_skipped() and not explicit_mode:
        _chown_to_hermes_uid(path)
        return
    try:
        mode = int(explicit_mode or "700", 8)
    except ValueError:
        mode = 0o700
    try:
        os.chmod(path, mode)
    except (OSError, NotImplementedError):
        pass
    _chown_to_hermes_uid(path)


def ensure_private_store(path: str | Path, *, home: str | Path | None = None) -> int:
    """Create *path* (parents too) as an owner-only ``0700`` credential store and return the
    ``subprocess`` ``umask`` for a child that writes secrets into it: ``0o077``, so files the child
    creates land ``0600`` (a child's own ``writeFile`` takes the process umask, which this caller
    cannot otherwise reach). An existing store is tightened too: files written before this policy
    keep their mode, so the directory is what closes them off.

    Managed installs (group-share by design, #77579) and containers / ``HERMES_SKIP_CHMOD``
    (mounts shared across UIDs) keep the inherited modes and get ``-1`` (inherit the umask): the
    carve-outs ``hermes_cli.config._secure_file`` makes. ``HERMES_HOME_MODE`` is not applied: it
    opens the home for traversal to a served subdirectory, never to a credential store.
    """
    from hermes_dir_acl import make_user_dir

    private = get_managed_system(home) is None and not _container_or_chmod_skipped()
    target = make_user_dir(path, mode=0o700 if private else 0o777, parents=True, exist_ok=True)
    if not private:
        return -1
    with contextlib.suppress(OSError, NotImplementedError):
        os.chmod(target, 0o700)
    return 0o077


def get_scratch_dir(home: str | Path | None = None, *, prune: bool = True) -> Path:
    """``<home>/cache/scratch`` (created, owner-only); *home* defaults to the active Hermes home.

    Every Hermes process and child gets ``TMPDIR``/``TMP``/``TEMP`` pointed here at boot (see
    :func:`export_scratch_tmp_env`), so ``tempfile`` defaults land here without call sites
    knowing. Each scratch root's idle entries (idle for ``SCRATCH_MAX_IDLE_HOURS``) are pruned at
    most once per hour across processes (stamp file), and a process asks at most once per root
    it has handed a pass off for, so a fan-out of children stays cheap. A process that outlives
    the hour (the gateway) re-asks :func:`prune_scratch_dir_if_due` for every root it serves.
    The pass itself runs in a detached child process (``hermes_constants_scratch_detach``): the
    directory is created and permissioned before this returns, no caller (the boot hook
    included) waits on the idle scan or the ``rmtree`` of a multi-GB entry, and the pass still
    finishes when the caller is a ``hermes`` command that exits a moment later.

    Permissions follow :func:`apply_secure_dir_policy`, so an explicit ``HERMES_HOME_MODE`` or
    a managed/shared home is honored instead of a blanket ``0700`` (#117347).
    """
    base = Path(home) if home is not None else get_hermes_home()
    scratch = base / "cache" / "scratch"
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            # The caller's home decides the policy: re-reading the effective home here would
            # warn about a profile the CLI has not switched to yet (boot scratch setup).
            apply_secure_dir_policy(scratch, home=base)
    except OSError:
        pass
    if prune:
        _prune_scratch_dir_once(scratch)
    return scratch


def prune_scratch_dir(scratch: Path | None = None, max_idle_hours: float = SCRATCH_MAX_IDLE_HOURS) -> int:
    """Delete top-level scratch entries with no write anywhere in their subtree for
    *max_idle_hours*, reaping processes and git worktree registrations rooted in them
    first (``hermes_constants_scratch``); return the count removed. Each removal, each
    kill and each entry rescued mid-prune is recorded in ``<home>/logs/scratch-prune.log``
    (*scratch* is ``<home>/cache/scratch``)."""
    from hermes_constants_scratch import prune_idle_entries

    root = scratch if scratch is not None else get_scratch_dir(prune=False)
    log_file = root.parent.parent / "logs" / "scratch-prune.log"
    return prune_idle_entries(root, max_idle_hours, frozenset({_SCRATCH_PRUNE_STAMP}), log_file)


def prune_scratch_dir_if_due(scratch: Path, *, running_service: bool = False) -> bool:
    """Start the detached idle prune of *scratch* when its hourly stamp has lapsed; True when a
    pass was handed off.

    The one place that decides "is this root due, stamp it, start the pass". The boot hook and
    every :func:`get_scratch_dir` caller reach it through the once-per-root gate below; a process
    that outlives the hour (gateway housekeeping) calls it for each root it serves. The caller
    names the root: nothing here resolves a home, so it is safe on a thread that carries no
    profile scope. A stamp that cannot be read is due; one that cannot be written starts nothing.

    *running_service* says who collects the pass when it ends (``spawn_prune``): a caller that
    stays up as itself passes True and keeps the pass as its child; the default is a process that
    is still booting and may replace itself, whose pass is handed to init.
    """
    import time
    stamp = scratch / _SCRATCH_PRUNE_STAMP
    try:
        if time.time() - stamp.stat().st_mtime < _SCRATCH_PRUNE_INTERVAL_SECONDS:
            return False
    except OSError:
        pass
    started = False
    with contextlib.suppress(Exception):
        stamp.touch()
        from hermes_constants_scratch_detach import spawn_prune

        spawn_prune(scratch, running_service=running_service)
        started = True
    return started


def _prune_scratch_dir_once(scratch: Path) -> None:
    # Per resolved root, never per process: a CLI that boots on the default home and then
    # re-homes to ``--profile``, or a gateway serving many homes, owes each root its own pass.
    # A root is recorded only once a pass was handed off, so a first call that lands inside
    # the stamped hour (a restart minutes after a prune) does not spend the root's chance.
    root = scratch.resolve()
    if root not in _scratch_pruned_roots and prune_scratch_dir_if_due(scratch):
        _scratch_pruned_roots.add(root)


def scratch_dir_usage_bytes(scratch: Path | None = None) -> int:
    """Total bytes under the scratch dir (for ``hermes doctor``); 0 when unreadable."""
    root = scratch if scratch is not None else get_scratch_dir(prune=False)
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, onerror=lambda _e: None):
        for name in filenames:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(dirpath, name)).st_size
    return total


# --- Session-scoped scratch lanes ---
# One shared scratch dir cannot attribute a file to the session that wrote it, and concurrent
# sessions contend on the same lane (a runaway writer fills it for everyone, and a snapshot or a
# cleanup that touches one session's temp tree touches them all).  When a session id is bound,
# the scratch dir -- and the ``TMPDIR`` that follows it -- is therefore scoped to
# ``<scratch>/session-<id>/``.  Lanes are ordinary top-level entries, so the idle pruning above
# reclaims them individually without knowing about this module.
SCRATCH_SESSION_PREFIX = "session-"
# Escape hatch: any of these values in HERMES_SCRATCH_SCOPE restores the shared, unscoped lane
# (operators who script against one fixed temp dir, and the multi-session-lane workflows above).
HERMES_SCRATCH_SCOPE_ENV = "HERMES_SCRATCH_SCOPE"
_SCRATCH_SCOPE_SHARED_VALUES = frozenset({"shared", "flat", "off", "0", "false", "no"})
# Component budget: session ids are already filesystem-safe, but an imported/custom id must
# never escape the scratch root, and a deep home still has to leave room for AF_UNIX sockets.
_SCRATCH_SESSION_COMPONENT_MAX = 64
# Hex chars of a stable hash of the ORIGINAL session id, appended to the readable prefix so two
# distinct ids can never sanitize onto the same lane (lossy separator replacement and truncation
# used to fuse ``a/b`` with ``a_b``, and two long ids sharing the first 64 chars).
_SCRATCH_SESSION_HASH_LENGTH = 10


def scratch_scope_is_shared() -> bool:
    """True when ``HERMES_SCRATCH_SCOPE`` asks for the unscoped, shared scratch dir."""
    return os.environ.get(HERMES_SCRATCH_SCOPE_ENV, "").strip().lower() in _SCRATCH_SCOPE_SHARED_VALUES


def scratch_session_id() -> str | None:
    """Session id this process is serving, or ``None`` when no session is bound.

    On an engaged gateway host the task-local ContextVar is authoritative: an unset var means
    "no session in THIS task", so the shared scratch dir is used instead of borrowing the
    process env mirror (last-writer-wins, may belong to a concurrent session).  A plain
    CLI/cron process (context module unavailable or never engaged) falls back to the env
    mirror.  ``None`` means "no session": callers then use the shared scratch dir rather than
    guessing one.
    """
    try:
        from gateway.session_context import (get_session_env, session_context_engaged,
                                              _SESSION_ID, _UNSET)
        if session_context_engaged():
            # Engaged gateway: only a bound task-local session counts.  An unset var is "no
            # session in THIS task" and must NOT borrow the env mirror.
            bound = _SESSION_ID.get()
            if bound is _UNSET:
                return None
            return (bound or "").strip() or None
        bound = get_session_env("HERMES_SESSION_ID", "")
    except Exception:  # CLI/cron without the gateway context module
        bound = os.environ.get("HERMES_SESSION_ID", "")
    return (bound or "").strip() or None


def _session_context_engaged() -> bool:
    """True when the gateway session-context module is present AND engaged.

    A plain CLI/cron process never engages it, so the env mirror (and a child env's explicit
    ``HERMES_SESSION_ID``) remains authoritative there.  On an engaged host the task-local
    ContextVar is the only trustworthy source — see :func:`scratch_session_id`.
    """
    try:
        from gateway.session_context import session_context_engaged
        return bool(session_context_engaged())
    except Exception:  # CLI/cron without the gateway context module
        return False


def _scratch_session_component(session_id: str) -> str:
    """Filesystem-safe directory component for *session_id* (never empty, never a path).

    Two distinct ids can never sanitize onto the same lane: the readable sanitized prefix is
    kept, then a short stable hash of the *original* id is appended.  The hash is what defeats
    the three lossy-sanitizer collisions -- ``a/b`` vs ``a_b`` fuse during separator
    replacement, two long ids sharing the first 64 chars fuse under truncation, and ids that
    sanitize to nothing all fell back to ``session``.  Total length stays inside
    :data:`_SCRATCH_SESSION_COMPONENT_MAX` (``54 + 1 + 10`` for the longest prefix).
    """
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", session_id).strip("._-")
    prefix = cleaned[:_SCRATCH_SESSION_COMPONENT_MAX - 1 - _SCRATCH_SESSION_HASH_LENGTH] or "session"
    suffix = hashlib.sha256(session_id.encode("utf-8", errors="surrogatepass")).hexdigest()[: _SCRATCH_SESSION_HASH_LENGTH]
    return f"{prefix}-{suffix}"


def session_scratch_dir(home: str | Path | None = None, session_id: str | None = None,
                        *, create: bool = True) -> Path | None:
    """``<scratch>/session-<id>`` for the bound (or given) session, else ``None``.

    ``None`` -- no session bound, or ``HERMES_SCRATCH_SCOPE=shared`` -- leaves every caller on the
    shared scratch dir, which is also what an unscoped CLI/cron keeps doing.  The lane is created
    on demand; a lane we cannot create is not reported (the caller falls back to the shared dir).
    """
    if scratch_scope_is_shared():
        return None
    sid = (session_id or "").strip() or scratch_session_id()
    if not sid:
        return None
    lane = get_scratch_dir(home, prune=False) / (SCRATCH_SESSION_PREFIX + _scratch_session_component(sid))
    if create:
        try:
            lane.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
    return lane


def is_scratch_path(path: object) -> bool:
    """True when *path* is the scratch root or anything inside it (never raises).

    Used to keep Hermes' own temp tree out of filesystem checkpoints: the prompt sends the model
    here, so a snapshot of this tree is a snapshot of throwaway files.
    """
    try:
        resolved = Path(str(path)).expanduser().resolve()
        root = get_scratch_dir(prune=False).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    return resolved == root or root in resolved.parents


def apply_scratch_tmp_env(env: MutableMapping[str, str]) -> bool:
    """Point ``TMPDIR``/``TMP``/``TEMP`` in *env* at the scratch dir of ``env["HERMES_HOME"]``.

    A temp var the user (or the OS: macOS ``/var/folders``, Windows ``%TEMP%``) set is
    respected and nothing changes. A value Hermes itself exported earlier — recognisable
    because it equals ``HERMES_SCRATCH_DIR`` — is re-derived, so a child running under another
    profile's home gets that home's scratch dir rather than its parent's.  The session whose
    lane is used is the task-local one (see :func:`scratch_session_id`): the gateway's
    ``os.environ`` mirror is last-writer-wins and may belong to a concurrent session, so a
    child env copied from it must not be trusted as the session source; only a plain
    CLI/cron process with no bound session falls back to the child env's explicit
    ``HERMES_SESSION_ID``.  Everything a session's tools drop in ``$TMPDIR`` therefore stays
    on the same lane the prompt advertises (see :func:`session_scratch_dir`).  Note this
    re-derives the CHILD env only: this (host) process keeps whatever ``tempfile`` cached at
    bootstrap — usually the shared root — and never silently follows a later session binding.
    Returns True when the vars were (re)written.
    """
    ours = env.get(SCRATCH_DIR_MARKER_ENV, "")
    for key in SCRATCH_TMP_ENV_VARS:
        value = env.get(key, "").strip()
        if value and value != ours:
            return False
    home = env.get("HERMES_HOME", "").strip()
    try:
        base = _expand_hermes_home(home) if home else get_process_hermes_home()
        # The task-local session (ContextVar-first, env mirror as CLI/cron fallback) is
        # authoritative: the child env is usually a copy of os.environ, whose HERMES_SESSION_ID
        # mirror is last-writer-wins and can belong to a concurrent gateway session.  When the
        # gateway is engaged but THIS task has no bound session (ContextVar unset) even the
        # child env's explicit id must not be borrowed — the child stays on the shared root.
        session = scratch_session_id()
        if not session and not _session_context_engaged():
            session = (env.get("HERMES_SESSION_ID", "") or "").strip() or None
        lane = session_scratch_dir(base, session) if session else None
        scratch = str(lane if lane is not None else get_scratch_dir(base))
    except (RuntimeError, OSError):
        # No HERMES_HOME and no resolvable user home (a child env built from nothing on
        # Windows): there is no scratch dir to point at; the child keeps the OS default.
        return False
    for key in SCRATCH_TMP_ENV_VARS:
        env[key] = scratch
    env[SCRATCH_DIR_MARKER_ENV] = scratch
    return True


def export_scratch_tmp_env() -> bool:
    """Boot hook: apply :func:`apply_scratch_tmp_env` to this process and reset ``tempfile``'s
    cached default so ``tempfile.gettempdir()`` follows. Call again after anything that
    re-homes the process (``--profile`` resolution); a user-set temp var is never overridden,
    and a scratch dir the home already has is offered its hourly prune either way (POSIX only).
    The export is frozen for THIS process (its ``tempfile`` keeps the bootstrap value, usually
    the shared root); every later child env re-derives the task-local session's lane via
    :func:`apply_scratch_tmp_env`."""
    changed = apply_scratch_tmp_env(os.environ)
    if changed:
        import tempfile
        tempfile.tempdir = None
    elif sys.platform != "win32":
        # A temp var the user or the OS already set is left alone (macOS exports TMPDIR to every
        # process), so the scratch dir was never asked for above, and nothing else on the boot
        # path asks for it. Hermes still works in it (the system prompt names it), so an existing
        # one gets its prune here; a home without one is not touched.
        # Not on Windows, where every process lands in this branch (the OS always sets TEMP): a
        # pass holds a file in the home while it runs, and Windows then refuses to rename or
        # delete that home. A helper booted for a profile (plugin host, profile hook) is often
        # followed at once by exactly that. Sessions and the gateway still prune there.
        with contextlib.suppress(RuntimeError, OSError):
            scratch = get_process_hermes_home() / "cache" / "scratch"
            if scratch.is_dir():
                _prune_scratch_dir_once(scratch)
    return changed


VALID_REASONING_EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent")


def parse_reasoning_effort(effort) -> dict | None:
    """Parse a reasoning effort level into a config dict.

    ``None`` for empty/unrecognized input (caller uses the default); ``{"enabled": False}`` for
    "none"/"false"/"disabled"/YAML False — ``reasoning_effort: false`` must mean disabled.

    The dict form ``{"enabled": true, "effort": "<level>"}`` passes ``effort`` through verbatim so
    providers with bespoke thinking tiers (``fast``/``thinking`` relays) can be asked for their real
    level; bare strings stay strict so a typo like ``hgih`` never reaches the wire. The wire layer
    already tolerates unknown names (``agent.reasoning_effort.clamp_effort``).
    """
    if effort is None or effort is True:
        return None
    if isinstance(effort, dict):
        if effort.get("enabled", True) is False:
            return {"enabled": False}
        # ``or ""``: a falsy effort (0/False) is "no level", never the string "0" on the wire.
        level = str(effort.get("effort") or "").strip()
        return {"enabled": True, "effort": level} if level else None
    effort = str(effort).strip().lower()  # False -> "false" -> disabled; "" matches neither set
    if effort in {"none", "false", "disabled"}:
        return {"enabled": False}
    if effort in VALID_REASONING_EFFORTS:
        return {"enabled": True, "effort": effort}
    return None


def _canonical_model_variants(model: str) -> list[str]:
    """Spelling variants for tolerant override matching, exact first, deduped in order.

    Dot/dash recovery runs on EACH base form so ``x-4.5``, ``x-4-5`` and ``x.4.5`` share one variant set.
    """
    _dash_to_dot = lambda s: re.sub(r'(\d)-(\d)', r'\1.\2', s)
    _dot_to_dash = lambda s: re.sub(r'(\d)\.(\d)', r'\1-\2', s)
    seen: set[str] = set()
    variants: list[str] = []

    def _add(*values):
        for v in values:
            if v and v not in seen:
                seen.add(v)
                variants.append(v)

    def _add_with_derivatives(s):
        dashed, dotted = s.replace('.', '-'), s.replace('-', '.')
        _add(s, dashed, dotted, _dash_to_dot(s), _dot_to_dash(s), _dash_to_dot(dashed), _dot_to_dash(dotted))
    _add_with_derivatives(model)
    parts = model.split('/')
    if len(parts) >= 2:  # bare model (strip provider/aggregator prefix)
        _add_with_derivatives(parts[-1])
    if len(parts) >= 3:  # strip aggregator only: "openrouter/anthropic/x" → "anthropic/x"
        _add_with_derivatives('/'.join(parts[1:]))
    known_providers = (
        'anthropic', 'openai', 'google', 'openrouter', 'groq', 'mistral',
        'xai', 'cohere', 'perplexity', 'together', 'fireworks', 'deepseek',
    )
    for v in [v for v in variants if '/' not in v]:
        _add(*(f"{provider}/{v}" for provider in known_providers))
    known_aggregators = ('openrouter', 'opencode', 'fireworks', 'groq', 'together')
    for v in [v for v in variants if v.count('/') == 1]:
        _add(*(f"{agg}/{v}" for agg in known_aggregators))
    return variants


def resolve_per_model_reasoning_effort(model: str, overrides: dict | None) -> dict | None:
    """Per-model reasoning_effort override with spelling tolerance; first non-None parse wins.

    Order: exact → dots↔dashes → provider stripped → aggregator stripped → known prefixes added →
    reverse lookup of prefixed keys whose stripped forms match (custom provider slugs are not
    enumerable, so a key like ``ollama-local/qwen3.6:27b`` must still match the bare
    ``qwen3.6:27b`` model string a fallback swap feeds after stripping the prefix).
    """
    if not overrides or not isinstance(overrides, dict) or not model:
        return None
    variants = _canonical_model_variants(model)
    for variant in variants:
        if variant in overrides:
            result = parse_reasoning_effort(overrides[variant])
            if result is not None:
                return result
    # Reverse lookup: the key may carry a custom-provider prefix the model string lost
    # (fallback entries and custom-provider resolution feed the bare slug, while the
    # documented key spelling keeps the ``provider/model`` form). Direct and variant
    # matches above still win, so provider-qualified keys stay most specific.
    variant_set = set(variants)
    for key, raw in overrides.items():
        if not isinstance(key, str) or "/" not in key:
            continue
        parts = key.split("/")
        key_forms = _canonical_model_variants(parts[-1])
        if len(parts) >= 3:
            key_forms += _canonical_model_variants("/".join(parts[1:]))
        if any(form in variant_set for form in key_forms):
            result = parse_reasoning_effort(raw)
            if result is not None:
                return result
    return None


def resolve_per_model_provider_routing(model: str, models: dict | None) -> dict:
    """``provider_routing.models.<id>`` entry for *model*, spelling-tolerant like
    ``reasoning_overrides``; ``{}`` when none matches. Only the keys a user sets per model
    are returned so unset ones fall through to the flat ``provider_routing`` values."""
    if not model or not isinstance(models, dict):
        return {}
    for variant in _canonical_model_variants(model):
        entry = models.get(variant)
        if isinstance(entry, dict):
            return entry
    return {}


def resolve_reasoning_config(cfg: dict | None, model: str = "") -> dict | None:
    """Effective reasoning config for *model*: per-model override, then global ``agent.reasoning_effort``.

    Single chokepoint for every surface (CLI, gateway, TUI, cron, ``/model``, fallback activation).
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    agent_cfg = cfg.get("agent") if isinstance(cfg.get("agent"), dict) else {}

    if not model:
        model_cfg = cfg.get("model")
        if isinstance(model_cfg, dict):
            model_cfg = model_cfg.get("default") or model_cfg.get("model") or ""
        model = model_cfg.strip() if isinstance(model_cfg, str) else ""
    per_model = resolve_per_model_reasoning_effort(model, agent_cfg.get("reasoning_overrides") or {})
    if per_model is not None:
        return per_model

    # Keep the raw value: ``or ""`` would turn a YAML False into "" and silently re-enable thinking.
    effort = agent_cfg.get("reasoning_effort", "")
    result = parse_reasoning_effort(effort)
    if effort and str(effort).strip() and result is None:
        import logging
        logging.getLogger(__name__).warning("Unknown reasoning_effort '%s', using default (medium)", effort)
    return result


def is_termux() -> bool:
    """Delegate Termux detection without making the bootstrap constants module depend on the full package."""
    from hermes_platform.host.runtime import is_termux as detect

    return detect()


def is_wsl() -> bool:
    """Delegate WSL detection without making the bootstrap constants module depend on the full package."""
    from hermes_platform.host.runtime import is_wsl as detect

    return detect()


def is_container() -> bool:
    """Delegate container detection without making the bootstrap constants module depend on the full package."""
    from hermes_platform.host.runtime import is_container as detect

    return detect()


def _detect_container() -> bool:
    """Keep the historical test seam while delegating canonical detection."""
    from hermes_platform.host.runtime import _detect_container as detect

    return detect()


def windows_path_to_wsl(path: str) -> str | None:
    """Convert a Windows drive path (``C:\\...``) to its ``/mnt/<drive>/...`` form."""
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", str(path or "").strip())
    return f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}" if match else None


def wsl_unc_path_to_posix(path: str) -> str | None:
    """Convert a ``\\\\wsl.localhost\\<distro>\\...`` (or legacy ``\\\\wsl$``) UNC path to POSIX."""
    normalized = str(path or "").strip().replace("/", "\\")
    match = re.match(r"^\\\\wsl(?:\.localhost|\$)\\[^\\]+\\(.*)$", normalized, re.IGNORECASE)
    return "/" + match.group(1).replace("\\", "/") if match else None


def translate_cwd_for_wsl_backend(cwd: str) -> str:
    """Map a Windows-host cwd (drive path or ``\\\\wsl.localhost\\`` UNC) to POSIX when Hermes runs in WSL.

    No-op off WSL and for paths already POSIX.
    """
    if not is_wsl():
        return cwd
    for translator in (wsl_unc_path_to_posix, windows_path_to_wsl):
        translated = translator(cwd)
        if translated is not None:
            return translated
    return cwd


def get_config_path() -> Path:
    """Return the path to ``config.yaml`` under HERMES_HOME."""
    return get_hermes_home() / "config.yaml"


def get_skills_dir() -> Path:
    """Return the path to the skills directory under HERMES_HOME."""
    return get_hermes_home() / "skills"


def get_env_path() -> Path:
    """Return the path to the ``.env`` file under HERMES_HOME."""
    return get_hermes_home() / ".env"


def apply_ipv4_preference(force: bool = False) -> None:
    """Monkey-patch ``socket.getaddrinfo`` to prefer IPv4 when *force* is True.

    Broken-IPv6 hosts hang on AAAA for the full TCP timeout; ``AF_UNSPEC`` resolves as ``AF_INET``,
    falling back to full resolution when no A record exists (pure-IPv6 hosts still work).
    """
    if not force:
        return

    import socket

    if getattr(socket.getaddrinfo, "_hermes_ipv4_patched", False):
        return
    _original_getaddrinfo = socket.getaddrinfo

    def _ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if family == 0:  # AF_UNSPEC — caller didn't request a specific family
            try:
                return _original_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
            except socket.gaierror:  # no A record — pure-IPv6 host
                return _original_getaddrinfo(host, port, family, type, proto, flags)
        return _original_getaddrinfo(host, port, family, type, proto, flags)
    _ipv4_getaddrinfo._hermes_ipv4_patched = True  # type: ignore[attr-defined]
    socket_mod: Any = socket
    socket_mod.getaddrinfo = _ipv4_getaddrinfo


PARTIAL_STREAM_STUB_ID = "partial-stream-stub"
FINISH_REASON_LENGTH = "length"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"

# OpenRouter request-time routing variants (docs: guides/routing/model-variants).
# These suffixes are per-request routing modifiers valid on ANY model id —
# ":nitro" sorts the endpoint pool by throughput and admits priority-tier
# endpoints, ":floor" sorts by price and admits flex-tier endpoints, ":exacto"
# applies quality-first provider sorting, ":online" attaches the web plugin.
# They are never separate catalog entries: /models lists only the base id, so
# every catalog lookup must key on the BASE while the suffixed id stays on the
# wire.
# NOT in this set: ":free", ":batch", ":thinking", ":extended" — those ARE
# distinct catalog SKUs with their own /models entries (and their own context
# windows), so stripping them would resolve the wrong window.
OPENROUTER_VARIANT_SUFFIXES: frozenset[str] = frozenset(
    {"nitro", "floor", "exacto", "online"}
)


def openrouter_variant_base(model_id: str) -> str | None:
    """Return the base model id when ``model_id`` carries a recognized
    OpenRouter routing-variant suffix (e.g. ``x-ai/grok-4:nitro`` →
    ``x-ai/grok-4``), else ``None``.

    Lives here rather than in ``hermes_cli.models`` so the metadata layer
    (``agent.model_metadata``) can share one definition without importing the
    CLI — this module is dependency-free by contract.

    >>> openrouter_variant_base("x-ai/grok-4:nitro")
    'x-ai/grok-4'
    >>> openrouter_variant_base("x-ai/grok-4:free") is None
    True
    >>> openrouter_variant_base("x-ai/grok-4") is None
    True
    """
    base, sep, suffix = (model_id or "").rpartition(":")
    if not sep or not base:
        return None
    if suffix.lower() in OPENROUTER_VARIANT_SUFFIXES:
        return base
    return None


AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"


def venv_bin_dir(venv_dir, *, windows: bool | None = None) -> Path:
    """Frozen updater surface: pre-PM updaters import this name; pm.environments owns it."""
    from pm.environments import venv_bin_dir as resolve

    return resolve(venv_dir, windows=windows)


def project_venv_dir(project_root) -> Path | None:
    """The project's ``venv`` or ``.venv`` dir when one exists (``uv venv`` defaults to ``.venv``);
    for an install whose interpreter lives outside the checkout, the running interpreter's venv.

    ``uv venv`` defaults to ``.venv`` while our installers create ``venv``, so both layouts are in the wild.
    Call sites that only knew about ``venv`` silently no-oped on a ``.venv`` install — that is how the
    Windows shim-lock preflight skipped itself entirely (#79542). ``venv`` wins when both exist, matching
    what the installers write.

    Installers that keep the interpreter out of the checkout (``$HERMES_HOME/venvs/<name>``, the layout the
    shipped Windows launchers assume) have neither, and the ``project_venv_dir(root) or root / "venv"``
    idiom those call sites share then handed ``uv`` a ``VIRTUAL_ENV`` that does not exist: that one invented
    path skipped the import probe, reclassified every ``hermes tools`` dependency as missing and failed the
    reinstall with interpreter errors (#116148). The interpreter running this module is the only truthful
    answer to "which venv is live", so fall back to it — but only for the checkout it was loaded from. A
    foreign root (test temp dir, another clone) still resolves to ``None``: handing it someone else's venv
    would point the callers' writes at the wrong environment.
    """
    root = Path(project_root)
    in_tree = next((root / n for n in ("venv", ".venv") if (root / n).is_dir()), None)
    if in_tree is not None:
        return in_tree
    # Out-of-tree install: the path is real by construction (never invented), and non-venv installs
    # keep today's ``None`` so the ``or root / "venv"`` fallback cannot install into a base interpreter.
    running = Path(sys.prefix)
    if (Path(__file__).resolve().parent == root.resolve()
            and sys.prefix != sys.base_prefix
            and venv_python_path(running).is_file()
            and _venv_installs_checkout(running, root)):
        return running
    return None


def _venv_installs_checkout(venv: Path, root: Path) -> bool:
    """Is *venv*'s own ``hermes-agent`` installed from *root*?

    Where this module was loaded from does not answer that: ``PYTHONPATH=<checkout>
    <other install>/bin/python`` runs one checkout's code on another install's interpreter,
    and adopting that venv made a dev checkout's update rewrite the Desktop install's venv
    into an editable install of the dev tree. Every install of a checkout into a venv
    (installers, ``uv sync``) records the source tree in ``direct_url.json``.
    """
    import json
    from importlib.metadata import distributions
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    from pm.environments import site_packages

    for dist in distributions(name="hermes-agent", path=[str(site_packages(venv))]):
        try:
            raw = dist.read_text("direct_url.json")  # windows-footgun: ok — importlib.metadata API, reads utf-8, no encoding=
            url = json.loads(raw or "{}").get("url", "")
        except ValueError:
            continue
        if url.startswith("file:") and Path(url2pathname(urlparse(url).path)).resolve() == root.resolve():
            return True
    return False


def venv_python_path(venv_dir, *, windows: bool | None = None) -> Path:
    """Frozen updater surface: pre-PM updaters import this name; pm.environments owns it."""
    from pm.environments import venv_python

    return venv_python(venv_dir, windows=windows)


# First-party roots: an ImportError naming one means our own tree is inconsistent. The
# update post-probe shares this set so the guard that BLOCKS and the hint that EXPLAINS agree.
FIRST_PARTY_MODULE_ROOTS = frozenset({
    "agent", "acp_adapter", "cli", "cron", "gateway", "model_tools", "plugins",
    "providers", "tools", "browser", "speech", "approval", "bots", "terminal_backends", "toolsets", "run_agent", "tui_gateway", "utils", "hermes_agent",
})


def is_first_party_module(name: str | None) -> bool:
    """True when *name* ships with Hermes (exact first segment; ``startswith`` would claim ``agentops``)."""
    root = str(name).split(".")[0] if name else ""
    return bool(root) and (root in FIRST_PARTY_MODULE_ROOTS or root.startswith("hermes_"))


def partial_update_hint(exc: BaseException) -> list[str]:
    """Recovery guidance lines when *exc* looks like a half-updated tree, else ``[]``."""
    # A missing third-party dep (bad venv, missing extra) is a different problem.
    if (not isinstance(exc, ImportError) or isinstance(exc, ModuleNotFoundError)
            or not is_first_party_module(getattr(exc, "name", None))):
        return []
    return [
        "",
        "This looks like a partially-updated install: one module was refreshed "
        "and a related one was not.",
        "Re-run the update to bring the whole tree to the same version:",
        "    hermes update",
        "If that also fails, reinstall: https://hermes-agent.nousresearch.com",
    ]


def emit_partial_update_hint(exc: BaseException, *, file=None) -> bool:
    """Print recovery guidance for a half-updated tree."""
    lines = partial_update_hint(exc)
    if not lines:
        return False
    for line in (f"Error: {exc}", *lines):
        print(line, file=sys.stderr if file is None else file)
    return True


def normalize_scope(scope: str | Path | None) -> str | None:
    """Normalize a WRITE-side registry scope key, preserving ``None``.

    Two different contracts live on the same registries — do not unify them:

    * **Write / slot paths** (``register_*``, ``snapshot_registration``,
      ``restore_registration``, tool-registry slot lookup): ``None`` means
      the process-global layer and must stay ``None``. Use this function.
    * **Read paths** (``list_providers``, ``get_provider``): ``None`` means
      "the active home's scope" and must go through :func:`hermes_home_key`
      (falsy input resolves to the active default home). Using this
      function there hides every scoped registration — the exact bug
      fixed after e66a627aa5.

    Both normalize non-None values identically (resolved absolute path,
    normcase on Windows) so writes and reads agree on the key.
    """
    return hermes_home_key(scope) if scope is not None else None

