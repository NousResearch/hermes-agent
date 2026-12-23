"""The release's home initialization policy (`ensure_hermes_home`), shared by home-ensure and stock-persona.

`ensure_hermes_home` runs on every config load of every surface, for the home the process serves
(v2026.8.3 hermes_cli/config.py:867-914; v1.0.2 hermes_cli/config.py:553-567 and
hermes_cli/config_home.py:58-82). One walk ensures the home and its subdirectories in a fixed
order, then seeds SOUL.md. The catalogue splits the walk into two passes (home-ensure for the
directories, stock-persona for SOUL.md); both read the same switches through this module.

Inputs: the home's own `.managed` marker and the profile tombstone (installation data); the
subdirectory tuple (release constant); `HERMES_MANAGED`, `HERMES_HOME_MODE`, `HERMES_CONTAINER`,
`HERMES_SKIP_CHMOD`, `HERMES_UID`, `HERMES_GID`, `KUBERNETES_SERVICE_HOST`, the container marker
files, the umask and the platform (machine facts, read only through `Machine`).
"""

from dataclasses import dataclass, field

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:902-905; changes: none. The tuple is
# unchanged through v1.0.2 hermes_cli/config.py:547-549 (`_HERMES_HOME_SUBDIRS`).
SUBDIRS = (
    "cron", "sessions", "logs", "logs/curator", "memories",
    "pairing", "hooks", "image_cache", "audio_cache", "skills",
)
# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:925; unchanged through v1.0.2
# hermes_cli/config_home.py:65.
MANAGED_REQUIRED = ("cron", "sessions", "logs", "memories")
# Owner ruling D2 (2026-12-16): the runtime directories (logs, logs/curator, image_cache,
# audio_cache) are created empty as the release creates them (home-layout.md home-create-skeleton
# step 2).
# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:871-872,927-930; unchanged through
# v1.0.2 hermes_cli/config_home.py:64-66: managed mode mkdirs logs/curator under umask 007.
MANAGED_UMASK = 0o007

# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:352; unchanged through v1.0.2
# hermes_constants.py:1114.
_IGNORED_MANAGED_VALUES = frozenset({"brew", "homebrew"})
# Copied from hermes-agent v2026.9.14 hermes_cli/config.py:251; v1.0.2 hermes_constants.py:1117.
_MANAGED_FALSE_VALUES = frozenset({"false", "0", "no", "off"})
# Copied from hermes-agent v2026.8.31 hermes_constants.py (`_DELETED_PROFILES_DIR`); unchanged at v1.0.2.
DELETED_PROFILES_DIR = ".deleted"


class Failure(Exception):
    """The release's walk raises here (RuntimeError, FileNotFoundError or HomeInitializationError)."""


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:355-379 (0.20.0-0.20.4),
# v2026.8.19 hermes_cli/config.py:358-384 (0.20.5-0.21.0), v2026.9.7 hermes_cli/config.py:276-296,
# v2026.9.14 hermes_cli/config.py:254-269 (adds the false values) and v1.0.2
# hermes_constants.py:1120-1140; changes: the switch comes from the machine, the marker is the
# home's own (each home is the process's HERMES_HOME when it initializes), returns a bool.
def managed(home: HomeView, target: str, machine: Machine) -> bool:
    raw = (machine.hermes_env("HERMES_MANAGED") or "").strip()
    if not since(target, "0.20.5"):
        if raw:
            return raw.lower() not in _IGNORED_MANAGED_VALUES
        return _marker(home)
    marker = raw.lower() or None
    if marker is None and _marker(home):
        try:
            marker = home.read_bytes(".managed").decode("utf-8", errors="replace").strip().lower()
        except OSError:
            marker = ""
    if marker is None or marker in _IGNORED_MANAGED_VALUES:
        return False
    return not (since(target, "0.21.3") and marker in _MANAGED_FALSE_VALUES)


def _marker(home: HomeView) -> bool:
    """Path.exists() of the marker: False through a link loop (ELOOP), as for any OSError."""
    try:
        return home.exists(".managed") or home.is_dir(".managed")
    except ValueError:
        return False


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:797-819 (`_is_container`, unchanged in
# substance through v2026.9.14 :584-596) and v2026.9.21 hermes_constants.py:1065-1075 with
# :1476-1488 (`_container_or_chmod_skipped`, `_detect_container`; the same predicate through
# v1.0.2 hermes_platform/host/runtime.py:60-79); changes: host files and switches from the machine.
def chmod_skipped(target: str, machine: Machine) -> bool:
    if machine.hermes_env("HERMES_CONTAINER") or machine.hermes_env("HERMES_SKIP_CHMOD"):
        return True
    if machine.host_file("docker-marker") is not None:
        return True
    if not since(target, "0.21.4"):
        cgroup = (machine.host_file("init-cgroup") or b"").decode("utf-8", errors="replace")
        return any(m in cgroup for m in ("docker", "lxc", "kubepods"))
    if machine.host_file("podman-marker") is not None or machine.hermes_env("KUBERNETES_SERVICE_HOST"):
        return True
    cgroup = (machine.host_file("init-cgroup") or b"").decode("utf-8", errors="replace")
    if any(m in cgroup for m in ("docker", "podman", "/lxc/", "kubepods", "containerd", "crio")):
        return True
    mounts = (machine.host_file("self-mountinfo") or b"").decode("utf-8", errors="replace")
    roots = [line for line in mounts.splitlines() if len(f := line.split()) >= 5 and f[4] == "/"]
    return any(m in line for line in roots for m in ("kubepods", "containerd", "crio"))


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:706-733 and v2026.9.21
# hermes_constants.py:1078-1095; changes: switches from the machine. Both spellings parse the
# same strings (`int(stripped)`, None when empty or invalid, None on Windows).
def ownership(machine: Machine) -> tuple[int | None, int | None]:
    if machine.family == "win32":
        return None, None

    def value(name: str) -> int | None:
        try:
            return int((machine.hermes_env(name) or "").strip())
        except ValueError:
            return None

    return value("HERMES_UID"), value("HERMES_GID")


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:765-794 (0.20.0-0.21.2: no container
# test), v2026.9.14 hermes_cli/config.py:554-581 (0.21.3: a container keeps the mode unless
# HERMES_HOME_MODE is explicit) and v2026.9.21 hermes_constants.py:1114-1141 (0.21.4-1.0.2, same
# rule; v1.0.0 :1038-1079 only skips a chmod that changes nothing); changes: returns the mode the
# chmod sets, or None when the release does not chmod. The caller handles managed mode and
# ownership; a negative explicit mode (which raises out of the release's os.chmod) is reported.
def secure_dir_mode(target: str, machine: Machine) -> int | None:
    explicit = (machine.hermes_env("HERMES_HOME_MODE") or "").strip()
    if since(target, "0.21.3") and not explicit and chmod_skipped(target, machine):
        return None
    try:
        mode = int(explicit or "700", 8)
    except ValueError:
        mode = 0o700
    if mode < 0:
        raise Failure(f"HERMES_HOME_MODE {explicit!r} is not a mode the release can apply")
    return mode


# Copied from hermes-agent v2026.8.31 hermes_constants.py:297-327 (0.21.0) and v1.0.2
# hermes_constants.py:446-456,604-613; changes: the tombstone is read through the root view.
# Before 0.21.0 the only guard is a missing named home (v2026.8.3 hermes_cli/config.py:891-895),
# and a discovered profile home exists.
def profile_live(ctx: StepContext, home: HomeView, target: str) -> bool:
    return live(ctx.root, home, target)


def live(root: HomeView, home: HomeView, target: str) -> bool:
    if home.is_root or not since(target, "0.21.0"):
        return True
    tombstone = f"profiles/{DELETED_PROFILES_DIR}/{home.profile}"
    return not (root.exists(tombstone) or root.is_dir(tombstone))


@dataclass(frozen=True, slots=True)
class Action:
    """One directory of the walk: create it, and/or set its mode."""

    rel: str
    create: bool
    mode: int | None  # chmod after the (possible) mkdir; None: no chmod
    created_mode: int  # mode of a directory the release's mkdir creates


@dataclass(frozen=True, slots=True)
class Walk:
    """What the release's walk does in this home, in order, up to where it raises."""

    managed: bool
    actions: tuple[Action, ...] = ()
    failure: str | None = None
    owner_ids: bool = False  # HERMES_UID/HERMES_GID would chown a directory the walk secures

    @property
    def reaches_soul(self) -> bool:
        return self.failure is None


def _links(home: HomeView, rel: str) -> list[str]:
    """Symlinks among the home and the path's components inside it, outermost first."""
    parts = [] if rel == "." else rel.split("/")
    candidates = [""] + ["/".join(parts[: i + 1]) for i in range(len(parts))]
    found = []
    for candidate in candidates:
        try:
            info = home.info(candidate, follow_symlinks=False)
        except ValueError:
            break  # a link loop above this component: _available reports the outer link
        if info is not None and info.kind == "symlink":
            found.append(candidate)
    return found


def _available(home: HomeView, rel: str) -> bool:
    """Whether a directory link resolves to a directory. A link loop resolves to nothing (the
    release's is_dir() is False on ELOOP), never an error that rolls the migration back."""
    try:
        return home.is_dir(rel)
    except (ValueError, OSError):
        return False


def home_link(root: HomeView | None, home: HomeView) -> bool:
    """Whether a profile home's launch path `profiles/<name>` is itself a link. Discovery resolves
    the home, so the lexical evidence is read from the root (v2026.9.21 hermes_cli/profiles.py:
    2159-2176 keeps that spelling as HERMES_HOME; hermes_cli/config_home.py:15-44 then counts the
    link at the home as the operator's). None (a hold's view) cannot see it; only the chmod
    decision depends on it, never whether the walk fails."""
    if root is None or home.is_root or home.profile is None:
        return False
    try:
        info = root.info(f"profiles/{home.profile}", follow_symlinks=False)
    except ValueError:
        return False
    return info is not None and info.kind == "symlink"


def _ancestor_links(root: HomeView | None, home: HomeView, machine: Machine) -> bool:
    """For 0.21.1-0.21.3 every link above the path counts: `profiles` above a profile home inside
    the installation, and links above the installation root, which the tool cannot see (the root
    is resolved) and takes from the machine fact (owner ruling D3; stock: none)."""
    if machine.link_above_install_root:
        return True
    if home.is_root or root is None:
        return False
    info = root.info("profiles", follow_symlinks=False)
    return info is not None and info.kind == "symlink"


def _rel(rel: str) -> str:
    return "" if rel == "." else rel


def _kind(home: HomeView, rel: str) -> str | None:
    try:
        info = home.info(_rel(rel))
    except ValueError:
        return None  # a link loop: the entry itself is the (unresolvable) link
    return None if info is None else info.kind


# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:867-936 (0.20.0-0.21.0), v2026.9.7
# hermes_cli/config_home.py:15-67 (0.21.1-0.21.3) and v2026.9.21 hermes_cli/config_home.py:15-79
# (0.21.4-1.0.2; v1.0.2 :28-82 adds only the named-home boundary of mkdir_under_hermes_home, which
# is the liveness check made before the walk); changes: the walk is evaluated on the overlay and
# returned as actions instead of performed; the Windows ACL grants of an elevated process
# (hermes_dir_acl, from 0.22.3) are computed by `acl_grants`, not here. ``root`` is the root view
# (None where only the home is visible, as in a hold; it only matters for 0.21.1-0.21.3 links).
def walk(root: HomeView | None, home: HomeView, target: str, machine: Machine) -> Walk:
    is_managed = managed(home, target, machine)
    if is_managed:
        for rel in (".", *MANAGED_REQUIRED):
            if since(target, "0.21.1"):
                for link in _links(home, rel):
                    if not _available(home, link):
                        return Walk(True, failure=f"Directory link is unavailable: {link or '.'}")
            if not _available(home, _rel(rel)):
                return Walk(True, failure=f"Required directory does not exist: {rel}")
        if since(target, "0.21.1"):
            for link in _links(home, "logs/curator"):
                if not _available(home, link):
                    return Walk(True, failure=f"Directory link is unavailable: {link}")
        kind = _kind(home, "logs/curator")
        if kind not in (None, "dir"):
            return Walk(True, failure="logs/curator exists and is not a directory")
        if kind is None and home.info("logs/curator", follow_symlinks=False) is not None:
            return Walk(True, failure="logs/curator is a dangling link")
        # The release's umask(0o007) replaces the process umask for this mkdir; no chmod follows.
        curator = Action("logs/curator", kind is None, None, 0o777 & ~MANAGED_UMASK)
        return Walk(True, (curator,))
    actions = []
    uid, gid = ownership(machine)
    chowns = False  # HERMES_UID/HERMES_GID: _secure_dir chowns every directory it is called for
    try:
        mode = secure_dir_mode(target, machine)
    except Failure as error:
        return Walk(False, failure=str(error))
    # Python's mkdir default; the release never passes a mode (v2026.8.3 hermes_cli/config.py:899).
    created = machine.created_mode(0o777)
    linked_home = home_link(root, home)
    for rel in (".", *SUBDIRS):
        links = _links(home, rel)
        if since(target, "0.21.1"):
            for link in links:
                if not _available(home, link):
                    failure = f"Directory link is unavailable: {link or '.'}"
                    return Walk(False, tuple(actions), failure, chowns)
        kind = _kind(home, rel)
        if kind not in (None, "dir"):
            # mkdir(parents=True, exist_ok=True) on an existing non-directory raises FileExistsError.
            return Walk(False, tuple(actions), f"{rel} exists and is not a directory", chowns)
        if kind is None:
            # A dangling link at the path itself: mkdir raises before 0.21.1 too.
            info = home.info(_rel(rel), follow_symlinks=False)
            if info is not None:
                return Walk(False, tuple(actions), f"{rel} is a dangling link", chowns)
        # Whether `_secure_dir` is called at all (it chowns even where it does not chmod). A
        # profile home whose launch path is a link counts as a link at the home (0.21.1+).
        called = True
        if since(target, "0.21.4"):
            called = not links and not linked_home
        elif since(target, "0.21.1"):
            called = not links and not linked_home and not _ancestor_links(root, home, machine)
        chowns = chowns or (called and (uid, gid) != (None, None))
        actions.append(Action(rel, kind is None, mode if called else None, created))
    return Walk(False, tuple(actions), None, chowns)


def pending_actions(home: HomeView, w: Walk, machine: Machine) -> tuple[Action, ...]:
    """The actions that change the overlay: a missing directory or a mode that differs."""
    if not machine.platform.posix_modes:
        return tuple(a for a in w.actions if a.create)
    result = []
    for a in w.actions:
        if a.create:
            result.append(a)
            continue
        info = home.info(_rel(a.rel))
        if a.mode is not None and info is not None and info.mode != a.mode & 0o7777:
            result.append(a)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Grant:
    """One `grant_user_access` of an elevated Windows start: the user's inheritable full-control ACE."""

    rel: str
    sid: str
    subtree: bool  # an existing directory without the ACE: its entries are repaired too


# Copied from hermes-agent v0.22.3 hermes_dir_acl.py:407-437 (make_user_dir, _grant_dirs) with
# :160-209 (grant_user_access) and v0.22.3 hermes_cli/config_home.py:39-45 (every skeleton
# directory goes through make_user_dir; managed mode only logs/curator), unchanged in effect
# through v1.0.2 hermes_dir_acl.py:407-477; changes: the decision is computed on the overlay from
# the engine's `user_access` probe instead of granting; the process token's user is
# `machine.user_id` (the SID on Windows); a directory reached through a link (a reparse point at or
# below the home) is refused as the release refuses it; the elevated fact is `windows_elevated`
# (stock: not elevated). Inherited ACEs count as granted (the release's check counts them); the
# check of a created directory runs at commit, on the installed directory.
def acl_grants(home: HomeView, w: Walk, target: str, machine: Machine) -> tuple[Grant, ...]:
    if not (since(target, "0.22.3") and machine.family == "win32" and machine.windows_elevated):
        return ()
    if w.failure is not None:
        return ()
    sid = str(machine.user_id)
    grants: list[Grant] = []
    for a in w.actions:
        if w.managed and a.rel != "logs/curator":
            continue
        if _links(home, a.rel):
            continue  # _grant_dirs refuses a reparse point on the path below the home
        if a.create:
            # make_user_dir grants every directory it creates, and the grant reads the new
            # directory's own DACL. The tool's directory arrives by rename from its stage, which
            # keeps the stage's descriptor instead of inheriting from the destination parent, so
            # a covered parent proves nothing: the commit rechecks the installed DACL and writes
            # only when the ACE is missing (Windows VM evidence: create-in-place and move-in
            # yield different DACLs).
            grants.append(Grant(a.rel, sid, False))
            continue
        access = home.user_access(_rel(a.rel), sid)
        if access is None:
            continue  # unknown: no write
        if not access and not _under_granted(a.rel, grants):
            grants.append(Grant(a.rel, sid, True))
    return tuple(grants)


def _under_granted(rel: str, grants: list[Grant]) -> bool:
    return any(g.subtree and (g.rel == "." or rel.startswith(g.rel + "/")) for g in grants)


@dataclass(slots=True)
class Memory:
    """The walk is recomputed per open from the overlay; nothing is carried between opens."""

    notes: list[str] = field(default_factory=list)


type State = PassState[Memory]
