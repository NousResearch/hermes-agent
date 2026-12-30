"""Profiles whose backend a plugin runs somewhere other than this host.

A host-side plugin that runs a profile's whole backend elsewhere (for example inside a sandbox)
marks the profile for as long as it does. While a profile is marked, nothing on this host runs it,
whether or not the plugin's own process is running:

- ``AIAgent`` refuses to build an agent for it, whichever frontend asks, and
  ``run_conversation()`` checks again before each turn, so an agent built before the profile was
  marked runs no further turn;
- ``cron.scheduler_tick.tick()`` returns before the tick lock or the due scan, and
  ``CronScheduler.claim_fire()`` claims nothing, so no in-process cron ticker and no provider's
  inbound fire runs its jobs;
- CLI commands that run a turn (chat, ``acp``, ``cron run``/``tick``, ...) exit 1 and
  ``hermes serve``/``dashboard`` exit 78 before they start, and the gateway process exits 78;
- ``profiles_to_serve()`` leaves it out, so the host gateway (platforms, cron, Kanban watchers,
  ``/p/<profile>/`` routes), the Desktop cron ticker and the Kanban dispatcher skip it;
- ``hermes gateway ensure`` refuses it (``profile_runs_elsewhere``), the dashboard's cron,
  session, file and Webapp requests for it answer 409, and a dashboard session's deferred agent
  build refuses before the profile's MCP servers are started.

While a profile is marked, its home is written by the backend the plugin runs, so host processes
load no env file and no secret source from it: ``load_hermes_dotenv`` (run at the import of every
``hermes`` start, before any command can refuse) reads no ``.env`` or ``.op.env`` there, takes no
config-backend selector from them and resolves none of its ``secrets:`` sources, and a host that
serves the profile resolves none of them either (``hydrate_profile_secret_sources``). Code that
asks for one value later gets none from the home either: the ``.env`` tokenizer
(``hermes_cli.profile_env.load_env_file``, behind ``hermes_cli.config.load_env`` / ``get_env_value``,
the credential pool's seeding and the secret scope a host builds for a profile) reads an env file
in a marked home as empty and does not open it. Hermes's own ``.env`` writers still write there, so
a key the user saves through the marking plugin's host process lands in the file. The marking
plugin supplies what its own host process needs.

Nor does a host process start a command the profile's own files name: the host features that do
(``tools.context.RUNS_PROFILE_COMMANDS``: shell hooks, MCP stdio servers, cron scripts,
inline skill shell) are off for a marked home, so ``hermes hooks test`` runs no hook, and the MCP
probe behind ``hermes mcp test`` / ``mcp add`` refuses before it starts or calls a server. A
``quick_commands`` entry of ``type: exec`` is such a command too: the classic CLI, the gateway and
the TUI / dashboard backend ask :func:`run_elsewhere_refusal` before they start one, because a
process that was already running when the profile was marked still answers slash commands, and a
backend on another profile's home takes the profile with the request.
``config.yaml`` itself is still read (``hermes status`` and ``hermes config`` show it).

Nor does a host process maintain the home. The maintenance a start runs once per installed
revision (``hermes_cli.boot_bootstrap``: the config migration, which first copies ``config.yaml``
and ``.env`` beside themselves, among other steps) runs before any command can refuse, for every
``hermes`` command and the gateway process. For a marked home it runs no step and records nothing,
so it stays owed and the first start after the marker is gone does it.

The marker is the file ``<hermes root>/profiles_run_elsewhere/<profile>.json``. It lives under the
Hermes root and never inside a profile home, so the profile's backend cannot remove it. The file's
presence is the marker; its contents (``{"plugin": ..., "since": ...}``) only name the owner in
messages, so a marker that cannot be read still marks the profile.

Every refusal above asks by home (:func:`run_elsewhere_for_home`, or :func:`home_runs_elsewhere`
where it is asked at every value read), and a marker covers the directory its profile's home is,
whatever path or name leads there: a link to the home from anywhere, a second name among the
profiles that is a link to it, and the directory's own name when the marked name is itself the
link. A marker does not follow a home that is renamed or copied, so ``hermes profile rename`` and
the clone options of ``hermes profile create`` refuse a marked home
(:func:`require_home_may_move`). Nor does it follow a link that leads out of the Hermes root to a
directory a process is then started in by hand: that process's root is the directory itself.
A marker also outlives its profile: deleting the profile leaves it, and it then covers whatever
home takes the name, so a rename to a marked name is refused too (:func:`require_rename_allowed`).

The plugin keeps this folder from the backend it runs elsewhere. A process that is denied the
folder (permission error) is therefore that backend, not the host, and refuses nothing: it keeps
running its own profile and loads its own env files. Any other error reading the folder refuses
every profile, and no profile's env files or secret sources are loaded until it can be read.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from hermes_constants import PROFILE_ID_RE

logger = logging.getLogger(__name__)

RUN_ELSEWHERE_DIRNAME = "profiles_run_elsewhere"
_SUFFIX = ".json"
_logged: set[str] = set()


@dataclass(frozen=True)
class RunElsewhere:
    """Why this host does not run ``profile``.

    ``plugin`` is None when the marker could not be read. ``folder_error`` is set when the marker
    folder itself could not be read, which refuses every profile.
    """

    profile: str
    path: Path
    plugin: str | None = None
    since: str | None = None
    folder_error: str | None = None

    def message(self) -> str:
        if self.folder_error is not None:
            return (f"Hermes cannot read {self.path.parent} ({self.folder_error}), so it cannot tell "
                    f"whether a plugin runs profile '{self.profile}' elsewhere. It does not run the "
                    "profile on this host until it can read that folder.")
        if self.plugin is None:
            return (f"Profile '{self.profile}' runs elsewhere: a plugin runs its backend (its marker "
                    f"{self.path} could not be read), so Hermes does not run it on this host. Use the "
                    "profile from the Hermes desktop app, or turn this off in the plugin (or delete the "
                    "marker) to run it here.")
        return (f"Profile '{self.profile}' runs elsewhere: the '{self.plugin}' plugin runs its backend, "
                "so Hermes does not run it on this host. Use the profile from the Hermes desktop app, "
                f"or turn this off in the '{self.plugin}' plugin to run it here. If that plugin is no "
                f"longer installed or no longer loads, deleting {self.path} lets Hermes run the profile "
                "on this host again; do not delete it while the plugin still runs the profile.")

    def keys_note(self) -> str:
        """One line for the commands that list keys (``hermes status``, ``hermes config``): values
        in this home's ``.env`` are not read on this host, so they show as not set."""
        if self.folder_error is not None:
            return (f"Hermes cannot read {self.path.parent}, so it reads no profile's .env keys on this "
                    "host: they show as not set here.")
        owner = f"the '{self.plugin}' plugin runs" if self.plugin is not None else "a plugin runs"
        return (f"Profile '{self.profile}' runs elsewhere ({owner} its backend): Hermes does not read "
                "its .env keys on this host, so they show as not set here.")

    def backend_note(self) -> str:
        """One line for the lists of ``hermes serve`` / ``hermes dashboard`` backends (the backend
        migration's report, the dashboard's rows): a backend of this home is not one to move."""
        if self.folder_error is not None:
            return (f"Hermes cannot read {self.path.parent}, so it cannot tell whether a plugin runs "
                    f"profile '{self.profile}' elsewhere: it does not move this backend to the gateway "
                    "on this host.")
        owner = f"the '{self.plugin}' plugin runs" if self.plugin is not None else "a plugin runs"
        return (f"Profile '{self.profile}' runs elsewhere ({owner} its backend): Hermes does not move "
                "this backend to the gateway on this host.")


class ProfileRunsElsewhere(RuntimeError):
    """Raised when this host is asked to run a profile a plugin runs elsewhere."""

    def __init__(self, entry: RunElsewhere):
        super().__init__(entry.message())
        self.entry = entry


class ProfileMoveRefused(ProfileRunsElsewhere, ValueError):
    """Raised when this host is asked to rename or clone a profile a plugin runs elsewhere. A
    ``ValueError`` too: that is what the callers of both commands report as a refused request, also
    over the wire to a client that predates this class."""

    def __init__(self, entry: RunElsewhere, action: str):
        super().__init__(entry)
        self.args = (f"Cannot {action}; nothing was changed. {entry.message()}",)


def run_elsewhere_dir(root: str | Path | None = None) -> Path:
    """The marker folder under *root* (default: this process's Hermes root)."""
    if root is None:
        from hermes_constants import get_default_hermes_root
        root = get_default_hermes_root()
    return Path(root) / RUN_ELSEWHERE_DIRNAME


def _is_profile_id(name: str) -> bool:
    return name == "default" or bool(PROFILE_ID_RE.match(name))


def _log_once(level: int, message: str, *args) -> None:
    key = message % args
    if key not in _logged:
        _logged.add(key)
        logger.log(level, message, *args)


@dataclass(frozen=True)
class _MarkerFolder:
    """One listing of the marker folder: the profile ids it marks, and ``error`` when the folder
    could not be read (no profile may run here then)."""

    names: frozenset[str] = frozenset()
    error: OSError | None = None


def _read_folder(folder: Path) -> _MarkerFolder:
    try:
        names = os.listdir(folder)
    except FileNotFoundError:
        return _MarkerFolder()
    except PermissionError:
        _log_once(logging.INFO, "Cannot list %s (permission denied): this process is a backend a "
                  "plugin runs elsewhere, so it refuses no profile", folder)
        return _MarkerFolder()
    except OSError as exc:  # a file where the folder belongs, an I/O error, ...
        _log_once(logging.ERROR, "Cannot read %s (%s); running no profile and loading no profile's "
                  "env files until it can be read", folder, exc)
        return _MarkerFolder(error=exc)
    # Writers stage a marker under a dot-prefixed name; any name but <profile>.json is not a marker.
    return _MarkerFolder(frozenset(name[:-len(_SUFFIX)] for name in names
                                   if name.endswith(_SUFFIX) and _is_profile_id(name[:-len(_SUFFIX)])))


def _read_entry(folder: Path, profile: str) -> RunElsewhere:
    path = folder / f"{profile}{_SUFFIX}"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return RunElsewhere(profile, path)
    if not isinstance(data, dict):
        return RunElsewhere(profile, path)
    plugin, since = data.get("plugin"), data.get("since")
    return RunElsewhere(profile, path, plugin if isinstance(plugin, str) and plugin.strip() else None,
                        since if isinstance(since, str) else None)


def _entry_in(listing: _MarkerFolder, folder: Path, profile: str) -> RunElsewhere | None:
    """What one listing of *folder* says about *profile*: the folder's error, its marker, or None."""
    if listing.error is not None:
        return RunElsewhere(profile, folder / f"{profile}{_SUFFIX}", folder_error=str(listing.error))
    return _read_entry(folder, profile) if profile in listing.names else None


def run_elsewhere(profile: str, *, root: str | Path | None = None) -> RunElsewhere | None:
    """Why this host must not run *profile* (a canonical profile id), or None when it may."""
    if not isinstance(profile, str) or not _is_profile_id(profile):
        return None
    folder = run_elsewhere_dir(root)
    return _entry_in(_read_folder(folder), folder, profile)


def _home_readings(home: Path) -> list[tuple[str, Path]]:
    """``(profile, root)`` for *home* as written and as resolved, without repeats:
    ``<root>/profiles/<id>`` is that named profile of ``<root>``; any other home is the default
    profile of the root it is."""
    spellings = [home]
    try:
        spellings.append(home.resolve(strict=False))
    except (OSError, RuntimeError):  # a link loop: only the written path is left to read
        pass
    readings: list[tuple[str, Path]] = []
    for path in spellings:
        name = path.name.lower()  # ids are stored lowercase; a case-insensitive volume opens any case
        named = path.parent.name == "profiles" and name != "default" and _is_profile_id(name)
        reading = (name, path.parent.parent) if named else ("default", path)
        if reading not in readings:
            readings.append(reading)
    return readings


def _is_directory(target: tuple) -> bool:
    """Whether *target* (:func:`_home_target`) names one directory: not an error, and not the zero
    file id of a filesystem that has none, which every directory on it would share."""
    return isinstance(target[0], int) and target[1] != 0


def _marker_over(home: str, readings: list[tuple[str, Path]],
                 target: tuple | None = None) -> tuple[RunElsewhere | None, tuple[tuple[str, tuple], ...]]:
    """The marker that covers *home*, whose path reads as *readings*; and, for a caller that keeps
    the answer, each other marked profile's home its directory was compared with and the directory
    that home led to.

    A marker covers the home under a name its path carries. It also covers it under any other name
    of the same root whose home is the same directory (device and file id, *target*): with
    ``profiles/ops`` a link to ``profiles/real`` and ``ops`` marked, the home of ``real`` is
    covered. The backend elsewhere runs in that one directory, whatever name leads to it.
    """
    listings: dict[Path, tuple[Path, _MarkerFolder]] = {}
    for profile, root in readings:
        if root not in listings:
            folder = run_elsewhere_dir(root)
            listings[root] = (folder, _read_folder(folder))
        entry = _entry_in(listings[root][1], listings[root][0], profile)
        if entry is not None:
            return entry, ()
    compared: list[tuple[str, tuple]] = []
    for root, (folder, listing) in listings.items():
        for profile in sorted(listing.names):
            if target is None:
                target = _home_target(home)
            if not _is_directory(target):
                return None, ()  # no directory to compare: a home that appears later is asked about again
            other = str(root) if profile == "default" else os.path.join(root, "profiles", profile)
            led_to = _home_target(other)
            compared.append((other, led_to))
            if led_to == target:
                return _read_entry(folder, profile), tuple(compared)
    return None, tuple(compared)


def run_elsewhere_for_home(home: str | Path) -> RunElsewhere | None:
    """:func:`run_elsewhere` for the profile whose home is *home*.

    *home* is read both as written and resolved, so another path to a profile home (a symlink or
    junction, a relative or ``..`` path, another letter case) reaches that profile's marker. A
    marker under either reading refuses, so neither reading can hide the other's. So does the
    marker of any other profile of the same root whose home is the directory *home* is: a marked
    name that is itself a link marks the directory it leads to, under that directory's own name too.
    """
    # os.path.expanduser leaves a "~name" that is no user's as written, as the read of a file under
    # it does; Path.expanduser raises for it.
    home = Path(os.path.expanduser(home))
    return _marker_over(str(home), _home_readings(home))[0]


# home -> (the directory it led to, its readings, their (marker folder, marker file) paths, the homes
# of the other marked profiles it was compared with, the stamp of those paths and homes, whether
# the folders' times could be relied on when they were listed, marked)
_HOME_ANSWERS: dict[str, tuple[tuple, list, tuple, tuple, tuple, bool, bool]] = {}
# Room for every profile of a host, which the served list asks about at each rescan; a process
# that asks about more homes than this starts over.
_HOME_ANSWERS_KEPT = 4096
# A marker for another name of the home's directory is found by listing the marker folder, and a
# kept answer learns of a new one from the folder's time alone. Two changes can share one tick of a
# filesystem's clock (two seconds on FAT), so a listing taken less than this long after the folder
# changed is not relied on: the next asking lists again.
_FOLDER_SETTLES_NS = 2_000_000_000


def _home_target(home: str) -> tuple:
    """Which directory the path *home* leads to now, as one stat tells it (device and file id). A
    link on the way that was pointed at another directory changes it; so does a home that appears
    or goes."""
    try:
        st = os.stat(os.path.expanduser(home))
    except OSError as exc:
        return (type(exc), exc.errno)
    return (st.st_dev, st.st_ino)


def _marker_stamp(markers: tuple[tuple[str, str], ...], others: tuple[str, ...] = ()) -> tuple[tuple, int]:
    """What a stat says about each marker's folder and file, and which directory each of *others*
    leads to; with it, the newest time among the folders. A marker written or removed, a folder
    that appears, goes or stops being one, or a marked profile's home pointed at another directory
    changes the stamp."""
    stamp: list[tuple] = []
    newest = 0
    for folder, marker in markers:
        for path in (folder, marker):
            try:
                st = os.stat(path)
            except OSError as exc:
                stamp.append((type(exc), exc.errno))
                if path is folder and isinstance(exc, FileNotFoundError):
                    break  # no folder, so no marker in it
            else:
                stamp.append((st.st_mode, st.st_size, st.st_mtime_ns))
                if path is folder:
                    newest = max(newest, st.st_mtime_ns)
    stamp.extend(_home_target(other) for other in others)
    return tuple(stamp), newest


def home_runs_elsewhere(home: str | Path) -> bool:
    """``run_elsewhere_for_home(home) is not None``, for code that asks at every value it reads
    (the ``.env`` tokenizer, the host features that start a profile's own command).

    The answer is kept per process and home. Each call stats the home, its marker file, the
    marker folder and the home of each other profile the folder marks, and asks again when that
    differs from the stat taken before the last asking, so a profile marked or cleared by any
    process is seen at the next call, and so is a path that leads to another directory since (the
    home's own, or a marked profile's: a symlink or junction pointed elsewhere). An answer taken
    less than two seconds after the marker folder changed is not relied on: the next call lists
    the folder again, without resolving the home again. A marker folder that cannot be read marks
    every home, as for running a profile, and is asked about again every time.
    """
    key = str(home)
    known = _HOME_ANSWERS.get(key)
    target = _home_target(key)  # before resolving: a link changed while resolving shows at the next call
    readings = None
    if known is not None and target == known[0] and _marker_stamp(known[2], known[3])[0] == known[4]:
        if known[5]:
            return known[6]
        readings = known[1]  # listed too soon after the folder changed: the path still leads where it led
    if readings is None:
        readings = _home_readings(Path(os.path.expanduser(home)))  # never raises: see run_elsewhere_for_home
    markers = tuple((str(folder), str(folder / f"{profile}{_SUFFIX}"))
                    for profile, folder in ((profile, run_elsewhere_dir(root)) for profile, root in readings))
    asked = time.time_ns()
    stamp, newest = _marker_stamp(markers)  # before asking: a change made while asking shows at the next call
    entry, compared = _marker_over(key, readings, target)
    if len(_HOME_ANSWERS) >= _HOME_ANSWERS_KEPT:
        _HOME_ANSWERS.clear()
    if entry is None or entry.folder_error is None:
        _HOME_ANSWERS[key] = (target, readings, markers, tuple(other for other, _led_to in compared),
                              stamp + tuple(led_to for _other, led_to in compared),
                              asked - newest >= _FOLDER_SETTLES_NS, entry is not None)
    else:
        _HOME_ANSWERS.pop(key, None)
    return entry is not None


def keys_note_for_this_home() -> str | None:
    """:meth:`RunElsewhere.keys_note` for this process's home, or None when it runs here."""
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    entry = run_elsewhere_for_home(home) if home_runs_elsewhere(home) else None
    return None if entry is None else entry.keys_note()


def profiles_run_by_plugin(names: Collection[str], home: str | Path, *, whole_root: bool) -> list[str]:
    """The marked profiles, sorted, whose marker names a plugin known as one of *names*.

    With *whole_root*, or when *home* is the default profile's, every profile of *home*'s root is
    asked about; else every marker that covers *home*, as :func:`run_elsewhere_for_home` reads it
    but not only the first: under a name its path carries, or another name of the same root that
    leads to the same directory. A marker that cannot be read names no plugin, so it is no
    plugin's here, and it hides no other marker.
    """
    home = Path(os.path.expanduser(home))
    readings = _home_readings(home)
    target = _home_target(str(home))
    marked: set[str] = set()
    for root in {root for _profile, root in readings}:
        folder = run_elsewhere_dir(root)
        for name in _read_folder(folder).names:
            if not (whole_root or ("default", root) in readings or (name, root) in readings):
                other = str(root) if name == "default" else os.path.join(root, "profiles", name)
                if not _is_directory(target) or _home_target(other) != target:
                    continue
            plugin = _read_entry(folder, name).plugin
            if plugin is not None and plugin.strip() in names:
                marked.add(name)
    return sorted(marked)


def without_profiles_run_elsewhere(profiles: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    """*profiles* (``(name, home)`` pairs of this process's root) minus the marked ones. Each is
    asked by its home (:func:`home_runs_elsewhere`), not by its name, so a second name that leads
    to a marked profile's home (a link among the profiles) is left out with it. An unreadable
    marker folder leaves none: the host cannot tell which profiles it may run."""
    return [(name, home) for name, home in profiles if not home_runs_elsewhere(home)]


def require_home_runs_here(home: str | Path | None = None) -> None:
    """Raise :class:`ProfileRunsElsewhere` when a plugin runs the profile at *home* elsewhere.

    *home* defaults to this process's Hermes home, which a multi-profile host binds per agent
    build, so the host still serves the profiles that are not marked.
    """
    if home is None:
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
    entry = run_elsewhere_for_home(home)
    if entry is not None:
        raise ProfileRunsElsewhere(entry)


def require_home_may_move(home: str | Path, action: str) -> None:
    """Raise :class:`ProfileMoveRefused` when *home* belongs to a profile a plugin runs elsewhere.
    *action* (what the message says cannot be done: a rename, a clone) would leave the marker
    behind: this host would then run the renamed home or the copy, and load the env files the
    backend elsewhere wrote."""
    entry = run_elsewhere_for_home(home)
    if entry is not None:
        raise ProfileMoveRefused(entry, action)


def require_rename_allowed(old_home: Path, new_home: Path) -> None:
    """:func:`require_home_may_move` for both names of a rename. A marker on the new name would
    cover the renamed home: this host would stop running it, and would refuse to rename it back."""
    require_home_may_move(old_home, "rename this profile")
    require_home_may_move(new_home, f"rename a profile to '{new_home.name}'")


def run_elsewhere_refusal(home: str | Path | None = None) -> str | None:
    """:func:`require_home_runs_here` as a message, or None when the profile at *home* runs here.
    For a process about to start a command the profile's own files name: it may have been running
    since before the profile was marked."""
    try:
        require_home_runs_here(home)
    except ProfileRunsElsewhere as exc:
        return str(exc)
    return None


def exit_if_profile_runs_elsewhere(command: str | None, *, exit_code: int = 1) -> None:
    """Print the refusal and exit when this process's profile runs elsewhere: for commands that
    run the profile, before any banner, TUI, server or gateway contact. ``gateway run`` has its own
    refusal (exit 78, ``gateway.run_bootstrap``)."""
    if command == "gateway":
        return
    try:
        require_home_runs_here()
    except ProfileRunsElsewhere as exc:
        import sys
        print(exc, file=sys.stderr)
        raise SystemExit(exit_code) from None


def profile_exists_here(name: str) -> bool:
    """Whether this host may start work for *name*: the profile exists and no plugin runs it
    elsewhere."""
    from hermes_cli.profiles import get_profile_dir, profile_exists
    # Asked by home, as the served list is: the name may be a link to a marked profile's home.
    return profile_exists(name) and not home_runs_elsewhere(get_profile_dir(name))


def _same_path(a: Path, b: Path) -> bool:
    try:
        return os.path.normcase(str(a.resolve(strict=False))) == os.path.normcase(str(b.resolve(strict=False)))
    except (OSError, RuntimeError):
        return False


def own_profile_dir_when_unlistable(profiles_root: Path, denied: PermissionError, *, live_only: bool) -> list[Path]:
    """The named-profile dirs a process that is denied *profiles_root* can see.

    A process whose home is a named profile directly under it is a backend a plugin runs elsewhere
    (the plugin denies it the folder) and sees its own profile. Any other process gets *denied*
    raised, as before this fallback existed, so a host that fails closed on a profiles folder it
    cannot list (``activate_multi_profile_hosting_eagerly``) still does.
    """
    from hermes_constants import get_hermes_home, named_profile_has_identity, named_profile_is_deleted
    own = Path(get_hermes_home())
    if not _same_path(own.parent, profiles_root) or not PROFILE_ID_RE.match(own.name):
        raise denied
    try:
        if not named_profile_has_identity(own):
            return []
    except OSError:
        return []
    try:
        deleted = live_only and named_profile_is_deleted(own)
    except PermissionError:
        deleted = False  # the tombstone folder is denied too; a running backend's own profile is live
    return [] if deleted else [own]


def _require_plugin(plugin: str) -> str:
    if not isinstance(plugin, str) or not plugin.strip():
        raise ValueError("plugin must be a non-empty plugin name")
    return plugin.strip()


def _require_profile(profile: str) -> str:
    from hermes_cli.profiles import normalize_profile_name
    name = normalize_profile_name(profile)
    if not _is_profile_id(name):
        raise ValueError(f"'{profile}' is not a valid profile id")
    return name


def _publish_new(path: Path, payload: dict) -> bool:
    """Write *payload* to *path* only where no file is yet; False when one is.

    The payload is written whole under a dot-prefixed name, which readers skip, and hard-linked
    into place: a link never replaces an existing file, where a POSIX rename would.
    """
    from utils import atomic_json_write, fsync_directory
    staged = path.with_name(f".{path.stem}.{os.getpid()}.{os.urandom(4).hex()}.new")
    try:
        atomic_json_write(staged, payload)
        try:
            os.link(staged, path)
        except FileExistsError:
            return False
        except (OSError, AttributeError):
            # No hard links on this filesystem (FAT, Android app storage) or no os.link at all
            # (Termux's Python): rename into place, which cannot tell two first writers apart.
            atomic_json_write(path, payload, fsync_dir=True)
            return True
        fsync_directory(path.parent)
        return True
    finally:
        with contextlib.suppress(OSError):
            staged.unlink()


def mark_profile_run_elsewhere(profile: str, plugin: str, *, root: str | Path | None = None) -> RunElsewhere:
    """Record that *plugin* runs *profile*'s backend elsewhere, so this host stops running it.

    Keeps ``since`` when *plugin* already marked the profile; raises ``ValueError`` when another
    plugin did, also when both found no marker and the other's landed first. Running host services
    drop the profile at their next rescan; a running host gateway drops a named profile at once
    through ``gateway.control_socket.request_unserve_profile``. The host gateway runs as the default
    profile, so stop it before marking ``default``.
    """
    from utils import atomic_json_write
    name, plugin = _require_profile(profile), _require_plugin(plugin)
    folder = run_elsewhere_dir(root)
    path = folder / f"{name}{_SUFFIX}"
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        # Host services that run as another local user must be able to list it: a permission
        # error reads as "this process is the backend running elsewhere" and refuses nothing.
        os.chmod(folder, 0o755)
    current = _read_entry(folder, name) if name in _read_folder(folder).names else None
    if current is None:
        if _publish_new(path, {"plugin": plugin, "since": now}):
            return RunElsewhere(name, path, plugin, now)
        current = _read_entry(folder, name)  # another writer's marker landed first: it decides
    if current.plugin not in (None, plugin):
        raise ValueError(f"profile '{name}' already runs elsewhere under the '{current.plugin}' plugin")
    since = current.since if current.plugin == plugin and current.since else now
    atomic_json_write(path, {"plugin": plugin, "since": since}, fsync_dir=True)
    return RunElsewhere(name, path, plugin, since)


def clear_profile_run_elsewhere(profile: str, plugin: str, *, root: str | Path | None = None) -> bool:
    """Remove *plugin*'s marker for *profile*; True when one was removed. Raises ``ValueError``
    when the marker names another plugin. Clear it only once the backend elsewhere has stopped."""
    name, plugin = _require_profile(profile), _require_plugin(plugin)
    folder = run_elsewhere_dir(root)
    path = folder / f"{name}{_SUFFIX}"
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False  # nothing to remove; a marker published from here on is not this call's to delete
    current = _read_entry(folder, name)
    if current.plugin is not None and current.plugin != plugin:
        raise ValueError(f"profile '{name}' runs elsewhere under the '{current.plugin}' plugin, not '{plugin}'")
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
