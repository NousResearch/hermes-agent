"""PairingStore construction at a represented gateway start: active directory, then the merge.

Shared by every variant of pairing-merge-directories. The overlay never fails while staging, so
the release's crash points are decided from the entries before anything is staged. Every filesystem
call of the tagged code is modelled by what the NATIVE call returns, through the Machine's platform
family, never by the overlay's generic semantics: ``Path.exists()`` / ``is_file()`` are False on a
link loop (the overlay reports a loop as ValueError), ``Path.glob('*.json')`` yields nothing for a
directory it cannot list, and matches case-insensitively on Windows only.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from hermes_upgrade.engine.api import EntryInfo, HomeView
from hermes_upgrade.lib.writers import Image, Platform, jsonfiles
from hermes_upgrade.passes.api import PassState

ROUTINE = "pairing-merge-directories"  # the one slot of pairing-open at every target
OLD = "pairing"
NEW = "platforms/pairing"
DAMAGE = "pairing-open"
# Damaged-input reports (credentials.md, pairing-merge-directories "Damaged input (A13)"); each is
# scoped to one path and vetoes only the remaining reruns of this slot, never the member.
UNREADABLE = "pairing-unreadable-active"  # scope: the active file left as it is
UNLISTED = "pairing-unlisted-alternate"  # scope: the alternate directory the release cannot list


@dataclass(frozen=True, slots=True)
class Memory:
    """Machine facts of the writer; ``state.invocation`` says whether a start constructs the store."""

    platform: Platform
    umask_mode: int  # mode of a directory the release creates with Path.mkdir()
    fold_case: bool = False  # Path.glob is case-insensitive (Machine.family == "win32")


@dataclass(slots=True)
class Plan:
    """What one construction does, or the crash that ends the start before it returns."""

    active: str
    create: tuple[str, ...] = ()  # missing directories, outermost first
    writes: dict[str, Image] = field(default_factory=dict)
    unreadable: tuple[str, ...] = ()  # active files the release would rewrite and the tool keeps
    unlisted: str | None = None  # the alternate directory whose listing is denied
    crash: str | None = None

    @property
    def due(self) -> bool:
        return bool(self.create or self.writes or self.unreadable or self.unlisted or self.crash)


type State = PassState[Memory]


class Crash(Exception):
    """The tagged constructor raises out of PairingStore() at this point."""


# Path.stat()-based tests (exists, is_file, is_dir) follow links; a loop is ELOOP, which they
# report as False. The overlay raises ValueError for a loop anywhere on the path.
def _stat(home: HomeView, rel: str) -> EntryInfo | None:
    try:
        return home.info(rel)
    except ValueError:
        return None


# lstat() of the entry itself; a loop in an earlier component is ELOOP (not found here).
def _lstat(home: HomeView, rel: str) -> EntryInfo | None:
    try:
        return home.info(rel, follow_symlinks=False)
    except ValueError:
        return None


def _location(home: HomeView, rel: str) -> str | None:
    try:
        return home.location(rel)
    except ValueError:
        return None


_JSON = {fold: re.compile(r"(?s:.*\.json)\Z", re.IGNORECASE if fold else 0) for fold in (False, True)}


# Copied from CPython Lib/pathlib (3.12-3.14) Path.glob('*.json') as the release calls it on a
# directory; changes: overlay listing. A wildcard segment matches every direct entry name (hidden
# ones too) with the fnmatch translation, case-insensitively where the platform folds (Windows) and
# exactly elsewhere (macOS too: pathlib treats posixpath as case-sensitive). A listing error is
# swallowed by the scandir walker: None here, so the caller can report it; glob itself yields [].
def json_children(home: HomeView, directory: str, *, fold_case: bool) -> list[str] | None:
    try:
        names = [PurePosixPath(child).name for child in home.iterdir(directory)]
    except (OSError, ValueError):
        return None
    return [name for name in names if _JSON[fold_case].match(name)]


# Copied from hermes-agent v2026.8.3 hermes_constants.py:730-776; changes: read through the overlay; an
# entry the overlay cannot stat (an OSError, or a loop) follows the release's "inspection failure
# means occupied".
def legacy_has_content(home: HomeView, rel: str) -> bool:
    try:
        entry = home.info(rel, follow_symlinks=False)
        if entry is None:
            return False
        if entry.kind == "symlink":
            entry = home.info(rel)
            if entry is None:  # dangling link
                return False
        if entry.kind != "dir":
            return True
        return next(iter(home.iterdir(rel)), None) is not None
    except (OSError, ValueError):
        return True


# Copied from hermes-agent v2026.8.3 gateway/pairing.py:330-337; changes: overlay read, injected decoding;
# v0.21.6 gateway/pairing.py:252-285 decodes utf-8-sig. Exceptions other than these two escape.
def load(home: HomeView, rel: str, *, bom: bool) -> dict:
    if _stat(home, rel) is None:  # path.exists() follows the link; False on a loop
        return {}
    try:
        data = json.loads(home.read_bytes(rel).decode("utf-8-sig" if bom else "utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


# Original: a denied read is not an empty file (credentials.md, pairing-merge-directories step 2).
def _readable(home: HomeView, rel: str) -> bool:
    try:
        home.read_prefix(rel, 1)
    except PermissionError:
        return False
    except OSError:
        return True  # any other failure is the release's own load() outcome
    return True


def _is_file(home: HomeView, rel: str) -> bool:
    entry = _stat(home, rel)
    return entry is not None and entry.kind == "file"


# Copied from hermes-agent v2026.8.3 gateway/pairing.py:340-376,421-447; changes: plan instead of I/O;
# writer by target (v2026.9.14 gateway/pairing.py:280-304 surrogate retry); denied active read kept.
# Supplemental: v2026.8.27 gateway/pairing.py:80-89,396-406,451-477; v0.21.6 :292-342; v1.0.0 :345-355.
def construct(home: HomeView, target: str, memory: Memory, *, bom: bool) -> Plan:
    active = OLD if legacy_has_content(home, OLD) else NEW
    plan = Plan(active)
    # self._dir.mkdir(parents=True, exist_ok=True)
    entry = _stat(home, active)
    if entry is None:
        parts = PurePosixPath(active).parts
        for i in range(len(parts)):
            rel = "/".join(parts[: i + 1])
            found = _stat(home, rel)
            if found is None:
                if _lstat(home, rel) is not None:  # mkdir raises on a dangling link or a loop
                    plan.crash = f"{rel} is a dangling link or a link loop"
                    return plan
                plan.create += tuple("/".join(parts[: j + 1]) for j in range(i, len(parts)))
                break
            if found.kind != "dir":
                plan.crash = f"{rel} is not a directory"
                return plan
    elif entry.kind != "dir":
        plan.crash = f"{active} is not a directory"
        return plan
    # _migrate_split_pairing_dirs(home=..., active=self._dir)
    same_old = _location(home, active) == _location(home, OLD)
    alternate = NEW if same_old else OLD
    if _stat(home, alternate) is None or _location(home, active) == _location(home, alternate):
        return plan  # `not alternate.exists()` (False on a loop) or equal resolved directories
    if _stat(home, alternate).kind != "dir":
        return plan  # glob() of a non-directory yields nothing
    names = json_children(home, alternate, fold_case=memory.fold_case)
    if names is None:
        plan.unlisted = alternate  # glob() yields nothing: no merge, no inferred content
        return plan
    unreadable = []
    try:
        for name in names:
            src = f"{alternate}/{name}"
            if not _is_file(home, src):
                continue
            merged = load(home, src, bom=bom)
            if not merged:
                continue
            dest = f"{active}/{name}"
            found = _stat(home, dest)
            if found is not None and found.kind == "dir":
                raise Crash(f"{dest} is a directory")  # os.replace onto a directory raises
            readable = found is None or _readable(home, dest)
            # What the release reads: a denied read is `{}` (it would then rewrite the file).
            current = load(home, dest, bom=bom) if readable else {}
            if {**merged, **current} == current:
                continue  # no write: also a settled readable link, which is then not damage
            link = _lstat(home, dest)
            if (link is not None and link.kind == "symlink") or not readable:
                unreadable.append(dest)  # see the variant's Deviation
                continue
            try:
                plan.writes[dest] = jsonfiles.pairing(target, merged, current, platform=memory.platform)
            except UnicodeEncodeError as error:  # before 0.21.3 the private writer raises
                raise Crash(f"{dest} cannot be encoded") from error
    except Crash as failure:
        plan.crash = str(failure)
    except (UnicodeDecodeError, ValueError, RecursionError) as failure:
        # Not JSONDecodeError: _load_json_file lets these escape the constructor.
        plan.crash = f"unparseable pairing file ({type(failure).__name__})"
    plan.unreadable = tuple(unreadable)
    return plan


# Original: stage the planned construction; directories get the release's Path.mkdir() mode.
# A damaged file is isolated (credentials.md, pairing-merge-directories "Damaged input (A13)"): the
# release merges each file on its own, so the independent files are published as the release
# publishes them, the damaged one is left byte-identical and reported once, scoped to its path.
# The scoped hold vetoes only the remaining reruns of this slot in this invocation; it is not a
# whole-member hold (nothing else of the member is withheld).
def apply(home: HomeView, state: State, plan: Plan) -> None:
    if plan.crash is not None:
        state.stop(DAMAGE, f"Pairing store construction fails as the release's does: {plan.crash}.")
    for rel in plan.create:
        home.mkdir(rel, mode=state.extra.umask_mode)
    for dest, image in plan.writes.items():
        home.write_bytes(dest, image.data)
        if image.mode is not None:
            home.chmod(dest, image.mode)
    for dest in plan.unreadable:
        state.hold(
            f"{UNREADABLE}:{dest}",
            "Active pairing file left unchanged: the release would rewrite it without its current "
            "content (read denied) or replace the link.",
            blocks=(ROUTINE,),
        )
    if plan.unlisted is not None:
        state.hold(
            f"{UNLISTED}:{plan.unlisted}",
            "Alternate pairing directory cannot be listed; nothing was merged from it, as the "
            "release's directory scan finds nothing there.",
            blocks=(ROUTINE,),
        )
