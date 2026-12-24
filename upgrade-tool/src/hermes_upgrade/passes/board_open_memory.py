"""One board's open state and its root-scoped discovery and SQLite helpers."""

import hashlib
import json
import re
import sqlite3
import stat
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import tzinfo
from pathlib import PurePath, PurePosixPath
from shutil import copyfileobj
from typing import Literal, Never
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ruamel.yaml import YAMLError as RuamelError
from yaml import YAMLError, safe_load

from hermes_upgrade.engine.api import EntryInfo, HomeView, StepContext, StoreFamilyError, UpgradeError
from hermes_upgrade.lib import effective_config, envfile, sqlitex
from hermes_upgrade.lib.writers import config, since
from hermes_upgrade.passes.api import Member, PassState, StopMember
from hermes_upgrade.passes.machine import Machine


@dataclass(slots=True)
class Memory:
    header_fault: str | None = None
    integrity_messages: tuple[str, ...] | None = None
    bad_board: bool = False
    set_wal: bool = False
    mode_repair: bool = False
    repair: Callable[[], None] | None = None
    open_error: Exception | None = None
    unavailable: str | None = None
    committed_prefix: bool = False
    backup: DiagnosticBackup | None = None
    discard_on_stop: bool = False
    finish_open: Callable[[], None] | None = None
    journal_unknown: bool = False


type State = PassState[Memory]


@dataclass(slots=True)
class ProbeState:
    error: sqlite3.Error | None = None
    committed: bool = False


class EngineReadError(UpgradeError):
    """An untyped error from the view, not from copied Hermes code."""


@contextmanager
def engine_read():
    try:
        yield
    except UpgradeError:
        raise
    except Exception as exc:
        raise EngineReadError(str(exc)) from exc

# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:548-559,713-735; changes: POSIX overlay keys.
_SLUG = re.compile(r"^[a-z0-9][a-z0-9\-_]{0,63}$")
_BOARDS = "kanban/boards"
_DEFAULT = "kanban.db"
PARENT_ERROR = "board directory or ancestor is not owner-writable and searchable"
PATH_ERROR = "K01: board path cannot be resolved"
SELECTION_UNKNOWN = "K15: Kanban board selection could not be determined; boards were left for Hermes."


class StoredPathDenied(Exception):
    """The stored directory entry prevents a further lookup."""


def _denies(entry: EntryInfo, bits: int) -> bool:
    return entry.mode is not None and entry.owned_by_effective_user is not False and entry.mode & bits != bits


def _walk_path(home: HomeView, key: str) -> tuple[PurePath, EntryInfo | None, EntryInfo | None]:
    """Resolve in-scope links without statting beneath an unsearchable directory.

    Return the destination, leaf metadata, and the nearest existing parent.
    Exterior targets are returned for classification but never inspected.
    """
    root = cursor = PurePath(home.location())
    entry = home.info("", follow_symlinks=False)
    parent = entry
    pending = deque(PurePosixPath(key).parts)
    hops = 0
    while pending:
        part = pending.popleft()
        if entry is not None:
            if entry.kind != "dir" or _denies(entry, stat.S_IXUSR):
                raise StoredPathDenied(key)
            parent = entry
        if part == "..":
            cursor = cursor.parent
        else:
            cursor /= part
        if not cursor.is_relative_to(root):
            return cursor.joinpath(*pending), None, None
        relative = cursor.relative_to(root)
        entry = home.info(relative.as_posix() if relative.parts else "", follow_symlinks=False)
        if entry is not None and entry.kind == "symlink":
            hops += 1
            if hops > 40 or entry.link_target is None:
                raise ValueError(f"cannot resolve board path: {key!r}")
            link = PurePath(entry.link_target)
            if link.is_absolute():
                if not link.is_relative_to(root):
                    return link.joinpath(*pending), None, None
                target = link.relative_to(root)
            else:
                target = relative.parent / link
            pending.extendleft(reversed(target.parts))
            cursor = root
            entry = parent = home.info("", follow_symlinks=False)
    return cursor, entry, parent


def blocked_parent(home: HomeView, key: str, machine: Machine) -> bool:
    if not machine.platform.posix_modes:
        return False
    parent_key = PurePosixPath(key).parent
    try:
        _, entry, ancestor = _walk_path(home, parent_key.as_posix())
    except StoredPathDenied:
        return True
    except ValueError:
        return False  # The destination resolver reports loops separately.
    parent = entry or ancestor
    return parent is not None and (parent.kind != "dir" or _denies(parent, stat.S_IWUSR | stat.S_IXUSR))


def _mapping(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def settings(ctx: StepContext) -> dict:
    return _root_config(ctx) or {}


def _root_config(ctx: StepContext) -> dict | None:
    return _config(ctx.root, ctx.target)


def _config(home: HomeView, target: str) -> dict | None:
    try:
        return (
            config.load(target, home.read_bytes("config.yaml"))
            if home.is_file("config.yaml")
            else {}
        )
    except ValueError, RuamelError, YAMLError:
        return None


def _env(home: HomeView) -> envfile.EnvFile:
    return envfile.parse(home.read_text(".env") if home.is_file(".env") else "")


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:832-868; changes: only archive flag needed.
def _archived(home: HomeView, parent: str, target: str) -> bool:
    path = f"{parent}/board.json"
    try:
        physical, entry, _ = _walk_path(home, path)
    except StoredPathDenied:
        return False
    if entry is None or entry.kind != "file" or _denies(entry, stat.S_IRUSR):
        return False
    try:
        key = physical.relative_to(home.location()).as_posix()
        raw = home.read_bytes(key).decode("utf-8-sig" if since(target, "0.21.6") else "utf-8")
        return bool(_mapping(json.loads(raw)).get("archived"))
    except json.JSONDecodeError:
        return False


# v2026.8.13:hermes_cli/kanban_db.py:956-997; v1.0.2:gateway/kanban_watchers_common.py:37-46.
# Fall back only for stored metadata conditions, never for overlay I/O.
def listed(home: HomeView, target: str, umbrella: str = "") -> tuple[tuple[str, bool], ...]:
    # The caller discards the entire list after a decode failure.
    default = f"{umbrella}/{_DEFAULT}" if umbrella else _DEFAULT
    boards = f"{umbrella}/{_BOARDS}" if umbrella else _BOARDS
    try:
        _archived(home, f"{boards}/default", target)
    except UnicodeDecodeError:
        return ()
    try:
        return tuple(_listed(home, target, default, boards))
    except UnicodeDecodeError:
        return ((default, False),)


def _listed(home: HomeView, target: str, default: str, boards: str) -> Iterator[tuple[str, bool]]:
    yield default, False
    seen = {"default"}
    try:
        _, entry, _ = _walk_path(home, boards)
    except StoredPathDenied:
        return
    if entry is None or entry.kind != "dir" or _denies(entry, stat.S_IRUSR | stat.S_IXUSR):
        return
    for child in sorted(home.iterdir(boards), key=lambda path: PurePosixPath(path).name.lower()):
        try:
            _, entry, _ = _walk_path(home, child)
        except StoredPathDenied:
            continue
        if entry is None or entry.kind != "dir" or _denies(entry, stat.S_IXUSR):
            continue
        slug = PurePosixPath(child).name.strip().lower()
        if not _SLUG.match(slug) or slug in seen:
            continue
        if not home.exists(f"{child}/board.json") and (
            since(target, "0.21.6") or not home.exists(f"{child}/kanban.db")
        ):
            continue
        parent = f"{boards}/{slug}"
        archived = _archived(home, parent, target)
        if not archived:
            yield f"{parent}/kanban.db", archived
        seen.add(slug)


# v1.0.2:gateway/kanban_watchers_dispatcher.py:273-295 and kanban_watchers_notifier.py:271-309.
# The driver opens the owner/dispatcher destinations, not interactive dashboard archive counts.
def members(ctx: StepContext) -> Iterator[Member]:
    root = ctx.root
    selection = _selection(ctx, dispatch=True)
    if selection is None:
        yield BoardMember(root, "kanban#selection", problem=SELECTION_UNKNOWN)
        return
    pin, boards = selection
    if pin is not None and not pin.is_relative_to(root.location()):
        return
    selected: dict[str, set[str]] = {}
    rejected: set[str] = set()
    for index, (key, _) in enumerate(boards):
        destination = pin.relative_to(root.location()).as_posix() if pin is not None else key
        if blocked_parent(root, destination, Machine.current()):
            if destination not in rejected:
                rejected.add(destination)
                yield BoardMember(root, destination, problem=PARENT_ERROR)
            continue
        try:
            physical = local_board_key(root, root.location(destination))
        except (ValueError, StoredPathDenied):
            if destination not in rejected:
                rejected.add(destination)
                yield BoardMember(root, destination, problem=PATH_ERROR)
            continue
        if physical is None:
            continue
        if index and not root.exists(destination) and _refuses_creation(root, ctx.target, key):
            continue
        selected.setdefault(physical, set()).add(destination)
    linked: dict[tuple[int | None, int | str], list[str]] = {}
    eligible: list[tuple[str, tuple[int | None, int | str] | None]] = []
    for physical, aliases in selected.items():
        if under_held_home(ctx, physical):
            continue
        if any(ctx.evidence.later_than(root.id, key, ctx.target) for key in aliases | {physical}):
            continue
        info = root.info(physical)
        identity = None
        if info and (info.nlink or 0) > 1:
            identity = (info.dev, info.ino) if info.ino else (None, physical)
            linked.setdefault(identity, []).append(physical)
        eligible.append((physical, identity))
    for physical, identity in eligible:
        if identity is None:
            yield BoardMember(root, physical)
        elif physical == linked[identity][0]:
            paths = ", ".join(sorted(linked[identity]))
            yield BoardMember(root, physical, problem=f"K14: hard-linked board group withheld: {paths}")


@dataclass(slots=True)
class Diagnostics:
    """Shared by every view-bound copy of one member: its admission finds damage, its write open uses
    the backup destinations that were declared for it."""

    damaged: bool = False
    plan: DiagnosticPlan | None = None


@dataclass(frozen=True, slots=True)
class BoardMember(Member):
    problem: str | None = None
    diagnostics: Diagnostics = field(default_factory=Diagnostics, compare=False)


_SWITCHES = ("HERMES_KANBAN_HOME", "HERMES_KANBAN_DB", "HERMES_KANBAN_DISPATCH_IN_GATEWAY")


def _startup_env(ctx: StepContext, machine: Machine) -> dict:
    # The tagged startup overlays the home .env, then managed .env, on the process.
    raw_home = ctx.root.read_bytes(".env") if ctx.root.is_file(".env") else b""
    env = {key: machine.hermes_env(key) for key in _SWITCHES}
    env["HERMES_HOME"] = ctx.root.location()
    for layer in (raw_home, machine.managed_file(".env") or b""):
        for binding in envfile.bindings(layer, ctx.target, env):
            if binding.name in _SWITCHES and binding.resolved is not None:
                env[binding.name] = binding.resolved
    return env


def _selection(
    ctx: StepContext, *, dispatch: bool,
) -> tuple[PurePath | None, tuple[tuple[str, bool], ...]] | None:
    root = ctx.root
    machine = Machine.current()
    try:
        if dispatch and root.exists("ESTOP"):
            return None, ()
        env = _startup_env(ctx, machine)
        if dispatch:
            enabled = _dispatch_enabled(ctx, machine, env)
            if enabled is None:
                return None
            if not enabled:
                return None, ()
        raw_umbrella = env["HERMES_KANBAN_HOME"]
        raw_pin = env["HERMES_KANBAN_DB"] if dispatch else None
        if raw_umbrella is envfile.UNRESOLVED or raw_pin is envfile.UNRESOLVED:
            return None
        raw_umbrella = (raw_umbrella or "").strip()
        raw_pin = (raw_pin or "").strip()
        location = PurePath(root.location())
        base = _physical_pin(root, raw_umbrella) if raw_umbrella else location
        pin = _physical_pin(root, raw_pin) if raw_pin else None
        if raw_pin and (pin is None or pin in {base, location}):
            return None, ()
        if base is None:
            return None, ()
        if not base.is_relative_to(location):
            # Only the synthesized default and its explicit local pin are knowable here.
            return (pin, ((_DEFAULT, False),)) if pin is not None else (None, ())
        umbrella = "" if base == location else base.relative_to(location).as_posix()
        return pin, listed(root, ctx.target, umbrella)
    except (ValueError, RuamelError, YAMLError):
        return None, ()


# v1.0.2:hermes_cli/kanban_db_connect.py:704-734 checks the caller's slug, not the pinned path.
def _refuses_creation(home: HomeView, target: str, caller: str) -> bool:
    if caller == _DEFAULT or not since(target, "0.21.6"):
        return False
    return not home.exists(f"{PurePosixPath(caller).parent}/board.json")


def _absolute_pin(home: HomeView, pin: str) -> PurePath:
    root = PurePath(home.location())
    for prefix in ("$HERMES_HOME/", "${HERMES_HOME}/"):
        if pin.startswith(prefix):
            return root / pin.removeprefix(prefix)
    if pin.startswith("~"):
        # expanduser() uses the process user's home, not HERMES_HOME.
        try:
            return PurePath(Machine.current().expand_user(pin) or pin)
        except RuntimeError:
            pass
    return PurePath(pin)


def local_board_key(home: HomeView, pin: str) -> str | None:
    # Relative pins depend on the caller's cwd; never resolve them against the tool's cwd.
    root = PurePath(home.location())
    resolved = _physical_pin(home, pin)
    if resolved is None or resolved == root or not resolved.is_relative_to(root):
        return None
    return resolved.relative_to(root).as_posix()


def _physical_pin(home: HomeView, pin: str) -> PurePath | None:
    root = PurePath(home.location())
    path = _absolute_pin(home, pin)
    if not path.is_absolute():
        return None
    if path.is_relative_to(root) and ".." not in path.relative_to(root).parts:
        key = path.relative_to(root).as_posix()
        if blocked_parent(home, key, Machine.current()):
            return path
        return _walk_path(home, key)[0]
    cursor = PurePath(path.anchor)
    for part in path.parts[1:]:
        if part == "..":
            cursor = cursor.parent
        else:
            cursor = cursor / part
            if cursor.is_relative_to(root) and cursor != root:
                relative = cursor.relative_to(root).as_posix()
                if blocked_parent(home, relative, Machine.current()):
                    return path
                cursor = _walk_path(home, relative)[0]
    return cursor


def _dispatch_enabled(ctx: StepContext, machine: Machine, env: dict) -> bool | None:
    home = ctx.root
    disabled = env["HERMES_KANBAN_DISPATCH_IN_GATEWAY"]
    if isinstance(disabled, str) and disabled.strip().lower() in {"0", "false", "no", "off"}:
        return False

    if home.info("config.yaml", follow_symlinks=False) is not None:
        if not home.is_file("config.yaml"):
            return False
        raw = home.read_bytes("config.yaml")
        if not isinstance(safe_load(raw), dict):
            return False
        config.load(ctx.target, raw)
    effective = effective_config.read_home(ctx.target, home, machine)
    kanban = effective_config.lookup(effective, "kanban", {})
    if kanban is envfile.UNRESOLVED or kanban is effective_config.NOT_REPRODUCIBLE:
        return None
    if not isinstance(kanban, dict):
        return False
    enabled = effective_config.lookup(kanban, "dispatch_in_gateway", True)
    journal = effective_config.lookup(effective, "database.journal_mode")
    if enabled is envfile.UNRESOLVED:
        return None
    if not enabled:
        return False
    if disabled is envfile.UNRESOLVED or journal is envfile.UNRESOLVED:
        return None
    return True


def outside_pin_entries(ctx: StepContext) -> Iterator[str]:
    selection = _selection(ctx, dispatch=True)
    if selection is None:
        return
    pin, boards = selection
    if boards and pin is not None and not pin.is_relative_to(ctx.root.location()):
        yield _DEFAULT


# Copied from hermes-agent v2026.8.13 hermes_cli/sqlite_runtime.py:17-39, hermes_state.py:906-929,1000-1055;
# v2026.9.14 hermes_state_wal.py:183,305-312; v0.23.2 hermes_state_wal.py:199-232,404-409;
# changes: inspect the installed config and mount, never the staging mount.
def sqlite_vulnerable(machine: Machine) -> bool:
    version = machine.sqlite_version
    return not (version >= (3, 51, 3) or (3, 50, 7) <= version < (3, 51) or (3, 44, 6) <= version < (3, 45))


def cross_vm(ctx: StepContext, member: Member, machine: Machine) -> bool:
    return since(ctx.target, "0.21.3") and machine.mount_type(member.home.location(member.key)) in {
        "virtiofs", "fuse.virtiofs", "9p", "9p2000", "9p2000.l", "9p2000.u",
    }


def configured_journal_mode(ctx: StepContext, machine: Machine) -> str | None:
    effective, _, _ = _effective_settings(ctx, ctx.root, machine, settings(ctx))
    raw = _mapping(effective.get("database")).get("journal_mode")
    return raw.strip().lower() if isinstance(raw, str) else None


def wants_wal(ctx: StepContext, member: Member, machine: Machine) -> bool:
    raw = configured_journal_mode(ctx, machine)
    mount = machine.mount_type(member.home.location(member.key))
    if cross_vm(ctx, member, machine):
        return False
    if (
        since(ctx.target, "0.23.2")
        and _root_config(ctx) is not None
        and raw is None
        and mount in {"nfs", "nfs4", "cifs", "smb", "smb2", "smb3", "sshfs", "fuse.sshfs"}
    ):
        return False
    return raw != "delete" and not sqlite_vulnerable(machine)


# v1.0.2:hermes_cli/kanban_db_connect.py:55-78 (also v2026.8.13:kanban_db.py:1574-1595).
def busy_timeout(home: HomeView, machine: Machine) -> int:
    name = "HERMES_KANBAN_BUSY_TIMEOUT_MS"
    raw = _env(home).get(name)
    if raw is None:
        raw = machine.hermes_env(name)
    try:
        parsed = int(raw) if raw is not None else 0
        return parsed if parsed >= 1 else 120000
    except ValueError:
        return 120000


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2983-3003; changes: fixed in-range pause.
def _write_boundary(db: sqlite3.Connection, sql: str, machine: Machine) -> None:
    for attempt in range(6):
        try:
            db.execute(sql)
            return
        except sqlite3.OperationalError as exc:
            if attempt == 5 or not any(
                marker in str(exc).lower() for marker in ("database is locked", "database is busy")
            ):
                raise
            machine.pause(0.085)


# v1.0.2:hermes_cli/kanban_db_connect.py:1223-1248; use the overlay's staged file stat.
def _check_extent(db: sqlite3.Connection, home: HomeView, key: str) -> None:
    try:
        mode = db.execute("PRAGMA journal_mode").fetchone()
        if mode and mode[0] == "wal":
            return
        logical = db.execute("PRAGMA page_count").fetchone()[0] * db.execute("PRAGMA page_size").fetchone()[0]
    except sqlite3.Error:
        return
    with engine_read():
        entry = home.info(key)
    if entry and entry.size is not None and logical > entry.size:
        raise sqlite3.DatabaseError("torn-extend detected: database shorter than its page count")


# v2026.8.13:hermes_cli/kanban_db.py:3053-3078; v1.0.2:kanban_db_connect.py:1324-1343.
@contextmanager
def write_txn(db: sqlite3.Connection, home: HomeView, key: str, machine: Machine) -> Iterator[None]:
    _write_boundary(db, "BEGIN IMMEDIATE", machine)
    try:
        yield
        _write_boundary(db, "COMMIT", machine)
    except Exception:
        with suppress(sqlite3.OperationalError):
            db.execute("ROLLBACK")
        raise
    _check_extent(db, home, key)


def names(db: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in db.execute(f"PRAGMA table_info({sqlitex.q(table)})")}


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2499-2643,2662-2728; changes: share ADD helper.
def add(db: sqlite3.Connection, table: str, ddl: str) -> bool:
    name = ddl.split(maxsplit=1)[0]
    if name in names(db, table):
        return False
    try:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {ddl}")
    except sqlite3.OperationalError as exc:
        if "duplicate column name" in str(exc).lower():
            return False
        raise
    return True


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2027-2070; changes: return immutable names.
_INDEX_ERRORS = (
    re.compile(r"^wrong # of entries in index (?P<index>.+)$"),
    re.compile(r"^row \d+ missing from index (?P<index>.+)$"),
)


def repairable_indexes(messages: tuple[str, ...] | None) -> tuple[str, ...]:
    indexes: dict[str, None] = {}
    for message in messages or ():
        if not message.strip():
            continue
        for pattern in _INDEX_ERRORS:
            if match := pattern.match(message.strip()):
                index = match.group("index").strip()
                if index:
                    indexes[index] = None
                break
        else:
            return ()
    return tuple(indexes)


_MEMBERS = ("", "-wal", "-shm")


@dataclass(frozen=True, slots=True)
class DiagnosticBackup:
    present: bool
    errors: tuple[str, ...] = ()


NO_BACKUP = DiagnosticBackup(False, ("its destination could not be established; none was written",))


def _copy_diagnostic(home: HomeView, src: str, dst: str) -> str | None:
    # Allocate the destination before the best-effort copy; allocation failures are fatal. A side entry
    # left beside the board is only read: the engine stages none of a store's companions on its own.
    undo = home.savepoint(dst)
    try:
        destination = home.create(dst)
    except StoreFamilyError as exc:
        if not dst.endswith(_MEMBERS[1:]):
            raise
        return type(exc).__name__  # beside an earlier backup of the same image
    try:
        with destination.open("wb") as writer:
            if src.endswith(_MEMBERS[1:]):
                writer.write(home.read_bytes(src))
            else:
                with home.writable(src).open("rb") as reader:
                    copyfileobj(reader, writer)
    except OSError as exc:
        undo()
        return type(exc).__name__
    return None


# Original: the parents the first open creates, outermost first; declared and created from one list.
def missing_parents(home: HomeView, key: str) -> tuple[str, ...]:
    parents = [p.as_posix() for p in PurePosixPath(key).parents if p.parts and not home.is_dir(p.as_posix())]
    return tuple(reversed(parents))


def _physical_key(home: HomeView, key: str) -> str:
    root = PurePosixPath(home.location())
    physical = PurePosixPath(home.location(key))
    return physical.relative_to(root).as_posix() if physical.is_relative_to(root) else key


def _corrupt_backup(key: str, token: str) -> str:
    return f"{key}.corrupt.{token}.bak"


@dataclass(frozen=True, slots=True)
class DiagnosticPlan:
    backup: str
    victims: tuple[str, ...]  # entries of the oldest backups that retention removes
    mode: int | None  # of the board as stored


_LOOKUP_FAILED = (OSError, ValueError, sqlite3.Error, UpgradeError)

# Original: what backup_corrupt may publish or prune, looked up before a damaged board is opened for
# write. The name is the digest of the staged image, which the engine computes read-only: store_digest
# recovers the family on a private copy with the statements staging runs. The release catches a failed
# hash or listing (v2026.8.13:hermes_cli/kanban_db.py:1986-1992,2156-2176): a failed lookup gives no
# plan, so no backup is written or claimed (K12), and a failed listing prunes nothing.
def plan_backup(home: HomeView, key: str) -> DiagnosticPlan | None:
    try:
        key = _physical_key(home, key)
        entry = home.info(key)
        if entry is None or entry.kind != "file" or not entry.size:
            return None
        backup = _corrupt_backup(key, home.store_digest(key)[:16])
        fresh = not home.exists(backup)
    except _LOOKUP_FAILED:
        return None
    victims = ()
    if fresh:
        with suppress(*_LOOKUP_FAILED):
            victims = tuple(path + suffix for path in _pruned(home, key, backup) for suffix in _MEMBERS
                            if home.exists(path + suffix))
    return DiagnosticPlan(backup, victims, entry.mode)


# Original: the declaration of a member whose admission found damage; a healthy board has none.
def diagnostic_destinations(member: Member) -> Iterator[str]:
    if not isinstance(member, BoardMember) or not member.diagnostics.damaged:
        return
    plan = member.diagnostics.plan = plan_backup(member.home, member.key)
    if plan is not None:
        yield from (plan.backup + suffix for suffix in _MEMBERS)
        yield from plan.victims


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:1944-2017;
# changes: hash and copy the private recovered image, not the live file.
def backup_corrupt(member: Member, plan: DiagnosticPlan | None) -> DiagnosticBackup:
    home = member.home
    if plan is None:
        return NO_BACKUP
    backup = plan.backup
    # A second look at what the plan decided, over the image that is staged by now. The release repairs
    # the index also when its fingerprint cannot be read (v2026.8.13:hermes_cli/kanban_db.py:1986-1993,
    # 2174-2185): a look that fails, like another answer, is no backup. Staging the image and creating
    # or writing a backup are no looks; their failure is fatal.
    image = home.writable(member.key)
    try:
        key = _physical_key(home, member.key)
        with image.open("rb") as stream:
            token = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
        if backup != _corrupt_backup(key, token):
            return NO_BACKUP  # not the image the declared name stands for
        present = frozenset(suffix for suffix in _MEMBERS if home.exists(backup + suffix))
        sides = tuple(s for s in _MEMBERS[1:] if s not in present and home.is_file(key + s))
        kept = "" not in present or home.is_file(backup)  # one made below is there without another look
    except _LOOKUP_FAILED:
        return NO_BACKUP
    failures = []
    undo = []
    # Side entries first: the engine reserves the companion names of a database that is already there.
    for suffix in sides:
        undo.append(home.savepoint(backup + suffix))
        if error := _copy_diagnostic(home, key + suffix, backup + suffix):
            failures.append(f"{suffix} copy failed ({error})")
    if "" not in present:
        if error := _copy_diagnostic(home, key, backup):
            for restore in reversed(undo):
                restore()
            return DiagnosticBackup(False, (f"main copy failed ({error})",))
        if plan.mode is not None:
            home.chmod(backup, plan.mode)
        for path in plan.victims:
            # The release prunes each entry as it can. One that cannot be looked up again stays: remove()
            # looks before it stages the deletion.
            with suppress(OSError):
                home.remove(path)
    return DiagnosticBackup(kept, tuple(failures))


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:1896-1941; changes: the selection
# only; plan_backup lists it and backup_corrupt removes it.
def _pruned(home: HomeView, key: str, keep: str) -> list[str]:
    old = {
        path: entry.mtime_ns or 0
        for path in home.glob(f"{key}.corrupt.*.bak")
        if path != keep and (entry := home.info(path)) and entry.kind == "file"
    }
    return sorted(old, key=old.__getitem__, reverse=True)[9:]


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2073-2103;
# changes: use staged connection, roll failed repair back without publishing an invalid staged image.
def repair_indexes(db: sqlite3.Connection, indexes: tuple[str, ...]) -> None:
    with sqlitex.savepoint(db):
        try:
            for name in indexes:
                db.execute(f"REINDEX {sqlitex.q(name)}")
        except sqlite3.Error:
            db.execute("REINDEX")
        if integrity_messages(db) != ("ok",):
            raise sqlite3.DatabaseError("Board still fails integrity check after REINDEX")


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2038-2041; changes: immutable result.
def integrity_messages(db: sqlite3.Connection) -> tuple[str, ...]:
    return tuple(str(row[0]) for row in db.execute("PRAGMA integrity_check") if row[0] is not None)


# Original: common ordered phase execution; only tagged tables of statements vary.
@dataclass(frozen=True, slots=True)
class Declaration:
    schema: str
    early: tuple[str, ...]
    later: tuple[str, ...]
    task_indexes: tuple[str, ...]
    notify_early: tuple[str, ...]
    notify_late: tuple[str, ...]
    run_columns: tuple[str, ...] = ()
    bare_model_override: bool = False

    def pending(self, db: sqlite3.Connection, state: State) -> bool:
        if (
            state.extra.open_error
            or state.extra.unavailable
            or state.extra.header_fault
            or state.extra.bad_board
            or state.extra.set_wal
            or state.extra.mode_repair
        ):
            return True
        objects = {row[0].lower() for row in db.execute("SELECT name FROM sqlite_schema")}
        necessary = (
            line.split()[5].split("(")[0] for line in self.schema.splitlines() if line.startswith("CREATE ")
        )
        if not objects.issuperset(necessary) or not objects.issuperset(
            [*(ddl.split()[5] for ddl in self.task_indexes), "idx_events_run"]
        ):
            return True
        for table, defs in (
            ("tasks", (*self.early, "worker_pid INTEGER", *self.later)),
            ("task_events", ("run_id INTEGER",)),
            ("kanban_notify_subs", (*self.notify_early, *self.notify_late)),
            ("task_runs", self.run_columns),
        ):
            if not names(db, table).issuperset(ddl.split()[0] for ddl in defs):
                return True
        return False

    # Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2374-2421,2499-2511;
    # changes: health inspected through the overlay, split schema script into autocommitted statements.
    def base(self, db: sqlite3.Connection, state: State) -> None:
        if state.extra.unavailable == SELECTION_UNKNOWN:
            state.ctx.owe("held", SELECTION_UNKNOWN)
            raise StopMember
        if state.extra.unavailable:
            state.stop("board-open", state.extra.unavailable if state.extra.unavailable.startswith("K14:")
                       else f"{state.key}: {state.extra.unavailable}")
        if state.extra.open_error is not None:
            stop_sql(state, state.extra.open_error, discard=False)
        backup = state.extra.backup
        if backup and backup.errors:
            errors = ", ".join(backup.errors)
            state.ctx.owe("damaged", f"K12: {state.key}: diagnostic backup: {errors}")
        if state.extra.repair is not None:
            try:
                state.extra.repair()
            except UpgradeError:
                raise
            except Exception as exc:
                with state.suppressed(type(exc), source="v1.0.2:hermes_cli/kanban_db_connect.py:461-483"):
                    raise
            else:
                state.extra.bad_board = False
                state.extra.committed_prefix = True
            if state.extra.bad_board:
                discard_keeping_repair(state.home, state.key, Machine.current())
                kept = "; diagnostic backup kept" if backup and backup.present else ""
                state.stop("K01", f"{state.key}: REINDEX did not establish a healthy board{kept}")
            assert state.extra.finish_open is not None
            try:
                state.extra.finish_open()
            except UpgradeError:
                raise
            except Exception as exc:
                stop_sql(state, exc)
        if state.extra.open_error or state.extra.header_fault or state.extra.bad_board:
            state.stop("K01", f"{state.key}: {state.extra.header_fault or 'board failed integrity check'}")
        for ddl in sqlitex.statements(self.schema):
            db.execute(ddl)
        for ddl in self.early:
            add(db, "tasks", ddl)

    # Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2546-2547; changes: separate phase.
    def worker_pid(self, db: sqlite3.Connection, state: State) -> None:
        add(db, "tasks", "worker_pid INTEGER")

    # Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2556-2643; changes: table-driven ADD loop.
    def tasks(self, db: sqlite3.Connection, state: State) -> None:
        for ddl in self.later:
            if ddl == "model_override TEXT" and self.bare_model_override:
                if "model_override" not in names(db, "tasks"):
                    db.execute("ALTER TABLE tasks ADD COLUMN model_override TEXT")
            else:
                add(db, "tasks", ddl)

    # Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2652-2684; changes: separate phase.
    def indexes_notify(self, db: sqlite3.Connection, state: State) -> None:
        for ddl in self.task_indexes:
            db.execute(ddl)
        add(db, "task_events", "run_id INTEGER")
        db.execute("CREATE INDEX IF NOT EXISTS idx_events_run ON task_events(run_id, id)")
        if names(db, "kanban_notify_subs"):
            for ddl in self.notify_early:
                add(db, "kanban_notify_subs", ddl)

    # Copied from hermes-agent v2026.9.21 hermes_cli/kanban_db_connect.py:914-936; changes: separate phase.
    def rest(self, db: sqlite3.Connection, state: State) -> None:
        for table, definitions in (("kanban_notify_subs", self.notify_late), ("task_runs", self.run_columns)):
            if names(db, table):
                for ddl in definitions:
                    add(db, table, ddl)

    def phases(self) -> dict:
        return {
            "base": self.base,
            "worker-pid": self.worker_pid,
            "tasks": self.tasks,
            "indexes-notify": self.indexes_notify,
            "rest": self.rest,
        }


# v2026.8.13:hermes_cli/kanban_db.py:2374-2378; v1.0.2:sqlite_support.py:981-1018.
# Use owner and mode bits where decisive; ACL/group access is not available in the overlay.
def permissions(home: HomeView, key: str, machine: Machine, scope: str) -> dict[str, int]:
    """Repair files before validation; a discarded store retains the tagged file mode only."""
    if not machine.platform.posix_modes:
        return {}

    paths = (key, key + "-wal", key + "-shm")
    changes = {}
    bits = stat.S_IRUSR | stat.S_IWUSR
    for path in paths:
        with engine_read():
            entry = home.info(path)
        if entry is None or entry.mode is None or entry.kind != "file" or machine.user_id == 0:
            continue
        if entry.owned_by_effective_user and entry.mode & bits != bits:
            with engine_read():
                location = PurePosixPath(home.location(path))
            if not location.is_relative_to(scope):
                raise sqlite3.OperationalError("board preflight: read-only entry outside startup home")
            changes[path] = entry.mode | bits
        elif not entry.owned_by_effective_user and not entry.mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise sqlite3.OperationalError("board preflight: non-owned entry has no write bit")
    return changes


def discard_keeping_repair(home: HomeView, key: str, machine: Machine) -> None:
    """Abandon the staged board but keep the file mode repair.

    A discard also cancels the staged chmod. The release repairs the mode before
    it opens the board, so the repair outlives an open that is given up.
    """
    home.discard(key)
    # The same check passed before anything was staged; a refusal leaves no repair to keep.
    with suppress(sqlite3.OperationalError):
        changes = permissions(home, key, machine, home.location())
        for path, mode in changes.items():
            home.chmod(path, mode)


def stop_sql(state: State, exc: Exception, *, discard: bool = True) -> Never:
    with state.suppressed(type(exc), source="v1.0.2:gateway/kanban_watchers_dispatcher.py:294-317"):
        raise exc
    if discard:
        state.extra.discard_on_stop = True
    state.stop(
        "K01", f"{state.key}: board open stopped ({getattr(exc, 'sqlite_errorname', type(exc).__name__)})"
    )


# v1.0.2:hermes_cli/config.py:1354-1407, managed_scope.py:184-206.
_ENV_REF = re.compile(r"\${([^}]+)}")


def _expand(value, lookup: Callable[[str], str | None]):
    if isinstance(value, dict):
        return {key: _expand(item, lookup) for key, item in value.items()}
    if not isinstance(value, str):
        return value

    def substitute(match: re.Match) -> str:
        ref = match[1].strip()
        if ref.startswith("env:"):
            ref = ref[4:].strip()
        elif re.match(r"^[a-z][a-z0-9_-]*:", ref):
            return match[0]
        resolved = lookup(ref) if ref else None
        return match[0] if resolved is None else resolved

    return _ENV_REF.sub(substitute, value)


def _overlay(user: dict, managed: dict) -> dict:
    merged = dict(user)
    for key, value in managed.items():
        if isinstance(value, dict) and isinstance(old := merged.get(key), dict):
            merged[key] = _overlay(old, value)
        else:
            merged[key] = value
    return merged


def _effective_timezone_settings(state: State) -> tuple[dict, str | None, str | None]:
    return _effective_settings(state.ctx, state.home, state.machine, settings(state.ctx))


def _effective_settings(ctx: StepContext, home: HomeView, machine: Machine, data: dict):
    env = _env(home)

    try:
        managed_env = envfile.parse((machine.managed_file(".env") or b"").decode("utf-8-sig"))
    except UnicodeError:
        managed_env = envfile.parse("")

    def process(name: str) -> str | None:
        value = managed_env.get(name)
        if value is None and (name.startswith("HERMES_") or name == "KUBERNETES_SERVICE_HOST"):
            value = machine.hermes_env(name)
        return value

    def user_lookup(name: str) -> str | None:
        value = env.get(name)
        return value if value is not None else process(name)

    user = _expand(data, user_lookup)
    try:
        managed = _mapping(safe_load((machine.managed_file("config.yaml") or b"").decode("utf-8-sig")))
    except UnicodeError, YAMLError:
        managed = {}
    timezone_env = managed_env.get("HERMES_TIMEZONE")
    if timezone_env is None:
        timezone_env = user_lookup("HERMES_TIMEZONE")
    mux_env = managed_env.get("GATEWAY_MULTIPLEX_PROFILES")
    if mux_env is None:
        mux_env = env.get("GATEWAY_MULTIPLEX_PROFILES")
    return _overlay(user, _expand(managed, process)), timezone_env, mux_env


# v1.0.2:hermes_time.py:87-149 and gateway/config.py:47-61,866-873.
def conversion_zone(state: State) -> tzinfo | None:
    data, timezone_env, mux_env = _effective_timezone_settings(state)
    mux = (mux_env or "").strip().lower()
    configured = data.get("multiplex_profiles")
    if configured is None:
        configured = _mapping(data.get("gateway")).get("multiplex_profiles", False)
    if mux in {"true", "yes", "on", "1"}:
        multiplex = True
    elif mux in {"false", "no", "off", "0"}:
        multiplex = False
    else:
        token = str(configured).strip().lower()
        multiplex = (
            (token not in {"false", "no", "off", "0"}) if isinstance(configured, str) else bool(configured)
        )
    name = "" if multiplex else (timezone_env or "").strip()
    if not name and isinstance(data.get("timezone"), str):
        name = data["timezone"].strip()
    if name:
        try:
            return ZoneInfo(name)
        except ValueError, ZoneInfoNotFoundError:
            pass
    return None


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2862-2874; changes: tuple row access.
def _drifted(db: sqlite3.Connection, table: str) -> bool:
    for _, name, typ, _, _, pk in db.execute(f"PRAGMA table_info({table})"):
        if table == "kanban_notify_subs" and name == "last_event_id":
            return typ.upper() != "INTEGER"
        if table != "kanban_notify_subs" and name == "id":
            return typ.upper() != "INTEGER" or not pk
    return False


# Original: no need for a write when none of the four tagged drift predicates matches.
def needs_rebuild(db: sqlite3.Connection, specs: dict) -> bool:
    return any(_drifted(db, table) for table in specs)


# Copied from hermes-agent v2026.8.13 hermes_cli/kanban_db.py:2895-2934; changes: quoted columns.
def rebuild(db: sqlite3.Connection, state: State, specs: dict) -> None:
    for table in (t for t in specs if _drifted(db, t)):
        create, indexes = specs[table]
        old = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
        db.execute(f"ALTER TABLE {table} RENAME TO {table}_legacy")
        db.execute(create)
        new = sqlitex.columns(db, table)
        if table == "kanban_notify_subs":
            shared = ", ".join(sqlitex.q(c) for c in old if c in new and c != "last_event_id")
            db.execute(
                f"INSERT INTO {table} ({shared}, last_event_id) "
                f"SELECT {shared}, COALESCE(CAST(last_event_id AS INTEGER), 0) FROM {table}_legacy"
            )
        else:
            shared = ", ".join(sqlitex.q(c) for c in old if c in new and c != "id")
            db.execute(f"INSERT INTO {table} ({shared}) SELECT {shared} FROM {table}_legacy")
        db.execute(f"DROP TABLE {table}_legacy")
        for index in indexes:
            db.execute(index)


# v2026.8.13:hermes_cli/config.py:357-381,799-837;
# v2026.9.21:hermes_constants.py:1040-1077,1476-1496.
def existing_boards(ctx: StepContext) -> Iterator[Member]:
    seen = set()
    home = ctx.root
    selection = _selection(ctx, dispatch=False)
    if selection is None:
        return
    _, boards = selection
    for key, _ in boards:
        try:
            physical = local_board_key(home, home.location(key))
        except (OSError, ValueError):
            continue
        if physical is None or physical in seen or under_held_home(ctx, physical):
            continue
        if family_status(ctx, home, physical) == "present":
            seen.add(physical)
            yield Member(home, physical)


def under_held_home(ctx: StepContext, key: str) -> bool:
    physical = PurePath(ctx.root.location(key))
    return any(h.id in ctx.held and physical.is_relative_to(h.location()) for h in ctx.homes)


# Validate entries before a reader/stage can open or copy any SQLite family bytes.
def family_status(ctx: StepContext, home: HomeView, key: str) -> Literal["absent", "present", "unavailable"]:
    if home.linked_store_fault(key):
        return "unavailable"
    root = PurePath(ctx.root.location())
    main = "absent"
    for suffix in ("", "-wal", "-shm", "-journal"):
        path = key + suffix
        try:
            if not PurePath(home.location(path)).is_relative_to(root):
                return "unavailable"
            entry = home.info(path, follow_symlinks=False)
        except ValueError:
            return "unavailable"
        if entry is None:
            continue
        if entry.kind != "file" or (entry.nlink or 0) > 1:
            return "unavailable"
        if not suffix:
            main = "present"
    return main
