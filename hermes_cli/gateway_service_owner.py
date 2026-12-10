"""Who may write a gateway service definition (systemd unit, launchd plist).

A service definition pins the ``HERMES_HOME`` its gateway runs with. Service names are derived from the
home (bare / profile name / path hash), and two homes can still resolve to the same name: a custom root's
``<root>/profiles/<name>`` takes the same ``hermes-gateway-<name>`` unit as ``~/.hermes/profiles/<name>``.
Every gateway boot refreshes "its" unit, so a scratch or E2E gateway started from such a home rewrote the
real install's unit to point at the scratch directory, and the real gateway failed on its next restart.

The rule: a definition that pins a home is written only by a process acting for that home. Uninstall
already refused a unit pinning another home (``_systemd_unit_belongs_to_current_home``); the writers now
refuse the same way. ``hermes gateway install --force-unit-path`` is the explicit repoint.
"""

from __future__ import annotations

import os
import plistlib
import re
import shlex
import stat
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from xml.parsers.expat import ExpatError

# Top-level: the update's post-swap gateway resume must not import from the replaced tree.
from hermes_cli.gateway_launcher_viability import refuse_unbootable_launcher_write
from hermes_cli.gateway_systemd_unit_text import repair_command_prefix


def pinned_home(definition_path: Path) -> str | None:
    """``HERMES_HOME`` pinned by the systemd unit or launchd plist at *definition_path*, or None."""
    if definition_path.suffix == ".plist":
        try:
            with definition_path.open("rb") as fh:
                data = plistlib.load(fh)
        except (OSError, ValueError, ExpatError):  # unreadable / not a plist: pins nobody
            return None
        env = data.get("EnvironmentVariables") if isinstance(data, dict) else None
        value = env.get("HERMES_HOME") if isinstance(env, dict) else None
        return (str(value).strip() or None) if value is not None else None
    from hermes_cli import gateway as gw
    return gw._hermes_home_pinned_by_unit(definition_path)


def _resolve(raw: str | Path) -> Path | None:
    try:
        return Path(raw).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def service_home_for_unit(unit_path: Path, system: bool) -> Path:
    """The ``HERMES_HOME`` this process acts for when it writes the systemd unit at *unit_path*.

    User scope: its own home. System scope: an explicit ``HERMES_HOME`` remapped to the unit's ``User=``
    account the way ``generate_systemd_unit`` pins it; with none (``sudo`` strips it, HOME=/root), the
    unit's own pinned home, which is the only thing naming the install being operated on. Pure: it never
    adopts the unit's home into ``os.environ``, so a check on this value compares caller and unit.
    """
    from hermes_cli import gateway as gw

    if not system:
        return gw.get_hermes_home()
    if not os.environ.get("HERMES_HOME", "").strip():
        pinned = pinned_home(unit_path) if unit_path.exists() else None
        return Path(pinned).expanduser() if pinned else gw.get_hermes_home()
    user = gw._read_systemd_user_from_unit(unit_path)
    if not user:
        return gw.get_hermes_home()
    try:
        home_dir = gw._system_service_identity(run_as_user=user)[2]
    except ValueError:  # unknown User=: generate_systemd_unit refuses the same way
        return gw.get_hermes_home()
    return Path(gw._hermes_home_for_target_user(home_dir))


def definition_belongs_to_home(definition_path: Path, home: Path, action: str) -> bool:
    """False (with guidance printed) when the existing definition pins a ``HERMES_HOME`` other than *home*.

    A missing definition, or one that pins no home (hand-written, pre-pinning), belongs to nobody else.
    """
    if not definition_path.exists():
        return True
    raw = pinned_home(definition_path)
    if raw is None or _resolve(raw) == _resolve(home):
        return True
    print(f"✗ Refusing to {action} {definition_path}: it runs HERMES_HOME={raw}, "
          f"but this process has HERMES_HOME={home}.")
    print("  That file is another install's gateway. Use that install, or pass --force-unit-path")
    print("  to `hermes gateway install` if you really mean to repoint it at this home.")
    return False


def unit_belongs_to_caller(unit_path: Path, system: bool, action: str, run_as_user: str | None = None) -> bool:
    """``definition_belongs_to_home`` for the systemd unit at *unit_path*, judged against the home this
    process would pin there (``run_as_user``'s for an explicit ``--system --run-as-user`` install)."""
    from hermes_cli import gateway as gw

    home = service_home_for_unit(unit_path, system)
    if system and run_as_user:
        try:
            home = Path(gw._hermes_home_for_target_user(gw._system_service_identity(run_as_user)[2]))
        except ValueError:
            pass  # unknown account: generate_systemd_unit refuses it later with the real error
    belongs = definition_belongs_to_home(unit_path, home, action)
    if belongs and system and action == "rewrite" and refuse_unknown_unit_account(unit_path):
        # Not rewritten, but still the unit this command acts on: the PID and restart settings read
        # next are its home's (as systemd_unit_is_current would adopt it), not this process's.
        gw._sync_hermes_home_from_systemd_unit(system=system)
        return False
    return belongs


def foreign_systemd_unit_home(system: bool) -> str | None:
    """``HERMES_HOME`` of the unit at this scope when it belongs to ANOTHER install, else None.

    A throwaway ``HOME`` used to resolve the bare ``hermes-gateway`` name (its ``.hermes`` looked native) and
    reach the account's real unit — user scope through the account-anchored unit dir, system scope
    because system units are global. Naming now follows the account home, but two homes can still share
    a name (a custom root's ``profiles/<name>``, a pre-pinning unit), so every systemd verb asks this.
    ``_sync_hermes_home_from_systemd_unit`` would adopt the unit's home and ``stop``/``restart`` would take
    the live gateway down, so it must be evaluated BEFORE that sync.

    Foreign means: the unit pins a home, it differs from this process's home, and this process's home
    is not the account's own default root. The last clause keeps the ``sudo`` remap (#108674): root's
    default home operating a unit that pins the invoking user's home is the operator, not a stranger.
    """
    from hermes_cli import gateway as gw
    unit_home = gw._hermes_home_pinned_by_unit(gw.get_systemd_unit_path(system=system))
    if not unit_home:
        return None
    try:
        unit = Path(unit_home).expanduser().resolve()
        mine = gw.get_hermes_home().resolve()
    except OSError:
        return None
    if unit == mine:
        return None
    from hermes_constants import account_default_hermes_home
    if mine == account_default_hermes_home().resolve():
        return None
    return unit_home


@dataclass
class _ServiceOperation:
    """What one service command learned adopting system units' homes (``service_operation``)."""
    caller_env: str | None  # HERMES_HOME as the operation opened (None: unset), put back at its end if it adopted
    adopted: bool = False  # True once any sync adopted a unit home during this operation
    # A noted unit home (``_home_key``, and its referent then) -> (its account or None, that referent)
    unit_homes: dict[str, tuple[str | None, str]] = field(default_factory=dict)
    unit_replies: dict[str, dict[str, str]] = field(default_factory=dict)  # service name -> User/DynamicUser
    noted: set[str] = field(default_factory=set)  # ``skips_write`` notes already printed


_operation: ContextVar[_ServiceOperation | None] = ContextVar("gateway_service_operation", default=None)


@contextmanager
def service_operation():
    """Scope of one service command (the ``gateway`` dispatcher, its install/uninstall choice wrapper,
    and each systemd verb, so a direct caller such as the setup wizard gets one too). Adoption facts
    live here and end with it, so a later command, or another profile's, starts clean; so does the
    adoption itself: ``HERMES_HOME`` goes back to the caller's value, and code after the service call
    (the wizard's config save) runs for the caller's home. Re-entering an open operation keeps it: the
    wrapper's post-uninstall choice must see what the uninstall adopted. Usable as a decorator.

    The value put back is the one the outermost operation opened with, not the one the first adoption
    replaced: ``--all`` adopts inside its temporary host scope, whose own restore must stand. The
    restore is process-wide (``os.environ``), so it serves synchronous callers only."""
    if _operation.get() is not None:
        yield
        return
    operation = _ServiceOperation(caller_env=os.environ.get("HERMES_HOME"))
    token = _operation.set(operation)
    try:
        yield
    finally:
        _operation.reset(token)
        if operation.adopted:
            if operation.caller_env is None:
                os.environ.pop("HERMES_HOME", None)
            else:
                os.environ["HERMES_HOME"] = operation.caller_env


@contextmanager
def separate_service_operations():
    """Run a block whose service calls each end their own ``service_operation``, even inside an open one.
    For an interactive flow (the gateway setup wizard) that reads and saves its own home between
    service calls: each call puts ``HERMES_HOME`` back as it returns, not when the dispatcher's
    operation ends. Usable as a decorator."""
    token = _operation.set(None)
    try:
        yield
    finally:
        _operation.reset(token)


def note_adopted_system_home(unit_home: str) -> None:
    """Record whether *unit_home*, the system unit's ``HERMES_HOME`` this process is about to run with
    (``_sync_hermes_home_from_systemd_unit``, before it switches ``os.environ``), belongs to another account.

    A system verb adopts that home so status/PID reads find the right gateway. A ``load_config`` /
    ``save_config`` there would then have this account (root under ``sudo``) back up the service
    account's config and build its home skeleton. The unit's account is compared by uid (a name
    that resolves to no account here is another account); when the unit names none, the home counts
    as another account's unless it is the ``HERMES_HOME`` the operation opened with (not an adopted
    home, nor the host scope a ``--all`` verb sets later) or this account's own default home
    (``_unit_account``). Config loads, diagnostics and writes all go by this one decision.
    Outside a ``service_operation`` nothing is recorded.
    """
    operation = _operation.get()
    if operation is not None:
        operation.adopted = True
        note_system_unit_home(unit_home)


def note_system_unit_home(unit_home: str | Path) -> None:
    """``note_adopted_system_home``'s account decision for the system unit's pinned *unit_home*, without
    adopting it: a step that reads that home before the systemd verb adopts it (the live-work preflight)
    then sees whose it is through ``foreign_service_home_account``."""
    from hermes_constants import account_default_hermes_home
    operation = _operation.get()
    if operation is None:
        return
    from hermes_cli import gateway as gw
    prior_home = (operation.caller_env or "").strip()
    home = Path(unit_home).expanduser().resolve()
    own = {account_default_hermes_home().resolve()}
    if prior_home:
        own.add(Path(prior_home).expanduser().resolve())
    if (service := gw.get_service_name()) not in operation.unit_replies:  # one query per unit
        operation.unit_replies[service] = gw._systemctl_show(("User", "DynamicUser"), system=True)
    account = _unit_account(operation.unit_replies[service], home in own)
    # The spelling every consumer derives and the referent now. Within an operation a record only moves
    # toward refusal: a foreign one stays, and an own one seen again elsewhere is no longer confirmed.
    keys = (_home_key(unit_home), str(home))
    records = [operation.unit_homes.get(key) for key in keys]
    moved = any(record and record[1] != str(home) for record in records)
    account = (next((record[0] for record in records if record and record[0]), None) or account
               or (UNKNOWN_ACCOUNT if moved else None))
    for key, record in zip(keys, records):
        operation.unit_homes[key] = (account, record[1] if record else str(home))


def _home_key(home: str | Path) -> str:
    """*home* as ``get_hermes_home`` spells it, made lexical-canonical without touching the filesystem."""
    return os.path.normpath(os.path.expanduser(os.path.expandvars(str(home))))


UNKNOWN_ACCOUNT = "the unit's account"  # systemd gave no usable account: never a name to run as


def _unit_account(shown: dict[str, str], own_home: bool) -> str | None:
    """The account a system unit's home belongs to, None when it is this process's: the uid systemd runs
    the unit as (*shown*: drop-ins included; an empty ``User=`` is root) is this one. Without that
    complete answer (``User`` and ``DynamicUser=no``) only *own_home* is this process's: a drop-in may
    name any account."""
    import pwd  # windows-footgun: ok — system units are Linux systemd only
    user = shown.get("User")
    if user is None or shown.get("DynamicUser") != "no":
        return None if own_home else UNKNOWN_ACCOUNT
    try:
        uid = (int(user) if user.isdigit() else pwd.getpwnam(user).pw_uid) if user else 0  # windows-footgun: ok
    except KeyError:
        return user
    return None if uid == os.geteuid() else user or "root"  # windows-footgun: ok — systemd only


def write_account_here() -> str | None:
    """``foreign_service_home_account`` for the process home."""
    return foreign_service_home_account(os.environ.get("HERMES_HOME", ""))


def skips_write(what: str, instead: str, command: tuple[str, ...] = ()) -> bool:
    """True, after one note, when this process must not write *what* here. The note says *instead*
    (``{account}`` filled in) and, for a known account, the *command* to run as it."""
    operation = _operation.get()
    if operation is None or (account := write_account_here()) is None:
        return False
    if what not in operation.noted:
        operation.noted.add(what)
        who = f"#{account}" if account.isdigit() else account  # sudo -u reads a bare number as a name
        run = (f" To do it now, run `{shlex.join(('sudo', '-u', who, '--', *command))}`."
               if command and account != UNKNOWN_ACCOUNT else "")
        print(f"  ⚠ Not writing {what} in {os.environ['HERMES_HOME']}, the service home of {account}. "
              + instead.format(account=account) + run)
    return True


def running_gateway_pid() -> int | None:
    """``gateway.status.get_running_pid()``, leaving a stale ``gateway.pid`` where ``skips_write``."""
    from gateway import status
    from hermes_constants import get_process_hermes_home
    if write_account_here() is None:
        return status.get_running_pid()
    pid = status.get_running_pid(cleanup_stale=False)
    if pid is None and (get_process_hermes_home() / "gateway.pid").exists():
        skips_write("the stale gateway.pid removal", "No step needed: {account}'s gateway replaces it when "
                    "it starts.", ("rm", "--", str(get_process_hermes_home() / "gateway.pid")))
    return pid


def refuse_unconfirmed_stop(service: str) -> None:
    """Exit 1 for a failed or timed-out stop where ``skips_write``: no manual stop writes there."""
    if (account := write_account_here()) is not None:
        print(f"✗ {service} did not confirm the stop, and its gateway runs as {account}. There is no safe "
              f"manual stop from here; left to systemd. Check `systemctl status {service}` and retry the stop.")
        sys.exit(1)


def launcher_root(root: Path, owner: tuple[int, str] | None) -> tuple[Path, Path] | None:
    """The real checkout and real ``.hermes/bin`` to publish *root*'s launchers into, or None when
    *owner* ``(uid, name)``, another account, can change the route to either (``_checked_route``)."""
    if owner is None or owner[0] == os.geteuid():  # windows-footgun: ok — owner is set for systemd units only
        return root.resolve(), (root / ".hermes" / "bin").resolve()
    import pwd  # windows-footgun: ok — system units are Linux systemd only
    groups = set(os.getgrouplist(owner[1], pwd.getpwnam(owner[1]).pw_gid))  # windows-footgun: ok
    if (real := _checked_route(root, groups, create=False)) is None:
        return None
    out = _checked_route(real / ".hermes" / "bin", groups, create=True)
    return (real, out) if out is not None else None


def open_launcher_dirs(real: Path, out: Path, owner: tuple[int, str]) -> None:
    """Make ``<real>/.hermes`` and *out* for *owner* ``(uid, name)``'s service to reach its launcher while
    they stay this process's. A missing one is created 0700 (a umask can only narrow that, so it is never
    group- or other-writable), opened without following links, checked to be the directory just made and
    this process's, and set to 0755 on that descriptor. An existing one is never changed: when the
    account cannot search it, RuntimeError names the chmod for the class (owner, group, other) that
    applies to the account."""
    import pwd  # windows-footgun: ok — system units are Linux systemd only
    groups = set(os.getgrouplist(owner[1], pwd.getpwnam(owner[1]).pw_gid))  # windows-footgun: ok
    for path in dict.fromkeys((real / ".hermes", out)):
        try:
            os.mkdir(path, 0o700)
        except FileExistsError:
            info = path.stat()
            search, who = ((0o100, "u") if info.st_uid == owner[0] else (0o010, "g") if info.st_gid in groups
                           else (0o001, "o"))
            if not info.st_mode & search:
                raise RuntimeError(f"Not publishing the gateway launcher: {owner[1]} cannot enter {path} "
                                   f"(mode {stat.S_IMODE(info.st_mode):o}). Allow it "
                                   f"(`{shlex.join(('chmod', who + '+x', str(path)))}`), then retry.") from None
            continue
        made = os.lstat(path)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if ((info.st_dev, info.st_ino) != (made.st_dev, made.st_ino) or info.st_uid != os.geteuid()  # windows-footgun: ok
                    or stat.S_IMODE(info.st_mode) & 0o077):
                raise RuntimeError(f"Not publishing the gateway launcher: {path} changed while it was created.")
            os.fchmod(fd, 0o755)
        finally:
            os.close(fd)


def _checked_route(path: Path, groups: set[int], *, create: bool) -> Path | None:
    """*path*'s real path, walked as the kernel does (one component at a time, a link's target spliced in,
    ``..`` taken from the directory reached), or None when an entry on the way is not root's or this
    process's, or a directory the account in *groups* can write. Sticky protects only a passed-through
    entry, never the directory where (with *create*) the missing rest would be made."""
    def changeable(entry: Path, creates_in: bool) -> bool:
        info = os.lstat(entry)
        writable = not stat.S_ISLNK(info.st_mode) and info.st_mode & (0o002 | (0o020 if info.st_gid in groups else 0))
        return info.st_uid not in (0, os.geteuid()) or bool(writable and (creates_in or not info.st_mode & stat.S_ISVTX))  # windows-footgun: ok

    raw = path if path.is_absolute() else Path.cwd() / path  # pathlib keeps ``..``; only ``.`` and ``//`` go
    current, pending, hops = Path("/"), list(raw.parts[1:]), 0
    if changeable(current, False):
        return None
    while pending:
        if (name := pending.pop(0)) == "..":
            current = current.parent  # *current* is a real directory: its parent is the kernel's ``..``
            continue
        if not os.path.lexists(entry := current / name):
            if not create or ".." in pending:
                return None
            return None if changeable(current, True) else entry.joinpath(*pending)
        if changeable(entry, False) or hops > 40:
            return None
        if entry.is_symlink():
            hops, target = hops + 1, Path(os.readlink(entry))
            pending[:0] = target.parts[1:] if target.is_absolute() else target.parts
            current = Path("/") if target.is_absolute() else current
        elif pending and not entry.is_dir():
            return None
        else:
            current = entry
    return None if create and changeable(current, True) else current


def keep_account_launcher(root: Path, account: str) -> None:
    """Name the command publishing *root*'s launcher as *account*; RuntimeError if it has none yet."""
    from hermes_cli._launchers import _store_python, store_root
    local = root / ".hermes" / "bin"
    # The store the tree records, under the service's HERMES_HOME (the caller binds it), never this
    # process's HERMES_RUNTIME_DIR.
    python = _store_python(store_root(root, honor_runtime_override=False)) or "python3"
    command = shlex.join(("sudo", "-u", account, "--", str(python), "-I",
                          str(root / "hermes_cli" / "_launchers.py"), str(local)))
    if not (local / "hermes").exists():
        raise RuntimeError(f"Not publishing the gateway launcher into {local}, which {account} can change. "
                           f"Run `{command}`, then retry.")
    print(f"  ⚠ Not refreshing the gateway launcher in {local}, which {account} can change. "
          f"To refresh it, run `{command}`.")


def adopted_foreign_service_account() -> str | None:
    """The account whose system unit's home this operation adopted, when that home is the active one
    and the account is not this process's; else None. Steps that load or save config skip then."""
    from hermes_constants import get_hermes_home
    return foreign_service_home_account(get_hermes_home())


def foreign_service_home_account(home: str | Path) -> str | None:
    """``adopted_foreign_service_account`` for *home* instead of the active home."""
    return _home_decision(home)[1]


def may_repair_lock(home: str | Path) -> bool:
    """Whether endpoint discovery asked about *home* may narrow a same-owner ``gateway.lock`` to 0600.
    No when this operation judged *home*, or any home it adopted, another account's (or could not
    confirm whose): the decision belongs to the command, not to whatever path a lock resolves to (an
    overlay lock's target home has no record of its own). Discovery takes it once per request
    (``gateway_runtime.lock_decision``) and passes it down."""
    operation = _operation.get()
    if operation is not None and any(account for account, _referent in operation.unit_homes.values()):
        return False
    return foreign_service_home_account(home) is None


def _home_decision(home: str | Path) -> tuple[bool, str | None]:
    """(whether this operation judged *home*, ``foreign_service_home_account``'s answer for it)."""
    operation = _operation.get()
    if operation is None or not str(home):
        return False, None
    referent = str(Path(home).resolve())
    record = operation.unit_homes.get(_home_key(home)) or operation.unit_homes.get(referent)
    if record is None:
        return False, None
    # A link moved since the home was judged this process's is not judged again: fail closed.
    return True, record[0] or (UNKNOWN_ACCOUNT if referent != record[1] else None)


def reads_local_config_only(home: str | Path, uid: int | None) -> bool:
    """Whether a config read for the service home *home*, run by the account *uid* (None: this process's),
    must take the file on disk instead of the selected config backend: true for another account's home,
    where the backend's client could lock or refresh credentials in it. For the installed unit's own
    ``User=`` the operation's decision for the home counts (systemd's effective account, drop-ins
    included); any other *uid* (a new or repointed unit) is compared with this process's."""
    judged, account = _home_decision(home)
    if account is not None:
        return True
    if uid is None or uid == os.geteuid():  # windows-footgun: ok — systemd only
        return False
    return not (judged and uid == _installed_unit_uid())


def _unit_lines(text: str):
    """``(logical line, ends_in_backslash)`` of a unit file in systemd's order: a line whose first non-blank
    character is ``#`` or ``;`` is a comment, never continued and skipped inside a continuation; any other
    physical line whose very last characters are an ODD number of backslashes continues onto the next
    (that backslash becomes a space; ``\\\\``, or a backslash before trailing blanks, does not).
    *ends_in_backslash*: some physical line of it ends in a backslash, blanks aside."""
    pending, marked = None, False
    for raw in text.splitlines():
        line = raw.strip()
        if line[:1] in ("#", ";"):
            continue
        marked = marked or line.endswith("\\")
        if (len(raw) - len(raw.rstrip("\\"))) % 2:
            pending = f"{pending} {line[:-1]}" if pending is not None else line[:-1]
            continue
        yield (f"{pending} {line}".strip() if pending is not None else line), marked
        pending, marked = None, False
    if pending is not None:
        yield pending.strip(), True


_IDENTITY_KEYS = {"user": "User", "dynamicuser": "DynamicUser"}
_SYSTEMD_FALSE = ("0", "no", "false", "off")
_FALSE_ONLY_KEYS = ("DynamicUser", "PrivateUsers")  # accepted without User= only as a clean false


def unit_service_user(unit_path: Path) -> tuple[bool, str | None]:
    """``(readable, User=)`` of the unit file's ``[Service]`` section, read as systemd reads it
    (``_unit_lines``; whitespace around the key and ``=`` ignored, other sections skipped, the last
    assignment wins and an empty one resets it). ``(True, None)``: no ``User=`` (or no file), with a
    cleanly parsed ``[Service]``. ``(False, hint)``: unreadable file, a ``[Service]`` line without
    ``=``, a user line this cannot interpret (another case or spacing of the key, quotes, whitespace,
    escapes or ``%`` specifiers in the value), ``DynamicUser=`` other than a clean false (systemd then
    allocates the account, named by ``User=`` or the unit, or uses a static one of that name if it
    exists at start: no static account is known here), or no ``User=`` in a ``[Service]`` that is not
    one Hermes writes: a line ending in a backslash (a continuation could hide one), or any key outside
    ``generated_service_keys()`` other than a clean-false ``DynamicUser=``/``PrivateUsers=`` (hand-added
    keys such as ``PrivateUsers=managed`` can run it as another host uid). The account is then unknown
    rather than root. *hint* is an uninterpretable ``User=`` value without surrounding quotes, or None."""
    from hermes_cli.gateway_systemd_unit_text import generated_service_keys
    if not unit_path.exists():
        return True, None
    try:
        text = unit_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return False, None
    section, user, continued, values = None, None, False, {}
    for line, marked in _unit_lines(text):
        if not line or line.startswith("["):
            section = line or section
            continue
        key, sep, value = line.partition("=")
        if section != "[Service]":
            continue
        continued = continued or marked
        key, value = key.strip(), value.strip()
        ident = key.lower().replace(" ", "").replace("\t", "")
        if not sep or ident in _IDENTITY_KEYS and (key != _IDENTITY_KEYS[ident] or marked) or (
                key == "User" and set(value) & set(" \t\"'%\\")):
            return False, (value.strip("\"'") or None) if ident == "user" else None
        if key == "User":
            user = value or None
        values[key] = value.lower()
    foreign = set(values) - generated_service_keys() - set(_FALSE_ONLY_KEYS)
    if values.get("DynamicUser", "no") not in _SYSTEMD_FALSE or user is None and (
            continued or foreign or any(values.get(k, "no") not in _SYSTEMD_FALSE for k in _FALSE_ONLY_KEYS)):
        return False, None
    return True, user


def refuse_unknown_unit_account(unit_path: Path) -> bool:
    """True, with the repair command, when the installed unit's account cannot be read
    (``unit_service_user``): it is not rewritten for any guessed account."""
    readable, hint = unit_service_user(unit_path)
    if readable:
        return False
    named = hint if hint and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*\$?", hint) else None
    prefix = repair_command_prefix(unit_path)
    if prefix is None:
        print(f"✗ Not rewriting {unit_path}: unknown service account. Select this unit's original home "
              "before reinstalling with --system --force --run-as-user <account>.")
        return True
    print(f"✗ Not rewriting {unit_path}: its [Service] User= or DynamicUser= could not be read, so the "
          "account it runs as is "
          f"unknown. Fix that line, or reinstall the unit for its account:\n  {prefix} hermes gateway install "
          f"--system --force --run-as-user {shlex.quote(named) if named else '<account>'}")
    return True


def require_known_unit_account(unit_path: Path, system: bool) -> None:
    """Exit 1 (``refuse_unknown_unit_account``) before an install repairs, enables or reports success for
    an existing system unit whose account is unknown."""
    if system and refuse_unknown_unit_account(unit_path):
        sys.exit(1)


def installed_unit_account(unit_path: Path) -> str | None:
    """The account an installed system unit runs as, for judging or regenerating that unit: its
    ``[Service]`` ``User=`` (``unit_service_user``), or root when it names none, as systemd runs it, and
    never the installer's default for a new unit (``SUDO_USER``, then ``USER``). None when that line
    cannot be read: the account is unknown, so the unit is not rewritten and its home is not this
    process's (``_installed_unit_uid``)."""
    readable, user = unit_service_user(unit_path)
    return (user or "root") if readable else None


def _installed_unit_uid() -> int | None:
    """The uid of the installed system unit's account (``installed_unit_account``); None when it names
    no account that exists any more (a replacement for another account is then a new unit)."""
    from hermes_cli import gateway as gw
    if (account := installed_unit_account(gw.get_systemd_unit_path(system=True))) is None:
        return None
    try:
        return gw._system_service_identity(account)[3]
    except ValueError:
        return None


def watchdog_setting(home: str | Path, uid: int | None, load_gateway_config):
    """``systemd_watchdog_seconds`` for the unit of the service home *home* run by *uid*. This account's
    active home goes through *load_gateway_config*, as the runner does: it sends READY=1 only when its own
    value is positive, so a unit made Type=notify by any other reading would never become ready. Any other
    home is read without writing there (``read_systemd_watchdog_setting``; its config.yaml on disk when it
    is another account's, ``reads_local_config_only``)."""
    from gateway.config_loader import read_systemd_watchdog_setting
    from hermes_constants import get_hermes_home
    local_only = reads_local_config_only(home, uid)
    if local_only or Path(home).resolve() != get_hermes_home().resolve():
        return read_systemd_watchdog_setting(Path(home), local_file=local_only)
    return load_gateway_config().systemd_watchdog_seconds


def timeout_config(read_raw_config) -> dict:
    """config.yaml for a gateway timeout lookup (read only, never mutated), from *read_raw_config*. In
    another account's adopted home (``adopted_foreign_service_account``) the file on disk, read directly:
    not through the selected config backend (whose client could lock or refresh credentials there),
    and ``{}`` on a parse error without the parse-failure report, which saves a copy of the broken file
    into the home."""
    if not adopted_foreign_service_account():
        return read_raw_config()
    import hermes_yaml
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import local_file_layer
    backend, home = local_file_layer(get_config_path())
    try:
        data = backend.read_user_doc(home)
    except (OSError, ValueError, hermes_yaml.YAMLError):  # absent, unreadable or unparseable: defaults apply
        return {}
    return data if isinstance(data, dict) else {}


def api_server_config(load_gateway_config):
    """api_server's ``PlatformConfig`` (None when absent) for a restart's port wait, from
    *load_gateway_config*. None in another account's adopted home (``adopted_foreign_service_account``):
    that loader would discover its plugins, bridge its settings into this process's env and back up its
    config, and its address may come from the service's own env, which this process does not read. The
    restart skips the wait there; the new gateway's bind retry covers a listener still draining."""
    from gateway.config import Platform
    if adopted_foreign_service_account():
        return None
    return load_gateway_config().platforms.get(Platform.API_SERVER)


def refuse_foreign_systemd_unit(action: str, system: bool) -> None:
    """Exit non-zero instead of operating another install's unit (see ``foreign_systemd_unit_home``)."""
    from hermes_cli import gateway as gw
    unit_home = foreign_systemd_unit_home(system)
    if unit_home is None:
        return
    gw.print_error(
        f"Refusing to {action} {gw.get_service_name()}: that {gw._service_scope_label(system)} unit runs "
        f"HERMES_HOME={unit_home}, but this process has HERMES_HOME={gw.get_hermes_home()}.\n"
        f"It belongs to another Hermes install. Run this from that install's HERMES_HOME."
    )
    sys.exit(1)


def refuse_foreign_launchd_plist(verb: str) -> None:
    """The launchd half of ``refuse_foreign_systemd_unit``: exit 1 rather than start/stop/restart/remove a
    LaunchAgent pinning another HERMES_HOME. (Windows task names derive from LOCALAPPDATA, not HOME.)"""
    from hermes_cli import gateway as gw
    if not definition_belongs_to_home(gw.get_launchd_plist_path(), gw.get_hermes_home(), verb):
        sys.exit(1)


def service_definition_homes(definition: str) -> list[str]:
    """Every HERMES_HOME a gateway service definition sets: systemd ``Environment=``, launchd
    ``EnvironmentVariables``, the Windows ``gateway.cmd`` ``set`` line and the ``gateway.vbs`` env item."""
    import re
    homes = re.findall(r'HERMES_HOME=([^"\r\n]+)', definition)
    homes += re.findall(r"<key>HERMES_HOME</key>\s*<string>(.*?)</string>", definition, flags=re.DOTALL)
    homes += re.findall(r'Item\("HERMES_HOME"\)\s*=\s*"([^"\r\n]+)"', definition)
    return homes


def service_definition_launchers(definition: str) -> list[str]:
    """The scripts a definition starts, by their quoted absolute paths. The Windows Startup-folder
    fallback and a Scheduled Task's action name no home: they start the home's ``gateway.vbs``, which does."""
    import re
    found = re.findall(r'"((?:[A-Za-z]:[\\/]|\\\\|/)[^"\r\n]*\.(?:vbs|cmd))"', definition, flags=re.IGNORECASE)
    return list(dict.fromkeys(found))


def temp_home_in_service_definition(definition: str) -> str | None:
    """Temp-dir HERMES_HOME baked into a systemd unit / launchd plist, or None. A temp home means a
    test/E2E harness generated it; installing it leaves the gateway "running" but deaf to every platform."""
    import tempfile
    candidates = service_definition_homes(definition)
    temp_roots = {
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp"), Path("/var/tmp"), Path("/private/tmp"), Path("/private/var/tmp"),  # no-tmp: ok — detects a temp HERMES_HOME in service definitions
    }
    for raw in candidates:
        try:
            resolved = Path(raw.strip().strip('"')).resolve()
        except (OSError, ValueError):
            continue
        if any(resolved == root or root in resolved.parents for root in temp_roots):
            return raw.strip()
    return None


def refuse_service_write(definition: str, kind: str, *, system: bool = False, run_as_user: str | None = None) -> bool:
    """Every writer's last gate before it publishes a launcher and writes *definition*: refuse a temp
    HERMES_HOME, or a launcher that would exit at start (the installed definition is kept)."""
    return (refuse_temp_home_service_write(definition, kind)
            or refuse_unbootable_launcher_write(definition, kind, system=system, run_as_user=run_as_user))


def refuse_temp_home_service_write(definition: str, kind: str) -> bool:
    """Refuse (with guidance) when a service definition carries a temp HERMES_HOME."""
    temp_home = temp_home_in_service_definition(definition)
    if temp_home is None:
        return False
    print(f"✗ Refusing to write the gateway {kind}: HERMES_HOME resolves to a temporary directory ({temp_home}).")
    print(
        "  This usually means a test/E2E environment exported HERMES_HOME. "
        "Unset it (or run from a clean shell) and retry."
    )
    return True
