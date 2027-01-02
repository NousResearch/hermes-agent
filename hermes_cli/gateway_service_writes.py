"""Writes a root ``--system`` command skips in another account's service home, the notes it prints instead,
and the checks around publishing a service account's launcher.

Its own module because a CLI process can hold the previous release's ``gateway_service_owner`` (the gateway
parser imports it before ``hermes_cli.gateway``) when the checkout moves, and then import the new
``hermes_cli.gateway``: what that module needs beyond the previous release's names comes from here, a module
no previous process has loaded. From ``gateway_service_owner`` this uses only names 0eede3c076 defines
(``_operation``, ``foreign_service_home_account``), through whichever module the process holds.
"""

from __future__ import annotations

import os
import re
import shlex
import stat
import sys
from pathlib import Path

from hermes_cli.gateway_systemd_unit_text import (account_ids, installed_unit_account, repair_command_prefix,
                                                  resolved_unit_account, unit_service_user)

UNKNOWN_ACCOUNT = "the unit's account"  # systemd gave no usable account: never a name to run as
# What 0eede3c076's owner records for a unit naming no account; a process may still hold that module.
_PREVIOUS_UNKNOWN = frozenset({"the service's account"})


def write_account_here() -> str | None:
    """``gateway_service_owner.foreign_service_home_account`` for the process home, with the previous
    release's placeholder for an unknown account read as ``UNKNOWN_ACCOUNT``."""
    from hermes_cli import gateway_service_owner as owner
    account = owner.foreign_service_home_account(os.environ.get("HERMES_HOME", ""))
    return UNKNOWN_ACCOUNT if account in _PREVIOUS_UNKNOWN else account


def settings_read_only() -> bool:
    """Whether reading settings in the process home must not write there (a parse-failure backup, a
    backend client's lock): ``write_account_here`` names another or an unknown account, or the process
    holds the previous release's ``gateway_service_owner`` and its operation adopted a unit's home. That
    module judged the home by ``User=`` alone (a ``DynamicUser=`` unit read as the uid it names), so its
    answer does not confirm the account."""
    from hermes_cli import gateway_service_owner as owner
    operation = owner._operation.get()
    if operation is not None and not hasattr(operation, "unit_homes") and getattr(operation, "adopted", False):
        return True
    return write_account_here() is not None


def timeout_config(read_raw_config) -> dict:
    """config.yaml for a gateway timeout lookup (read only, never mutated), from *read_raw_config*. Where
    ``settings_read_only``, the file on disk, read directly:
    not through the selected config backend (whose client could lock or refresh credentials there),
    and ``{}`` on a parse error without the parse-failure report, which saves a copy of the broken file
    into the home."""
    if not settings_read_only():
        return read_raw_config()
    import hermes_yaml
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import local_file_layer
    backend, home = local_file_layer(get_config_path())
    try:
        data = backend.read_user_doc_readonly(home)
    except (OSError, ValueError, hermes_yaml.YAMLError):  # absent, unreadable or unparseable: defaults apply
        return {}
    return data if isinstance(data, dict) else {}


def api_server_config(load_gateway_config):
    """api_server's ``PlatformConfig`` (None when absent) for a restart's port wait, from
    *load_gateway_config*. None where ``settings_read_only``:
    that loader would discover its plugins, bridge its settings into this process's env and back up its
    config, and its address may come from the service's own env, which this process does not read. The
    restart skips the wait there; the new gateway's bind retry covers a listener still draining."""
    from gateway.config import Platform
    if settings_read_only():
        return None
    return load_gateway_config().platforms.get(Platform.API_SERVER)


def skips_write(what: str, instead: str, command: tuple[str, ...] = ()) -> bool:
    """True, after one note, when this process must not write *what* here. The note says *instead*
    (``{account}`` filled in) and, for a known account, the *command* to run as it."""
    from hermes_cli import gateway_service_owner as owner
    operation = owner._operation.get()
    if operation is None or (account := write_account_here()) is None:
        return False
    noted = vars(operation).setdefault("noted", set())  # the previous release's operation has none yet
    if what not in noted:
        noted.add(what)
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


def account_groups(account: str) -> set[int]:
    """The gids a service account (its ``User=``) holds: its passwd entry's (``account_ids``: a numeric
    ``User=`` by uid) primary group and the supplementary groups of that entry's name."""
    if (ids := account_ids(account)) is None:
        raise RuntimeError(f"Not publishing the gateway launcher: {account} has no account on this host.")
    return set(os.getgrouplist(ids[0], ids[2]))  # windows-footgun: ok — system units are Linux systemd only


def launcher_root(root: Path, owner: tuple[int, str] | None) -> tuple[Path, Path] | None:
    """The real checkout and real ``.hermes/bin`` to publish *root*'s launchers into, or None when
    *owner* ``(uid, name)``, another account, can change the route to either (``_checked_route``)."""
    if owner is None or owner[0] == os.geteuid():  # windows-footgun: ok — owner is set for systemd units only
        return root.resolve(), (root / ".hermes" / "bin").resolve()
    groups = account_groups(owner[1])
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
    groups = account_groups(owner[1])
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
    who = f"#{account}" if account.isdigit() else account  # sudo -u reads a bare number as a name
    command = shlex.join(("sudo", "-u", who, "--", str(python), "-I",
                          str(root / "hermes_cli" / "_launchers.py"), str(local)))
    if not (local / "hermes").exists():
        raise RuntimeError(f"Not publishing the gateway launcher into {local}, which {account} can change. "
                           f"Run `{command}`, then retry.")
    print(f"  ⚠ Not refreshing the gateway launcher in {local}, which {account} can change. "
          f"To refresh it, run `{command}`.")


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


def account_to_regenerate(unit_path: Path) -> str | None:
    """The ``User=`` to regenerate the installed system unit for (``resolved_unit_account``: as written, so
    a uid stays a uid), or None, with a note, when it is left as installed: its account cannot be read
    (``refuse_unknown_unit_account``) or has no passwd entry here. The command goes on with the unit."""
    if refuse_unknown_unit_account(unit_path):
        return None
    if (resolved := resolved_unit_account(unit_path)) is not None:
        return resolved[0]
    account = installed_unit_account(unit_path)
    missing = "primary group has no group entry" if account and account_ids(account) else "has no account"
    print(f"  ⚠ Not rewriting {unit_path}: its User= ({account}) {missing} on this host, so it is left as "
          "installed.")
    return None


def require_known_unit_account(unit_path: Path, system: bool) -> None:
    """Exit 1 before an install repairs, enables or reports success for an existing system unit it would
    leave as installed (``account_to_regenerate``): its account is unknown, has no entry here or its
    primary group has none. start/restart/status go on with such a unit; an install has nothing to do."""
    if system and account_to_regenerate(unit_path) is None:
        sys.exit(1)
