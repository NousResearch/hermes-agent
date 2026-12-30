"""Text of the gateway's systemd unit, and the ``[Service]`` keys that text can hold.

``generate_systemd_unit`` (``hermes_cli.gateway``) resolves every value; ``render_systemd_unit`` lays
them out. ``generated_service_keys`` renders a reference system unit with every optional block present,
so the set of keys Hermes writes is read from the renderer itself. ``unit_service_user`` and
``installed_unit_account`` read the account an installed unit runs as, the way systemd reads its file.
"""

from __future__ import annotations

import functools
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from hermes_cli.gateway_ld_library_path import is_appimage_mount_path


_SYSTEMD_OPTIONAL_DIRECTIVES = ("RestartMaxDelaySec", "RestartSteps")
_WINDOWS_INTEROP_DIR = re.compile(
    r"/mnt/[a-z]/windows(?:/system32(?:/wbem|/windowspowershell/v1\.0|/openssh)?)?/?", re.IGNORECASE,
)


def unit_comparison_text(text: str, *, system: bool, wsl: bool) -> str:
    """Ignore directives older hosts drop and shell-specific paths in system services.

    Compare the managed Node, profile and Unix bin directories in order. WSL shells
    can resolve the same interop tools with different casing, spelling or order.
    A stale AppImage mount still needs a rewrite even if the current shell omits it.
    """
    lines = []
    for line in text.splitlines():
        if line.partition("=")[0].strip() in _SYSTEMD_OPTIONAL_DIRECTIVES:
            continue
        if system and (ld := re.fullmatch(r'Environment="LD_LIBRARY_PATH=((?:[^"\\]|\\.)+)"', line)):
            if not any(is_appimage_mount_path(entry) for entry in ld[1].split(":")):
                continue
        if wsl and (path := re.fullmatch(r'Environment="PATH=([^"]+)"', line)):
            entries = [entry for entry in path[1].split(":") if not _WINDOWS_INTEROP_DIR.fullmatch(entry)]
            line = f'Environment="PATH={":".join(entries)}"'
        lines.append(line)
    return "\n".join(lines)


@dataclass(frozen=True)
class SystemIdentity:
    """The account a system unit runs as."""

    username: str
    group: str
    home: str
    uid: int


@dataclass(frozen=True)
class UnitText:
    """Resolved values of one unit (paths absolute, commands already systemd-quoted)."""

    description: str
    identity: SystemIdentity | None  # None: a user-scope unit
    watchdog_seconds: int
    exec_start: str
    working_dir: str
    extra_env: str  # ``Environment=`` lines after HOME/USER/LOGNAME
    path: str
    hermes_home: str
    bundled_env: str  # ``Environment=`` lines after HERMES_SUPERVISED_CHILD
    restart_code: int
    fatal_code: int
    exec_stop: str
    exec_stop_post: str
    timeout_stop: int


def render_systemd_unit(u: UnitText) -> str:
    identity_lines = ordering_lines = env_lines = ""
    if u.identity:
        identity_lines = f"User={u.identity.username}\nGroup={u.identity.group}\n"
        # Restart-safe cron/Kanban workers cross `systemd-run --user`, which needs this user's manager;
        # without the ordering the gateway and user@<uid>.service race at boot and the one-shot bus
        # adoption in run_gateway() can miss (#104893).
        ordering_lines = f"After=user@{u.identity.uid}.service\nWants=user@{u.identity.uid}.service\n"
        env_lines = (f'Environment="HOME={u.identity.home}"\n'
                     f'Environment="USER={u.identity.username}"\n'
                     f'Environment="LOGNAME={u.identity.username}"\n')
    systemd_type, watchdog_lines = "simple", ""
    if u.watchdog_seconds > 0:
        systemd_type, watchdog_lines = "notify", f"NotifyAccess=main\nWatchdogSec={u.watchdog_seconds}s\n"
    return f"""[Unit]
Description={u.description}
After=network-online.target
Wants=network-online.target
{ordering_lines}StartLimitIntervalSec=0

[Service]
Type={systemd_type}
{watchdog_lines}{identity_lines}ExecStart={u.exec_start}
WorkingDirectory={u.working_dir}
{env_lines}{u.extra_env}Environment="PATH={u.path}"

Environment="HERMES_HOME={u.hermes_home}"
Environment="HERMES_SUPERVISED_CHILD=1"
{u.bundled_env}Restart=always
RestartSec=5
RestartForceExitStatus={u.restart_code}
SuccessExitStatus={u.restart_code}
RestartPreventExitStatus={u.fatal_code}
KillMode=mixed
KillSignal=SIGTERM
ExecReload=/bin/kill -USR1 $MAINPID
ExecStop=-{u.exec_stop}
ExecStopPost=-{u.exec_stop_post}
TimeoutStopSec={u.timeout_stop}
StandardOutput=journal
StandardError=journal

[Install]
WantedBy={"multi-user.target" if u.identity else "default.target"}
"""


def repair_command_prefix(unit_path: Path) -> str | None:
    """Keep a non-default unit selected when sudo clears the environment. None unless *unit_path* is
    exactly the unit this process selects (checked first: a default name elsewhere is another unit)."""
    from hermes_cli import gateway as gw

    if unit_path != gw.get_systemd_unit_path(system=True):
        return None
    if unit_path.name == "hermes-gateway.service":
        return "sudo"
    return shlex.join(("sudo", "env", f"HERMES_HOME={gw.get_hermes_home().resolve()}"))


def repair_command(unit_path: Path, *args: str) -> str | None:
    """``hermes gateway <args>`` as root for *unit_path* (``repair_command_prefix``); None when this
    process does not select that unit."""
    prefix = repair_command_prefix(unit_path)
    return None if prefix is None else f"{prefix} {shlex.join(('hermes', 'gateway', *args))}"


@functools.cache
def generated_service_keys() -> frozenset[str]:
    """Every ``[Service]`` key a Hermes system unit can carry: a reference unit with an account, a
    watchdog and the optional environment blocks, plus the directives older Hermes releases wrote
    (``_SYSTEMD_OPTIONAL_DIRECTIVES``)."""
    from hermes_cli.gateway_bundled_env import systemd_env_line

    env = systemd_env_line("REFERENCE", "1")
    text = render_systemd_unit(UnitText("", SystemIdentity("u", "g", "/h", 1), 1, "/x", "/w", env, "/p", "/h", env,
                                        1, 2, "/x", "/x", 1))
    service = text.split("[Service]\n", 1)[1].split("\n[", 1)[0]
    keys = {line.split("=", 1)[0] for line in service.splitlines() if "=" in line}
    return frozenset(keys | set(_SYSTEMD_OPTIONAL_DIRECTIVES))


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


def installed_unit_account(unit_path: Path) -> str | None:
    """The account an installed system unit runs as, for judging or regenerating that unit: its
    ``[Service]`` ``User=`` (``unit_service_user``), or root when it names none, as systemd runs it, and
    never the installer's default for a new unit (``SUDO_USER``, then ``USER``). None when that line
    cannot be read: the account is unknown, so the unit is not rewritten and its home is not this
    process's (``gateway_service_owner._installed_unit_uid``)."""
    readable, user = unit_service_user(unit_path)
    return (user or "root") if readable else None


def _passwd(account: str):
    """The passwd entry for a service account as systemd reads ``User=``: a number is a uid (looked up by
    uid, never through the name NSS gives it, whose own uid may differ), anything else a name; None when
    there is none. One lookup per account per service operation, shared by every consumer below."""
    import pwd  # windows-footgun: ok — system units are Linux systemd only

    from hermes_cli import gateway_service_owner as owner
    operation = owner._operation.get()
    memo = vars(operation).setdefault("account_identities", {}) if operation is not None else {}
    if account not in memo:
        try:
            memo[account] = pwd.getpwuid(int(account)) if account.isdigit() else pwd.getpwnam(account)
        except KeyError:
            memo[account] = None
    return memo[account]


def account_identity(account: str) -> tuple[str, str, str, int]:
    """``(User=, group, home, uid)`` for a service account (``_passwd``): ``User=`` is kept as written, so a
    uid stays a uid. The group is the primary gid's name, ``""`` when that gid has no group entry: only a
    unit being written needs it (``generate_systemd_unit`` refuses then), never a home or uid reader.
    ``ValueError`` when the account has no entry."""
    import grp
    if (entry := _passwd(account)) is None:
        raise ValueError(f"Unknown user: {account}")
    try:
        group = grp.getgrgid(entry.pw_gid).gr_name
    except KeyError:
        group = ""
    return account, group, entry.pw_dir, entry.pw_uid


def unknown_group(user: str) -> str:
    """Why a unit for *user* cannot be rendered: ``Group=`` names its primary group, which has no entry."""
    return f"Unknown group: the primary group of {user} has no group entry on this host"


def account_ids(account: str) -> tuple[str, int, int] | None:
    """``(passwd name, uid, gid)`` of a service account (``_passwd``), for what needs ids or, like
    ``getgrouplist``, the passwd name of that uid (systemd initializes a numeric ``User=``'s groups
    under it); None when it has no entry. External commands get ``User=`` as written instead."""
    if (entry := _passwd(account)) is None:
        return None
    return getattr(entry, "pw_name", account), entry.pw_uid, entry.pw_gid


def resolved_unit_account(unit_path: Path) -> tuple[str, int] | None:
    """``(User= as written, uid)`` of ``installed_unit_account`` (``_system_service_identity``, so
    ``account_identity``: a numeric ``User=`` stays numeric), for comparing or regenerating the unit. None
    when the account is unknown, has no entry here (a retired name, a bare uid) or its primary group has
    none (``Group=`` cannot be rendered): such a unit is kept as installed, never regenerated."""
    from hermes_cli import gateway as gw
    if (account := installed_unit_account(unit_path)) is None:
        return None
    try:
        _user, group, _home, uid = gw._system_service_identity(account)
    except ValueError:
        return None
    return (account, uid) if group else None
