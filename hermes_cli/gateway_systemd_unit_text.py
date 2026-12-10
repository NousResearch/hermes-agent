"""Text of the gateway's systemd unit, and the ``[Service]`` keys that text can hold.

``generate_systemd_unit`` (``hermes_cli.gateway``) resolves every value; ``render_systemd_unit`` lays
them out. ``generated_service_keys`` renders a reference system unit with every optional block present,
so the set of keys Hermes writes is read from the renderer itself.
"""

from __future__ import annotations

import functools
import shlex
from dataclasses import dataclass
from pathlib import Path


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
    from hermes_cli.gateway import _SYSTEMD_OPTIONAL_DIRECTIVES
    from hermes_cli.gateway_bundled_env import systemd_env_line

    env = systemd_env_line("REFERENCE", "1")
    text = render_systemd_unit(UnitText("", SystemIdentity("u", "g", "/h", 1), 1, "/x", "/w", env, "/p", "/h", env,
                                        1, 2, "/x", "/x", 1))
    service = text.split("[Service]\n", 1)[1].split("\n[", 1)[0]
    keys = {line.split("=", 1)[0] for line in service.splitlines() if "=" in line}
    return frozenset(keys | set(_SYSTEMD_OPTIONAL_DIRECTIVES))
