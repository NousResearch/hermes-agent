"""Host fault guard: stop piling work onto a machine that reports one of two exact conditions.

- **Kernel fault.** After an oops the kernel keeps running on damaged state: a process that
  touches it can hang in the kernel, unkillable, and every retry or new agent leaves another one
  behind until the machine freezes. It clears only on reboot.
- **Declared filesystem not mounted.** ``/etc/fstab`` declares a filesystem for a folder inside
  the user's home and nothing is mounted there (a disk that failed at boot). Hermes would write
  onto the disk underneath, and that work is hidden once the filesystem mounts.

``terminal.host_fault_guard`` picks the reaction to either one:

- ``warn`` (default): local terminal results carry a ``host_warning``; nothing is refused.
- ``hold``: the warning, and no new agent work is started: ``delegate_task`` spawns and
  continues, subagent auto-resumes, kanban workers and cron agent jobs.
- ``off``: no reaction.

Holding is opt-in because it costs the user something on a machine that is fine (a driver oops
on a server keeps the taint for the whole boot; a disk may be unplugged on purpose); the warning
costs nothing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_user_config_effective
from hermes_constants import get_real_home
from hermes_platform.host.declared_mounts import unmounted_declared_mounts
from hermes_platform.host.kernel_fault import kernel_fault_since_boot

logger = logging.getLogger(__name__)


class HostFaultGuard(Enum):
    """The values of ``terminal.host_fault_guard``."""

    OFF = "off"
    WARN = "warn"
    HOLD = "hold"


_DEFAULT = HostFaultGuard.WARN
# YAML reads a bare ``off`` as false and ``on`` as true, and the key reads like a switch.
_YAML_BOOLEANS = {
    False: HostFaultGuard.OFF,
    True: HostFaultGuard.HOLD,
}
_LISTED_FOLDERS = 5

HOST_WARNING = (
    "Host kernel fault: the kernel on this machine reported a fatal error (oops) since boot. "
    "The machine can freeze and commands can hang unkillably. Do not start heavy or parallel work and do not "
    "retry hung commands. Commit and push work in progress now, and tell the user the machine needs a reboot "
    "(journalctl -k -g 'BUG:|Oops' shows the fault)."
)
MOUNT_WARNING = (
    "Filesystem not mounted: /etc/fstab declares a filesystem for {folders}, and nothing is mounted there. "
    "Files written under such a folder now land on the underlying disk and will be hidden when the filesystem "
    "mounts. Do not start heavy work there, and tell the user (findmnt --verify checks /etc/fstab)."
)

SPAWN_REFUSAL = (
    "Refused: host kernel fault since boot (see host_warning). No new subagents until the machine is rebooted "
    "(held by terminal.host_fault_guard: hold). Save work in progress and tell the user."
)
MOUNT_SPAWN_REFUSAL = (
    "Refused: the filesystem /etc/fstab declares for {folders} is not mounted (see host_warning). No new "
    "subagents until it is mounted (held by terminal.host_fault_guard: hold). Tell the user."
)

_KERNEL_HOLD = "Host kernel fault since boot: held until this machine is rebooted."
_MOUNT_HOLD = "The filesystem /etc/fstab declares for {folders} is not mounted: held until it is."

# Messages already logged by this process: a ticker or a terminal result asks again every few
# seconds for as long as the condition lasts.
_logged_once: set[str] = set()


@dataclass(frozen=True)
class HostFault:
    """The host conditions as read just now."""

    kernel: bool
    unmounted: tuple[str, ...]

    def said(self, kernel_text: str, mount_text: str) -> str:
        """One string for the conditions that hold; *mount_text* names the ``{folders}``."""
        parts = [kernel_text] if self.kernel else []
        if self.unmounted:
            more = len(self.unmounted) - _LISTED_FOLDERS
            folders = ", ".join(self.unmounted[:_LISTED_FOLDERS]) + (f" and {more} more" if more > 0 else "")
            parts.append(mount_text.format(folders=folders))
        return " ".join(parts)


def _configured(raw: object) -> HostFaultGuard:
    """The guard value a config entry asks for; anything unreadable is the default, said once."""
    if isinstance(raw, bool):
        return _YAML_BOOLEANS[raw]
    try:
        return HostFaultGuard(raw.lower() if isinstance(raw, str) else raw)
    except ValueError:
        if (shown := repr(raw)) not in _logged_once:
            _logged_once.add(shown)
            logger.warning("terminal.host_fault_guard: %s is not one of off, warn, hold; using %s",
                           shown, _DEFAULT.value)
        return _DEFAULT


def host_fault_reaction() -> tuple[HostFault, HostFaultGuard]:
    """What the host reports and the reaction owed: ``OFF`` on a healthy host, else the configured value.

    The host reads come first: they are two small files, so a healthy host never pays for the config.
    The mount condition covers the user's home, where Hermes keeps its state, worktrees and caches."""
    fault = HostFault(kernel_fault_since_boot(), unmounted_declared_mounts(get_real_home()))
    if not (fault.kernel or fault.unmounted):
        return fault, HostFaultGuard.OFF
    return fault, _configured(cfg_get(load_user_config_effective(), "terminal", "host_fault_guard",
                                      default=_DEFAULT.value))


def host_warning(env_type: str) -> Optional[str]:
    """The model-facing warning for a terminal result, or None. Local backend only: a remote
    backend's command ran on another machine's kernel and disks."""
    if env_type != "local":
        return None
    fault, reaction = host_fault_reaction()
    return None if reaction is HostFaultGuard.OFF else fault.said(HOST_WARNING, MOUNT_WARNING)


def spawn_refusal() -> Optional[str]:
    """Why ``delegate_task`` must not start a subagent right now, or None."""
    fault, reaction = host_fault_reaction()
    return fault.said(SPAWN_REFUSAL, MOUNT_SPAWN_REFUSAL) if reaction is HostFaultGuard.HOLD else None


def holds_new_work(kind: str) -> Optional[str]:
    """Why a ticker must hold *kind* (``"cron agent jobs"``, ``"kanban workers"``) instead of
    starting it, or None; the held work stays queued. Logs one WARNING per kind and process."""
    fault, reaction = host_fault_reaction()
    if reaction is not HostFaultGuard.HOLD:
        return None
    reason = fault.said(_KERNEL_HOLD, _MOUNT_HOLD)
    if kind not in _logged_once:
        _logged_once.add(kind)
        logger.warning("Host fault guard is holding %s (terminal.host_fault_guard: hold). %s", kind, reason)
    return reason
