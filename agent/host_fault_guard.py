"""Host kernel fault guard: stop piling work onto a machine whose kernel has faulted.

After an oops the kernel keeps running on damaged state: a process that touches it can hang in
the kernel, unkillable, and every retry or new agent leaves another one behind until the machine
freezes. The fault clears only on reboot. ``terminal.kernel_fault_guard`` picks the reaction:

- ``warn`` (default): local terminal results carry :data:`HOST_WARNING`; nothing is refused.
- ``hold``: the warning, and no new agent work is started: ``delegate_task`` spawns and continues
  (:data:`SPAWN_REFUSAL`), subagent auto-resumes, kanban workers and cron agent jobs.
- ``off``: no reaction.

Holding is opt-in because it costs the user something on a machine whose oops was harmless (a
driver oops on a server keeps the taint for the whole boot); the warning costs nothing.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Optional

from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_user_config_effective
from hermes_platform.host.kernel_fault import kernel_fault_since_boot

logger = logging.getLogger(__name__)


class KernelFaultGuard(Enum):
    """The values of ``terminal.kernel_fault_guard``."""

    OFF = "off"
    WARN = "warn"
    HOLD = "hold"


_DEFAULT = KernelFaultGuard.WARN
# YAML reads a bare ``off`` as false and ``on`` as true, and the key reads like a switch.
_YAML_BOOLEANS = {
    False: KernelFaultGuard.OFF,
    True: KernelFaultGuard.HOLD,
}

HOST_WARNING = (
    "Host kernel fault: the kernel on this machine reported a fatal error (oops) since boot. "
    "The machine can freeze and commands can hang unkillably. Do not start heavy or parallel work and do not "
    "retry hung commands. Commit and push work in progress now, and tell the user the machine needs a reboot "
    "(journalctl -k -g 'BUG:|Oops' shows the fault)."
)

SPAWN_REFUSAL = (
    "Refused: host kernel fault since boot (see host_warning). No new subagents until the machine is rebooted "
    "(held by terminal.kernel_fault_guard: hold). Save work in progress and tell the user."
)

# Messages already logged by this process: a ticker or a terminal result asks again every few
# seconds for as long as the fault lasts, which is until reboot.
_logged_once: set[str] = set()


def _configured(raw: object) -> KernelFaultGuard:
    """The guard value a config entry asks for; anything unreadable is the default, said once."""
    if isinstance(raw, bool):
        return _YAML_BOOLEANS[raw]
    try:
        return KernelFaultGuard(raw.lower() if isinstance(raw, str) else raw)
    except ValueError:
        if (shown := repr(raw)) not in _logged_once:
            _logged_once.add(shown)
            logger.warning("terminal.kernel_fault_guard: %s is not one of off, warn, hold; using %s",
                           shown, _DEFAULT.value)
        return _DEFAULT


def kernel_fault_reaction() -> KernelFaultGuard:
    """The reaction owed right now: ``OFF`` on a healthy host, else the configured value.

    The taint read comes first: it is one small file, so a healthy host never pays for the config."""
    if not kernel_fault_since_boot():
        return KernelFaultGuard.OFF
    return _configured(cfg_get(load_user_config_effective(), "terminal", "kernel_fault_guard",
                               default=_DEFAULT.value))


def host_warning(env_type: str) -> Optional[str]:
    """The model-facing warning for a terminal result, or None. Local backend only: a remote
    backend's command ran on another machine's kernel."""
    warns = env_type == "local" and kernel_fault_reaction() is not KernelFaultGuard.OFF
    return HOST_WARNING if warns else None


def spawn_refusal() -> Optional[str]:
    """Why ``delegate_task`` must not start a subagent right now, or None."""
    return SPAWN_REFUSAL if kernel_fault_reaction() is KernelFaultGuard.HOLD else None


def holds_new_work(kind: str) -> bool:
    """Whether a ticker must hold *kind* (``"cron agent jobs"``, ``"kanban workers"``) instead of
    starting it; the held work stays queued. Logs one WARNING per kind and process."""
    if kernel_fault_reaction() is not KernelFaultGuard.HOLD:
        return False
    if kind not in _logged_once:
        _logged_once.add(kind)
        logger.warning("Host kernel fault since boot: holding %s until this machine is rebooted "
                       "(terminal.kernel_fault_guard: hold; journalctl -k -g 'BUG:|Oops' shows the fault)", kind)
    return True
