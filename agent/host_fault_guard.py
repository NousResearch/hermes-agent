"""Host kernel fault guard: stop piling work onto a machine whose kernel has faulted.

After an oops the kernel keeps running on damaged state: a process that touches it can hang in
the kernel, unkillable, and every retry or new agent leaves another one behind until the machine
freezes. While the fault is present (it clears only on reboot) local terminal results carry
:data:`HOST_WARNING` and nothing new is started: ``delegate_task`` spawns and continues
(:data:`SPAWN_REFUSAL`), subagent auto-resumes, kanban workers and cron agent jobs.
``terminal.kernel_fault_guard: false`` turns all of it off.
"""

from __future__ import annotations

import logging
from typing import Optional

from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_user_config_effective
from hermes_platform.host.kernel_fault import kernel_fault_since_boot

logger = logging.getLogger(__name__)

HOST_WARNING = (
    "Host kernel fault: the kernel on this machine reported a fatal error (oops) since boot. "
    "The machine can freeze and commands can hang unkillably. Do not start heavy or parallel work and do not "
    "retry hung commands. Commit and push work in progress now, and tell the user the machine needs a reboot "
    "(journalctl -k -g 'BUG:|Oops' shows the fault)."
)

SPAWN_REFUSAL = (
    "Refused: host kernel fault since boot (see host_warning). No new subagents until the machine is rebooted. "
    "Save work in progress and tell the user."
)

# Kinds of ticker-driven work already reported as held: a ticker asks again every few seconds
# for as long as the fault lasts, which is until reboot.
_held_logged: set[str] = set()


def kernel_fault_guard_active() -> bool:
    """The kernel has faulted since boot and ``terminal.kernel_fault_guard`` (default true) is on.

    The taint read comes first: it is one small file, so a healthy host never pays for the config."""
    if not kernel_fault_since_boot():
        return False
    return cfg_get(load_user_config_effective(), "terminal", "kernel_fault_guard", default=True) is not False


def host_warning(env_type: str) -> Optional[str]:
    """The model-facing warning for a terminal result, or None. Local backend only: a remote
    backend's command ran on another machine's kernel."""
    return HOST_WARNING if env_type == "local" and kernel_fault_guard_active() else None


def spawn_refusal() -> Optional[str]:
    """Why ``delegate_task`` must not start a subagent right now, or None."""
    return SPAWN_REFUSAL if kernel_fault_guard_active() else None


def holds_new_work(kind: str) -> bool:
    """Whether a ticker must hold *kind* (``"cron agent jobs"``, ``"kanban workers"``) instead of
    starting it; the held work stays queued. Logs one WARNING per kind and process."""
    if not kernel_fault_guard_active():
        return False
    if kind not in _held_logged:
        _held_logged.add(kind)
        logger.warning("Host kernel fault since boot: holding %s until this machine is rebooted "
                       "(journalctl -k -g 'BUG:|Oops' shows the fault)", kind)
    return True
