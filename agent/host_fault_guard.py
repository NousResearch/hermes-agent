"""Host kernel fault guard: stop piling work onto a machine whose kernel has faulted.

After an oops or a soft lockup the kernel keeps running on damaged state: a process that touches
it can hang in the kernel, unkillable, and every retry or new subagent leaves another one behind
until the machine freezes. While the fault is present (it clears only on reboot) local terminal
results carry :data:`HOST_WARNING`, ``delegate_task`` starts no new subagents
(:data:`SPAWN_REFUSAL`) and ``/api/status`` reports it. ``terminal.kernel_fault_guard: false``
turns all of it off.
"""

from __future__ import annotations

from typing import Optional

from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_user_config_effective
from hermes_platform.host.kernel_fault import kernel_fault_since_boot

HOST_WARNING = (
    "Host kernel fault: the kernel on this machine reported a fatal error (oops or soft lockup) since boot. "
    "The machine can freeze and commands can hang unkillably. Do not start heavy or parallel work and do not "
    "retry hung commands. Commit and push work in progress now, and tell the user the machine needs a reboot "
    "(journalctl -k -g 'BUG:|Oops|soft lockup' shows the fault)."
)

SPAWN_REFUSAL = (
    "Refused: host kernel fault since boot (see host_warning). No new subagents until the machine is rebooted. "
    "Save work in progress and tell the user."
)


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
