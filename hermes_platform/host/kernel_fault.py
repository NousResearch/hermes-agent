"""Whether the Linux kernel on this machine has faulted since boot.

The kernel records an oops or BUG as taint ``D`` and keeps it until reboot. Unlike the other host
facts this one is read on every call and never cached: it flips while the process runs, and that
is the moment callers need to see.
"""

from __future__ import annotations

_TAINT_FILE = "/proc/sys/kernel/tainted"
# Bit 7 (D): the kernel died (oops or BUG). The soft-lockup bit (14, L) is deliberately not a
# fault: a virtual machine logs a soft lockup after a pause, snapshot or live migration and then
# runs normally, and the taint stays until reboot.
_FAULT_BIT = 1 << 7


def taint_reports_fault(mask: int) -> bool:
    """Whether a kernel taint *mask* carries the fault bit. Every other taint (out-of-tree or
    unsigned modules, warnings, soft lockups, ...) is not a fatal error of this boot."""
    return bool(mask & _FAULT_BIT)


def kernel_fault_since_boot() -> bool:
    """True when the running Linux kernel has oopsed since boot; False off Linux and when the
    taint file is unreadable."""
    try:
        with open(_TAINT_FILE, encoding="ascii") as taint:
            return taint_reports_fault(int(taint.read()))
    except (OSError, ValueError):
        return False
