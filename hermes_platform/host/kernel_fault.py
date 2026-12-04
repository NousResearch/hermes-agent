"""Whether the Linux kernel on this machine has faulted since boot.

The kernel records an oops or BUG (taint ``D``) and a soft lockup (taint ``L``) in its taint mask
and keeps both until reboot. Unlike the other host facts this one is read on every call and never
cached: it flips while the process runs, and that is the moment callers need to see.
"""

from __future__ import annotations

_TAINT_FILE = "/proc/sys/kernel/tainted"
# Bit 7 (D): the kernel died (oops or BUG). Bit 14 (L): a soft lockup occurred.
_FAULT_BITS = (1 << 7) | (1 << 14)


def taint_reports_fault(mask: int) -> bool:
    """Whether a kernel taint *mask* carries a fault bit. Every other taint (out-of-tree or
    unsigned modules, firmware workarounds, ...) describes the build, not a failure."""
    return bool(mask & _FAULT_BITS)


def kernel_fault_since_boot() -> bool:
    """True when the running Linux kernel has oopsed or soft-locked since boot; False off Linux
    and when the taint file is unreadable."""
    try:
        with open(_TAINT_FILE, encoding="ascii") as taint:
            return taint_reports_fault(int(taint.read()))
    except (OSError, ValueError):
        return False
