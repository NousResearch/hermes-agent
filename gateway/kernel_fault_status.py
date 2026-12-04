"""Kernel-fault rollup for ``/api/status``.

Companion to :mod:`gateway.memory_status` and :mod:`gateway.disk_status`: a machine whose kernel
oopsed or soft-locked keeps answering for a while, so its dashboard looks healthy until it
freezes. Sampled live from the kernel taint mask (one small file), so there is no ``sampled_at``.
``/api/status`` is unauthenticated: one boolean, nothing else.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from agent.host_fault_guard import kernel_fault_guard_active


def collect_kernel_fault_status(home: Optional[Path] = None) -> dict[str, Any]:
    """``kernel`` block for ``/api/status``. ``fault`` is true while the kernel has faulted since
    boot and the profile's ``terminal.kernel_fault_guard`` is on; the caller's profile scope
    selects the config, so ``home`` is unused."""
    return {"fault": kernel_fault_guard_active()}
