"""Host resource throttling and cross-process concurrency gating for test and build runs.

Prevents parallel test/build suites from exhausting host memory/swap or starving the
Hermes gateway and mobile connection:
  * Pre-flight 1-minute load average and swap usage check (blocks new runs at swap >= 80%
    or load > threshold; fail-closed when metrics are unreadable under ``strict_unknown=True``).
  * Re-checks load and swap immediately AFTER acquiring a concurrency slot.
  * Cross-process file-lock slot limiter in a canonical user-level directory
    (``<hermes_home>/locks/test-slots``), hard-capped at max 2 concurrent runs per host.
  * Worker capping (2-3 workers under the guard) and optional remote offload guidance (e.g. a dedicated build host).
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

logger = logging.getLogger(__name__)

DEFAULT_MAX_LOAD_1M = 12.0
DEFAULT_MAX_SWAP_PCT = 80.0
DEFAULT_MAX_CONCURRENT_RUNS = 2
HARD_MAX_CONCURRENT_RUNS = 2
DEFAULT_GUARD_MAX_WORKERS = 3
ELEVATED_LOAD_RATIO = 0.70
ELEVATED_SWAP_PCT = 60.0

_SYSCTL_SWAP_RE = re.compile(
    r"total\s*=\s*([0-9.]+)([KMGTP])?\s+used\s*=\s*([0-9.]+)([KMGTP])?",
    re.IGNORECASE,
)
_UNIT_MULT = {"": 1.0, "K": 1024.0, "M": 1024.0**2, "G": 1024.0**3, "T": 1024.0**4, "P": 1024.0**5}


@dataclass(frozen=True)
class ResourceCheckResult:
    """Outcome of a host resource pre-flight check."""

    allowed: bool
    load_1m: Optional[float]
    swap_pct: Optional[float]
    reasons: tuple[str, ...]
    recommended_workers: int
    offload_host: Optional[str] = None


def read_load_average_1m() -> Optional[float]:
    """Return the host 1-minute load average, or ``None`` on platforms without ``getloadavg``."""
    getloadavg = getattr(os, "getloadavg", None)
    if getloadavg is None:
        return None
    try:
        return float(getloadavg()[0])
    except OSError:
        return None


def _parse_macos_swapusage(text: str) -> Optional[float]:
    match = _SYSCTL_SWAP_RE.search(text or "")
    if not match:
        return None
    total_val = float(match.group(1)) * _UNIT_MULT.get((match.group(2) or "").upper(), 1.0)
    used_val = float(match.group(3)) * _UNIT_MULT.get((match.group(4) or "").upper(), 1.0)
    if total_val <= 0:
        return 0.0
    return min(100.0, max(0.0, (used_val / total_val) * 100.0))


def read_swap_usage_percent() -> Optional[float]:
    """Return current host swap usage percentage (0-100), or ``None`` if unavailable."""
    try:
        import psutil

        mem = psutil.swap_memory()
        if mem.total <= 0:
            return 0.0
        return float(mem.percent)
    except (ImportError, OSError, AttributeError, RuntimeError):
        logger.debug("psutil swap_memory unavailable; trying platform fallback", exc_info=True)

    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "vm.swapusage"],
                capture_output=True,
                text=True,
                timeout=3,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode == 0:
                return _parse_macos_swapusage(proc.stdout)
        except (OSError, subprocess.SubprocessError):
            return None
    return None


def cap_worker_count(
    requested: int,
    *,
    max_workers: int = DEFAULT_GUARD_MAX_WORKERS,
    load_1m: Optional[float] = None,
    swap_pct: Optional[float] = None,
    max_load: float = DEFAULT_MAX_LOAD_1M,
) -> int:
    """Bound worker count to 2-3 (hard-capped at ``DEFAULT_GUARD_MAX_WORKERS``), dropping to 2 under pressure."""
    floor = 1
    cap = max(floor, min(int(max_workers), DEFAULT_GUARD_MAX_WORKERS))
    elevated = (
        (load_1m is not None and max_load > 0 and load_1m >= max_load * ELEVATED_LOAD_RATIO)
        or (swap_pct is not None and swap_pct >= ELEVATED_SWAP_PCT)
    )
    if elevated and cap > 2:
        cap = 2
    return max(floor, min(int(requested), cap))


def check_resource_budget(
    *,
    max_load: float = DEFAULT_MAX_LOAD_1M,
    max_swap_pct: float = DEFAULT_MAX_SWAP_PCT,
    requested_workers: int = DEFAULT_GUARD_MAX_WORKERS,
    max_workers: int = DEFAULT_GUARD_MAX_WORKERS,
    offload_host: Optional[str] = None,
    load_1m: Optional[float] = None,
    swap_pct: Optional[float] = None,
    strict_unknown: bool = True,
) -> ResourceCheckResult:
    """Evaluate host load and swap against configured safety thresholds."""
    eff_load = read_load_average_1m() if load_1m is None else load_1m
    eff_swap = read_swap_usage_percent() if swap_pct is None else swap_pct
    reasons: list[str] = []

    if strict_unknown and eff_swap is None:
        reasons.append("swap usage unreadable (fail-closed)")
    if strict_unknown and sys.platform != "win32" and eff_load is None:
        reasons.append("1m load average unreadable (fail-closed)")
    if eff_swap is not None and eff_swap >= max_swap_pct:
        reasons.append(f"swap usage {eff_swap:.1f}% >= {max_swap_pct:.0f}% ceiling")
    if eff_load is not None and eff_load > max_load:
        reasons.append(f"1m load {eff_load:.2f} > {max_load:.1f} ceiling")

    recommended = cap_worker_count(
        requested_workers,
        max_workers=max_workers,
        load_1m=eff_load,
        swap_pct=eff_swap,
        max_load=max_load,
    )
    return ResourceCheckResult(
        allowed=not reasons,
        load_1m=eff_load,
        swap_pct=eff_swap,
        reasons=tuple(reasons),
        recommended_workers=recommended,
        offload_host=offload_host,
    )


def format_throttle_message(result: ResourceCheckResult) -> str:
    """Build a concise human-readable refusal message when resource thresholds are exceeded."""
    detail = "; ".join(result.reasons) if result.reasons else "host resource pressure"
    msg = (
        f"Resource guard blocked new test/build run ({detail}). "
        "Gateway and mobile responsiveness take priority; wait for pressure to drop"
    )
    if result.offload_host:
        msg += f" or offload heavy suites to {result.offload_host}"
    return msg + "."


class TestRunSlotLock:
    """Cross-process file-lock pool limiting concurrent test/build runs on one host.

    Uses non-blocking ``fcntl.flock`` on numbered slot files so the OS automatically releases
    a slot if a worker crashes or is SIGKILLed.
    """

    __test__ = False

    def __init__(self, lock_dir: Path, max_concurrent: int = DEFAULT_MAX_CONCURRENT_RUNS) -> None:
        self.lock_dir = Path(lock_dir)
        self.max_concurrent = max(1, min(int(max_concurrent), HARD_MAX_CONCURRENT_RUNS))
        self._fd: Optional[int] = None
        self._slot_index: Optional[int] = None

    @property
    def slot_index(self) -> Optional[int]:
        return self._slot_index

    def try_acquire(self) -> bool:
        """Attempt to acquire any free slot immediately without blocking."""
        if self._fd is not None:
            return True
        if sys.platform == "win32":
            self._slot_index = 0
            return True
        import fcntl

        self.lock_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(self.max_concurrent):
            slot_path = self.lock_dir / f"test-slot-{idx}.lock"
            fd = os.open(str(slot_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(fd)
                continue
            with contextlib.suppress(OSError):
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            self._fd = fd
            self._slot_index = idx
            return True
        return False

    def acquire(self, *, wait_timeout_s: float = 0.0, poll_interval_s: float = 0.25) -> bool:
        """Acquire a slot, optionally waiting up to *wait_timeout_s* seconds."""
        if self.try_acquire():
            return True
        if wait_timeout_s <= 0:
            return False
        deadline = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            time.sleep(min(poll_interval_s, max(0.01, deadline - time.monotonic())))
            if self.try_acquire():
                return True
        return False

    def release(self) -> None:
        """Release the held slot lock."""
        fd = self._fd
        self._fd = None
        self._slot_index = None
        if fd is not None:
            if sys.platform != "win32":
                import fcntl

                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)


def canonical_slot_lock_dir() -> Path:
    """Return a canonical user-level lock dir independent of per-shell ``TMPDIR``."""
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "locks" / "test-slots"


@contextlib.contextmanager
def acquire_test_run_guard(
    *,
    lock_dir: Optional[Path] = None,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT_RUNS,
    max_load: float = DEFAULT_MAX_LOAD_1M,
    max_swap_pct: float = DEFAULT_MAX_SWAP_PCT,
    requested_workers: int = DEFAULT_GUARD_MAX_WORKERS,
    max_workers: int = DEFAULT_GUARD_MAX_WORKERS,
    wait_timeout_s: float = 0.0,
    offload_host: Optional[str] = None,
    strict_unknown: bool = True,
) -> Iterator[ResourceCheckResult]:
    """Check load/swap budget, acquire a host-wide slot, and re-verify load/swap after acquisition."""
    effective_max_conc = max(1, min(int(max_concurrent), HARD_MAX_CONCURRENT_RUNS))
    result = check_resource_budget(
        max_load=max_load,
        max_swap_pct=max_swap_pct,
        requested_workers=requested_workers,
        max_workers=max_workers,
        offload_host=offload_host,
        strict_unknown=strict_unknown,
    )
    if not result.allowed:
        raise RuntimeError(format_throttle_message(result))

    resolved_lock_dir = lock_dir if lock_dir is not None else canonical_slot_lock_dir()
    slot = TestRunSlotLock(resolved_lock_dir, max_concurrent=effective_max_conc)
    if not slot.acquire(wait_timeout_s=wait_timeout_s):
        extra = f" or offload to {offload_host}" if offload_host else ""
        raise RuntimeError(
            f"Resource guard: all {effective_max_conc} concurrent test slot(s) are busy on this host; "
            f"wait for an active run to finish{extra}."
        )
    try:
        # Re-verify load/swap right after acquiring the slot (guards against pressure spikes while waiting).
        post_result = check_resource_budget(
            max_load=max_load,
            max_swap_pct=max_swap_pct,
            requested_workers=requested_workers,
            max_workers=max_workers,
            offload_host=offload_host,
            strict_unknown=strict_unknown,
        )
        if not post_result.allowed:
            raise RuntimeError(format_throttle_message(post_result))
        yield post_result
    finally:
        slot.release()
