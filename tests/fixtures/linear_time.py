"""Assert that a scan grows linearly with its input, without a wall-clock budget.

A "scans in linear time" test guards against a regex or loop that rescans the rest of the input
from every position (quadratic or worse). A fixed ``perf_counter() - start < 2`` cannot tell that
apart from a slow or oversubscribed runner: on a shared 2-vCPU CI box running three test workers the
same linear scan took 2.0 to 2.6 s and failed, then passed on retry in a fraction of that, and on a
slower Mac it never fits. The property under test is the growth rate, so measure that:

* the same call on an input ``scale`` times smaller and on the full input;
* per-thread CPU time (``time.thread_time``), so time the scheduler gives to other processes is not
  counted;
* batches of identical calls, calibrated on the small input, so coarse clocks can measure both sizes;
* the minimum over ``repeats`` runs, so a one-off warm-up (regex compilation, the specializing
  interpreter) or a burst of noise only ever makes a run slower, never the minimum faster.

Linear work gives a ratio near ``scale`` (8); a quadratic rescan gives ``scale ** 2`` (64). The bound
(2x ``scale`` by default) leaves room for cache effects and noise and is still far below quadratic:
the linear scans in tests/approval and tests/tools/test_skills_guard.py measure 4x to 9x, the quadratic
``md_link_exfil`` regex fixed in 47f42ac8e2 measures 41x on the same test, and a quadratic rescan of
cheap C-level finds still measures ~27x.
The full-size input is the one the test used before, so its functional assertions still run on it.
"""
from __future__ import annotations

import time
from typing import Any, Callable

SCALE = 8
_COARSE_CLOCK = time.get_clock_info("thread_time").implementation == "GetThreadTimes()"


def _cpu_seconds(fn: Callable[[Any], Any], arg: Any, repeats: int,
                 iterations: int) -> tuple[float, Any]:
    best, result = float("inf"), None
    for _ in range(repeats):
        start = time.thread_time()
        for _ in range(iterations):
            result = fn(arg)
        best = min(best, time.thread_time() - start)
    return best, result


def assert_linear(fn: Callable[[Any], Any], build: Callable[[int], Any], n: int, *,
                  scale: int = SCALE, repeats: int = 2, max_ratio: float | None = None,
                  floor: float = 1e-3) -> Any:
    """Run ``fn(build(n // scale))`` and ``fn(build(n))``; fail when the CPU time grows superlinearly.

    Returns ``fn(build(n))`` for the caller's own assertions. ``floor`` keeps a tiny small-input
    time (timer resolution) from inflating the ratio.
    """
    max_ratio = 2 * scale if max_ratio is None else max_ratio
    small_arg = build(max(1, n // scale))
    # GetThreadTimes on Windows can advance in ~15 ms steps even when its
    # advertised resolution is finer. Batch both sizes equally so each
    # measurement spans multiple ticks without changing their ratio.
    iterations = 1
    while iterations < 4096:
        small, _ = _cpu_seconds(fn, small_arg, repeats, iterations)
        if small > 0 and (not _COARSE_CLOCK or small >= 0.125):
            break
        iterations *= 2
    else:
        small, _ = _cpu_seconds(fn, small_arg, repeats, iterations)
    if small == 0:
        raise AssertionError("CPU clock did not advance while measuring the small input")
    large, result = _cpu_seconds(fn, build(n), repeats, iterations)
    ratio = large / max(small, floor)
    assert ratio < max_ratio, (
        f"{scale}x the input took {ratio:.1f}x the CPU time ({small:.4f}s -> {large:.4f}s); "
        f"linear is ~{scale}x, quadratic ~{scale ** 2}x")
    return result
