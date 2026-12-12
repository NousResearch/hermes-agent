"""Loop-lag probe — a TIME SERIES of stalled event-loop frames, for a gateway that keeps dying.

WHY THIS EXISTS (board row G-229 / plan D')
-------------------------------------------
`gateway/shutdown_watchdog.py` declares the event loop hung after N consecutive missed liveness probes
and exits the process with code 75. That yields a POSITION (its thread-stack dump names the frame the loop
was in) and a DURATION (from its own constants) and no MECHANISM. Measured 2026-11-02: the frame that dump
named costs ~0.5 ms warm, so it cannot be the 70-second stall. A fix for a mechanism nobody can measure is
indistinguishable from no change, so this probe measures it instead of guessing.

WHY A THREAD AND NOT AN asyncio TASK — this is the whole design, and getting it wrong makes the probe
useless. A coroutine cannot observe a blocked loop: it only runs once the loop is free again, so any frame
it captures is its own dereference of a stall that is already over. A SEPARATE THREAD can, because it never
needs the loop to run: while the main thread is stuck inside a blocking call, the monitor thread is still
scheduled, and `sys._current_frames()[main_thread]` returns the main thread's frame chain AT THAT MOMENT —
the actual culprit. This is the same reason `faulthandler` and the shutdown watchdog produce a valid dump,
and it is why this probe's output is a TIME SERIES where the watchdog's is one sample at death.

HOW IT WORKS
------------
    beacon  (on the loop)   increments a counter every `interval` and stamps the wall clock
    monitor (a thread)      every `interval`, checks whether the counter advanced
                            -> advanced: the loop is healthy, nothing is written
                            -> not advanced: the loop is blocked RIGHT NOW, so capture the main
                               thread's stack, write one JSON line, and repeat until it advances

The beacon is the only thing added to the loop: one task wake plus an integer increment.

DESIGN CONSTRAINTS, each deliberate
-----------------------------------
- PURE OBSERVER. It mutates no gateway state, delays nothing, and never raises: a diagnostic that can take
  down the process it observes is worse than no diagnostic. Every entry point is exception-guarded.
- CHEAP WHEN HEALTHY. Steady state writes NOTHING — the log only grows during a stall.
- BOUNDED ON DISK AND PER EPISODE. Rotates at `max_bytes` keeping one previous file, and captures at most
  `max_captures` frames per stall episode, so a genuinely wedged loop cannot fill the disk with its own
  pathology.
- OFF BY CONFIG. `HERMES_LOOP_LAG_PROBE=0` disables it.

READING THE LOG
---------------
One JSON object per line. A stall line carries `episode` and `sample` (so one long stall reads as ONE
incident with several samples, not several incidents), `stalled_ms` (how long the loop had been
unresponsive when that sample was taken), and `frames` (innermost first, `file:line in func`). The frame
that repeats across the samples of an episode is the mechanism; the episodes' timestamps are the pattern.

Env knobs, all optional: HERMES_LOOP_LAG_INTERVAL_S (1.0), HERMES_LOOP_LAG_THRESHOLD_MS (250),
HERMES_LOOP_LAG_MAX_BYTES (2 MiB), HERMES_LOOP_LAG_MAX_CAPTURES (20), HERMES_LOOP_LAG_PROBE_PATH,
HERMES_LOOP_LAG_PROBE=0 to disable, HERMES_LOOP_LAG_SPAN_MS (100) for the span recorder.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

_STARTED: dict[str, Any] = {"task": None, "thread": None, "disabled": False}
_BEACON: dict[str, Any] = {"n": 0, "at": 0.0}
_MAX_FRAMES = 10
_DEFAULT_INTERVAL_S = 1.0
_DEFAULT_THRESHOLD_MS = 250.0
_DEFAULT_MAX_BYTES = 2 * 1024 * 1024
_DEFAULT_MAX_CAPTURES = 20


# ── paths, env, formatting ───────────────────────────────────────────────────────────────────────

def _probe_path() -> Path:
    """``HERMES_HOME/logs/loop-lag-probe.log``, resolved per call so a profile switch is honoured."""
    override = os.environ.get("HERMES_LOOP_LAG_PROBE_PATH")
    if override:
        return Path(override)
    home = os.environ.get("HERMES_HOME")
    if not home:
        try:  # guarded: the gateway can always import hermes_constants, other callers may not
            from hermes_constants import get_hermes_home
            home = str(get_hermes_home())
        except Exception:
            home = str(Path(os.path.expanduser("~")) / ".hermes")
    return Path(home) / "logs" / "loop-lag-probe.log"


def _enabled() -> bool:
    return (os.environ.get("HERMES_LOOP_LAG_PROBE") or "1").strip().lower() not in {"0", "false", "no", "off"}


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _fmt_frames(frame: Optional[Any], limit: int = _MAX_FRAMES) -> list:
    """``file:line in func``, innermost first, paths shortened to their last two components."""
    out = []
    try:
        while frame is not None and len(out) < limit:
            code = frame.f_code
            filename = code.co_filename.replace("\\", "/")
            out.append("%s:%d in %s" % ("/".join(filename.split("/")[-2:]), frame.f_lineno, code.co_name))
            frame = frame.f_back
    except Exception:
        return out
    return out


def _main_thread_frames() -> list:
    """The frame chain of the thread running the gateway loop, captured WITHOUT needing the loop."""
    try:
        frame = sys._current_frames().get(threading.main_thread().ident)
    except Exception:
        return []
    return _fmt_frames(frame)


def _rotate_if_needed(path: Path, max_bytes: float) -> None:
    try:
        if path.exists() and path.stat().st_size > max_bytes:
            backup = path.with_suffix(path.suffix + ".1")
            try:
                if backup.exists():
                    backup.unlink()
                path.replace(backup)
            except Exception:
                pass
    except Exception:
        pass


def _write(record: dict, max_bytes: float) -> None:
    """Append one JSON line. Never raises: a diagnostic must not be able to break its subject."""
    try:
        path = _probe_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_if_needed(path, max_bytes)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, separators=(",", ":")) + "\n")
    except Exception:
        pass


def _ts() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


# ── the two halves ───────────────────────────────────────────────────────────────────────────────

async def _beacon(interval: float) -> None:
    """One task wake per interval on the loop. Its ADVANCE is the definition of 'the loop is alive'."""
    while True:
        _BEACON["n"] += 1
        _BEACON["at"] = time.time()
        await asyncio.sleep(interval)


def _monitor(interval: float, threshold_ms: float, max_bytes: float, max_captures: int) -> None:
    """Watch for the beacon to stop advancing, and capture the MAIN thread's stack each time it has.

    Runs on its own thread precisely so it keeps running while the loop cannot.
    """
    last_n = -1
    episode = 0
    samples = 0
    while True:
        try:
            time.sleep(interval)
            n = _BEACON["n"]
            if n != last_n:
                if episode:
                    _write({"ts": _ts(), "episode": episode, "samples": samples,
                            "note": "STALL END (loop advanced again)"}, max_bytes)
                last_n = n
                episode = 0
                samples = 0
                continue
            stalled_ms = (time.time() - _BEACON["at"]) * 1000.0 if _BEACON["at"] else float("inf")
            if stalled_ms < threshold_ms or samples >= max_captures:
                continue
            if episode == 0:
                episode = 1
            samples += 1
            _write({
                "ts": _ts(),
                "episode": episode,
                "sample": samples,
                "stalled_ms": round(stalled_ms, 1),
                "interval_s": interval,
                "pid": os.getpid(),
                "frames": _main_thread_frames(),
                "note": "STALL SAMPLE (the loop was blocked in the frames below)",
            }, max_bytes)
        except Exception:
            # A monitor must not die of its own bug, and must not spin either.
            try:
                time.sleep(interval)
            except Exception:
                return


def start_loop_lag_probe(loop: Optional[asyncio.AbstractEventLoop] = None) -> Optional[asyncio.Task]:
    """Start the beacon (on the loop) and the monitor (a thread). Idempotent; never raises.

    Idempotent because the caller is a watcher that can be re-entered: a second probe would double every
    line in the log and make the series unreadable.
    """
    try:
        if not _enabled() or _STARTED["disabled"]:
            return None
        existing = _STARTED.get("task")
        if existing is not None and not existing.done():
            return existing
        if loop is None:
            loop = asyncio.get_running_loop()
        interval = _float_env("HERMES_LOOP_LAG_INTERVAL_S", _DEFAULT_INTERVAL_S)
        threshold = _float_env("HERMES_LOOP_LAG_THRESHOLD_MS", _DEFAULT_THRESHOLD_MS)
        max_bytes = _float_env("HERMES_LOOP_LAG_MAX_BYTES", float(_DEFAULT_MAX_BYTES))
        max_captures = int(_float_env("HERMES_LOOP_LAG_MAX_CAPTURES", float(_DEFAULT_MAX_CAPTURES)))
        _write({
            "ts": _ts(), "note": "probe started", "pid": os.getpid(),
            "interval_s": interval, "threshold_ms": threshold, "max_captures": max_captures,
            "path": str(_probe_path()), "loop": type(loop).__name__,
        }, max_bytes)
        task = loop.create_task(_beacon(interval))
        thread = threading.Thread(
            target=_monitor, args=(interval, threshold, max_bytes, max_captures),
            name="loop-lag-monitor", daemon=True,
        )
        thread.start()
        _STARTED["task"] = task
        _STARTED["thread"] = thread
        return task
    except Exception:
        _STARTED["disabled"] = True
        return None


def record_span(label: str, seconds: float, max_bytes: Optional[float] = None) -> None:
    """Record a named span's wall-clock duration when it is slow. Never raises.

    The monitor answers WHEN the loop was blocked; this answers WHICH part of the watcher was running then.
    """
    try:
        if not _enabled() or _STARTED["disabled"]:
            return
        ms = seconds * 1000.0
        if ms < _float_env("HERMES_LOOP_LAG_SPAN_MS", 100.0):
            return
        _write({
            "ts": _ts(), "span": label, "span_ms": round(ms, 1), "pid": os.getpid(),
            "frames": _main_thread_frames(),
            "note": "BLOCKING SPAN (ran on the event loop)",
        }, max_bytes or _float_env("HERMES_LOOP_LAG_MAX_BYTES", float(_DEFAULT_MAX_BYTES)))
    except Exception:
        pass


# ── proof the instrument can fail ────────────────────────────────────────────────────────────────

def _selftest() -> int:
    """Require the probe to detect a DELIBERATE stall, name its frame, and stay silent when healthy.

    An instrument that cannot be shown to detect the defect it exists for is decoration. The block happens
    INSIDE a named function so the capture can be required to name it, and a healthy window is asserted
    first, because a probe that fires when nothing is wrong is worse than none.
    """
    import tempfile

    tmp = Path(tempfile.mkdtemp(prefix="looplag-"))
    log = tmp / "probe.log"
    os.environ["HERMES_LOOP_LAG_PROBE_PATH"] = str(log)
    os.environ["HERMES_LOOP_LAG_INTERVAL_S"] = "0.2"
    os.environ["HERMES_LOOP_LAG_THRESHOLD_MS"] = "150"
    os.environ["HERMES_LOOP_LAG_MAX_CAPTURES"] = "10"
    print("selftest: log ->", log)
    healthy_samples = [-1]

    async def main() -> None:
        start_loop_lag_probe()
        await asyncio.sleep(1.0)                        # healthy window: must record NO stall samples
        text = log.read_text(encoding="utf-8") if log.exists() else ""
        healthy_samples[0] = text.count("STALL SAMPLE")
        print("selftest: stall samples during healthy 1.0s window:", healthy_samples[0])
        blocking_culprit()                              # DELIBERATE 1.5s block on the loop
        await asyncio.sleep(1.0)                        # let the monitor observe the recovery

    asyncio.run(main())
    text = log.read_text(encoding="utf-8") if log.exists() else ""
    print("---- probe log ----")
    print(text.strip() or "<EMPTY>")
    samples = text.count("STALL SAMPLE")
    ended = "STALL END" in text
    named = "blocking_culprit" in text
    healthy_clean = healthy_samples[0] == 0
    print("---- verdict ----")
    print("STALL SAMPLE lines            :", samples)
    print("STALL END line                :", ended)
    print("frames name the blocking frame:", named)
    print("silent while healthy          :", healthy_clean)
    ok = samples > 0 and ended and named and healthy_clean
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def blocking_culprit() -> None:
    """The synthetic stall body, named so the selftest can require the capture to name it."""
    time.sleep(1.5)


if __name__ == "__main__":
    sys.exit(_selftest())
