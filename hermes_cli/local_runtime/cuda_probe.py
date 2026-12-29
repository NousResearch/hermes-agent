"""Read the CUDA driver in a disposable process.

An in-process ``cuInit`` turns the caller into a CUDA client for the rest of its life: the
driver keeps device handles open until that process exits, and a client that never allocates
still keeps the GPU from reaching runtime suspend. Two long-lived paths need driver facts:
``hardware._cuda_driver_pool``, reached from the hardware endpoint the Desktop backend polls
every few seconds, and backend selection, which resolves ``auto`` on every status poll. Both
ask ``hermes_platform.host.cuda_driver`` run as a short-lived child,
``python -I cuda_driver.py <fact>`` (the boundary ``devices.py`` uses for the engine's device
list), and only its plain-data answer crosses back.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_platform.host import cuda_driver

# Bounds how long a slow driver holds the caller.
_PROBE_TIMEOUT_S = 10.0
# How long a failed child counts as "the driver does not say" before the next one. Shorter than
# hardware's own miss TTL, so its retry reaches a new child.
_RETRY_S = 30.0
_locks = {fact: threading.Lock() for fact in ("version", "capabilities", "pool")}
_FAILED = object()
_facts: dict[str, tuple[float, Any]] = {}


def _driver_fact(fact: str) -> Any:
    """The JSON value the cuda_driver child prints for ``fact``, or ``_FAILED`` when it fails or
    times out."""
    try:
        out = subprocess.run(
            [sys.executable, "-I", str(Path(cuda_driver.__file__).resolve()), fact],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
            timeout=_PROBE_TIMEOUT_S, creationflags=windows_hide_flags(), check=False)
        # The child's JSON line is the last one; a stray driver print before it must not
        # corrupt the read.
        line = next((ln for ln in reversed(out.stdout.splitlines()) if ln.strip()), "")
        return json.loads(line) if out.returncode == 0 else _FAILED
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return _FAILED


def _held_fact(fact: str) -> Any:
    """``_driver_fact`` for callers that repeat on every poll: an answer holds for the process,
    an empty one too (asking again would wake the GPU), a failure only for ``_RETRY_S``: one slow
    child must not leave ``auto`` on a CUDA build this driver cannot load until the backend
    restarts. Concurrent requests share one child, and its failure cannot replace another's
    answer."""
    with _locks[fact]:
        now = time.monotonic()
        held = _facts.get(fact)
        if held is None or (held[1] is _FAILED and now - held[0] >= _RETRY_S):
            held = _facts[fact] = (now, _driver_fact(fact))
        return None if held[1] is _FAILED else held[1]


def probe_pool() -> tuple[int, bool | None] | None:
    """``cuda_driver.cuda_pool()`` from a child, or None; callers fall back to the engine
    device pool."""
    answer = _held_fact("pool")
    return (answer[0], answer[1]) if answer else None


def driver_version() -> tuple[int, int] | None:
    """``cuda_driver.cuda_driver_version()`` from a child, held between status polls."""
    answer = _held_fact("version")
    return (answer[0], answer[1]) if answer else None


def compute_capabilities() -> tuple[tuple[int, int], ...]:
    """``cuda_driver.cuda_compute_capabilities()`` from a child. The child inherits this
    environment, so the driver applies the same device visibility a CUDA program started from
    here would get."""
    return tuple((major, minor) for major, minor in _held_fact("capabilities") or ())
