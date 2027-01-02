"""Where a rig keeps things: durable caches under the Hermes home, per-run work in scratch.

Durable (reused across runs, dropped by ``gc``): ``<hermes home>/cache/desktop-rig/trees/<slot>``,
detached worktrees of this repository for every ref a leg or machine ran at. Per run:
``<scratch>/desktop-rig-<run>/`` (fake homes, logs, shots, ``state.json``) plus a short socket
dir for Chromium (see :func:`socket_dir`).
"""

from __future__ import annotations

import re
from pathlib import Path

from hermes_constants import get_hermes_home, get_scratch_dir

REPO = Path(__file__).resolve().parents[2]
RUN_PREFIX = "desktop-rig-"


def cache_root() -> Path:
    return get_hermes_home() / "cache" / "desktop-rig"


def trees_root() -> Path:
    return cache_root() / "trees"


def runs_root() -> Path:
    return get_scratch_dir()


def run_dir(run_id: str) -> Path:
    return runs_root() / f"{RUN_PREFIX}{run_id}"


def socket_dir(run_id: str) -> Path:
    """Chromium puts its singleton/IPC unix sockets under TMPDIR, and a unix socket path is
    capped at 108 bytes; ``<scratch>/desktop-rig-<run>/...`` plus Chromium's own suffix runs past
    it and Electron dies at launch. A per-run dir directly under the system root keeps the path
    short; ``down`` deletes it."""
    return Path("/tmp") / f"drig-{run_id}"  # no-tmp: ok — unix socket paths cap at 108 bytes; per-run dir, removed by down


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-").lower() or "x"
