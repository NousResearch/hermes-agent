"""Generic GPU admission check used before localdive loads a vision model.

Two independent gates, both optional:

* free VRAM must be at least ``min_free_mib`` when an NVIDIA probe succeeds;
* an HTTP busy endpoint (ComfyUI ``/queue`` is the motivating example) can
  block model loading while another local GPU job is running.

A missing probe does not invent a failure: hosts without nvidia-smi skip the
free-VRAM gate. A configured busy endpoint that cannot be read fails closed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from tools.computer_use.localdive_config import VramGuardSettings

Probe = Callable[[], Optional[int]]
Fetch = Callable[[str, float], Any]


class VramGuardError(RuntimeError):
    """Raised when a localdive model load must wait or be refused."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def free_vram_mib(probe: Probe | None = None) -> Optional[int]:
    """Free VRAM in MiB, or None when no NVIDIA probe is available."""
    if probe is not None:
        return probe()
    binary = shutil.which("nvidia-smi")
    if not binary:
        return None
    try:
        completed = subprocess.run(
            [binary, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    values: list[int] = []
    for line in (completed.stdout or "").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            values.append(int(float(text)))
        except ValueError:
            continue
    return min(values) if values else None


def _json_path(payload: Any, path: str) -> Any:
    current = payload
    if not path:
        return current
    for part in path.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if 0 <= index < len(current) else None
        else:
            return None
    return current


def _busy(value: Any, check: str) -> bool:
    rule = (check or "nonempty").strip()
    if rule.startswith("equals:"):
        return str(value) == rule.split(":", 1)[1]
    if rule == "truthy":
        return bool(value)
    # nonempty: a non-empty list/dict/string, or any other truthy value.
    if value is None:
        return False
    if isinstance(value, (list, dict, str)):
        return len(value) > 0
    return bool(value)


def _default_fetch(url: str, timeout_s: float) -> Any:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise VramGuardError(
            f"vram_guard busy_endpoint must be an http(s) URL, got {url!r}.",
            code="vram_guard_bad_endpoint",
        )
    request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise VramGuardError(
            f"vram_guard could not read busy endpoint {url}: {exc}",
            code="vram_guard_endpoint_unreachable",
        ) from exc
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VramGuardError(
            f"vram_guard busy endpoint {url} did not return JSON.",
            code="vram_guard_endpoint_invalid",
        ) from exc


def check_vram_guard(
    settings: VramGuardSettings,
    *,
    probe: Probe | None = None,
    fetch: Fetch | None = None,
) -> None:
    """Raise :class:`VramGuardError` when a model load should not start."""
    if not settings.enabled:
        return
    free = free_vram_mib(probe)
    if free is not None and free < settings.min_free_mib:
        raise VramGuardError(
            f"vram_guard: {free} MiB free is below the configured minimum of "
            f"{settings.min_free_mib} MiB. Wait for the GPU job to finish, then retry.",
            code="vram_guard_low_memory",
        )
    endpoint = settings.busy_endpoint
    if not endpoint:
        return
    payload = (fetch or _default_fetch)(endpoint, settings.timeout_s)
    value = _json_path(payload, settings.busy_json_path)
    if _busy(value, settings.busy_check):
        raise VramGuardError(
            "vram_guard: the configured busy endpoint reports an active GPU job. "
            "Wait until it is idle, then retry.",
            code="vram_guard_busy",
        )
