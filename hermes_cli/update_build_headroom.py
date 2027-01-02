"""Memory-headroom check before resuming paused POSIX gateways ahead of frontend builds.

During ``hermes update``, ``update_completion._resume_paused_before_build`` can restart
paused POSIX gateways as soon as Python and Node dependencies are ready so chat downtime
does not span multi-minute frontend compilations. That optimization assumes the host can
run the restarted gateway fleet (MCP stdio servers, platform sidecars, cron workers:
typically ~0.8–1.6 GiB) concurrently with Vite/Rolldown frontend builds (~1.5–2.2 GiB
for ``web`` / ``webapp`` / ``desktop``) without exhausting physical RAM.

On <= 8 GiB hosts (or loaded hosts / constrained cgroups with < 6 GiB currently available
while the gateways are still paused), booting the gateway fleet immediately before
Vite/Rolldown pushes Node's V8 heap into swap or triggers OOM — turning a sub-minute
Webapp build into a 30+ minute rotational-swap stall (#180585). When a frontend build is
actually pending and memory headroom is below the concurrent-build threshold, deferring
the early resume lets ``update_completion`` restart and verify the gateways right after
the builds finish.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# While paused gateways are still stopped, their 0.8–1.6 GiB footprint is not yet
# subtracted from MemAvailable / cgroup headroom. Require at least 6 GiB free to run
# both the resumed gateway fleet and Vite/Rolldown concurrently without swap thrashing.
_MIN_CONCURRENT_AVAILABLE_MB = 6144
# Fallback when a POSIX platform exposes total physical RAM (os.sysconf) without
# /proc/meminfo's MemAvailable (e.g. macOS): 8 GiB hosts defer, >= 12 GiB hosts resume.
_MIN_CONCURRENT_TOTAL_MB = 12288
_UNLIMITED_BYTES = 1 << 50


def _parse_limit_bytes(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    if not raw or raw == "max":
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value <= 0 or value >= _UNLIMITED_BYTES:
        return None
    return value


def _parse_usage_bytes(path: Path) -> int:
    try:
        value = int(path.read_text(encoding="utf-8-sig").strip())
    except (OSError, ValueError):
        return 0
    return max(0, value)


def _cgroup_v2_dirs(cgroup_root: Path, proc_cgroup: Path) -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    try:
        lines = proc_cgroup.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        lines = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3 or parts[0] != "0":
            continue
        rel = parts[2].strip().lstrip("/")
        cur = cgroup_root / rel if rel else cgroup_root
        while True:
            if cur not in seen:
                seen.add(cur)
                dirs.append(cur)
            if cur == cgroup_root or cur.parent == cur:
                break
            cur = cur.parent
    if cgroup_root not in seen:
        dirs.append(cgroup_root)
    return dirs


def _cgroup_headroom_mb(
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_cgroup: Path = Path("/proc/self/cgroup"),
) -> int | None:
    """Return remaining cgroup memory headroom in MiB, or None when unconstrained."""
    headrooms: list[int] = []
    for directory in _cgroup_v2_dirs(cgroup_root, proc_cgroup):
        used = _parse_usage_bytes(directory / "memory.current")
        for limit_name in ("memory.max", "memory.high"):
            limit = _parse_limit_bytes(directory / limit_name)
            if limit is not None:
                headrooms.append(max(0, limit - used) // (1024 * 1024))
    v1_dir = cgroup_root / "memory"
    v1_limit = _parse_limit_bytes(v1_dir / "memory.limit_in_bytes")
    if v1_limit is not None:
        v1_used = _parse_usage_bytes(v1_dir / "memory.usage_in_bytes")
        headrooms.append(max(0, v1_limit - v1_used) // (1024 * 1024))
    return min(headrooms) if headrooms else None


def _proc_meminfo_mb(meminfo: Path = Path("/proc/meminfo")) -> tuple[int | None, int | None]:
    """Return ``(mem_available_mb, mem_total_mb)`` from Linux ``/proc/meminfo``."""
    try:
        lines = meminfo.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return None, None
    values: dict[str, int] = {}
    for line in lines:
        key, _, rest = line.partition(":")
        if key in ("MemAvailable", "MemTotal"):
            tokens = rest.split()
            if tokens and tokens[0].isdigit():
                values[key] = int(tokens[0]) // 1024
    return values.get("MemAvailable"), values.get("MemTotal")


def _sysconf_total_mb() -> int | None:
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        return None
    try:
        pages = int(sysconf("SC_PHYS_PAGES"))
        page_size = int(sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError):
        return None
    if pages <= 0 or page_size <= 0:
        return None
    return (pages * page_size) // (1024 * 1024)


def has_concurrent_build_headroom(
    *,
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    meminfo: Path = Path("/proc/meminfo"),
) -> bool:
    """True when the host has enough spare RAM to run gateways and frontend builds together."""
    from hermes_cli.web_build_limits import light_build_requested

    if light_build_requested():
        return False
    cg_avail = _cgroup_headroom_mb(cgroup_root=cgroup_root, proc_cgroup=proc_cgroup)
    host_avail, host_total = _proc_meminfo_mb(meminfo=meminfo)
    available = [mb for mb in (cg_avail, host_avail) if mb is not None]
    if available:
        return min(available) >= _MIN_CONCURRENT_AVAILABLE_MB
    total = host_total if host_total is not None else _sysconf_total_mb()
    if total is not None:
        return total >= _MIN_CONCURRENT_TOTAL_MB
    return True


def _product_needs_build(project_root: Path, product: str, out_dir: Path) -> bool:
    from hermes_cli.source_build import source_product_current

    try:
        return not source_product_current(project_root, product, out_dir)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return True


def _served_webapp_needs_build(project_root: Path) -> bool:
    if not (project_root / "apps/desktop/scripts/build-webapp.mjs").is_file():
        return False
    try:
        from gateway.webapp_listener import webapp_settings
        from hermes_cli.steward import is_bundled_payload
        from hermes_cli.webapp import packaged_webapp_dist, webapp_bundle_stale, webapp_dist_dir
        from pm.plugins_state import dependency_homes

        if not any(webapp_settings(home).enabled for home in dependency_homes()):
            return False
        if packaged_webapp_dist() is not None or is_bundled_payload(project_root):
            return False
        dist = webapp_dist_dir(project_root)
        if webapp_bundle_stale(dist):
            return True
    except (ImportError, OSError, ValueError, RuntimeError):
        return True
    return _product_needs_build(project_root, "webapp", dist)


def frontend_build_pending(project_root: Path, *, desktop: bool = False) -> bool:
    """True when ``build_update_products`` has at least one unbuilt or stale frontend target."""
    from hermes_cli.source_build import source_frontends

    frontends = source_frontends(project_root)
    if "ui-tui" in frontends and _product_needs_build(project_root, "tui", project_root / "ui-tui/dist"):
        return True
    if "web" in frontends and _product_needs_build(project_root, "web", project_root / "hermes_cli/web_dist"):
        return True
    if desktop and frontends and (project_root / "apps/desktop/package.json").is_file():
        return True
    return _served_webapp_needs_build(project_root)


def should_defer_pre_build_gateway_resume(request: dict) -> bool:
    """True when paused POSIX gateways should stay paused until frontend builds complete."""
    source = request.get("source")
    if not isinstance(source, (str, Path)) or not str(source).strip():
        return False
    root = Path(source)
    if not frontend_build_pending(root, desktop=request.get("desktop") is True):
        return False
    return not has_concurrent_build_headroom()
